"""Baseline generators: IndependentSampler, GaussianCopulaGenerator, LeakyCopyGenerator."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from synth_eval.generators.base import BaseGenerator


class IndependentSampler(BaseGenerator):
    """Samples each column independently from its empirical marginal distribution."""

    name = "independent"

    def __init__(self, seed: int = 42, **kwargs: object) -> None:
        super().__init__(seed=seed, **kwargs)
        self._columns: list[str] = []
        self._dtypes: dict[str, object] = {}
        self._marginals: dict[str, np.ndarray] = {}

    def fit(self, train_df: pd.DataFrame) -> "IndependentSampler":
        self._columns = list(train_df.columns)
        self._dtypes = {col: train_df[col].dtype for col in self._columns}
        self._marginals = {col: train_df[col].to_numpy(copy=True) for col in self._columns}
        self._is_fitted = True
        return self

    def sample(self, n_rows: int) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError("Generator must be fitted before sampling.")
        rng = np.random.default_rng(self.seed)
        data = {}
        for col in self._columns:
            vals = self._marginals[col]
            idx = rng.integers(0, len(vals), size=n_rows)
            data[col] = vals[idx]
        return pd.DataFrame(data).astype(self._dtypes, errors="ignore")


class GaussianCopulaGenerator(BaseGenerator):
    """Classical Gaussian Copula generator using rank-normal transformation."""

    name = "gaussian_copula"

    def __init__(self, seed: int = 42, **kwargs: object) -> None:
        super().__init__(seed=seed, **kwargs)
        self._columns: list[str] = []
        self._dtypes: dict[str, object] = {}
        self._is_numeric: dict[str, bool] = {}
        self._sorted_vals: dict[str, np.ndarray] = {}
        self._cat_probs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._corr: np.ndarray | None = None

    def fit(self, train_df: pd.DataFrame) -> "GaussianCopulaGenerator":
        self._columns = list(train_df.columns)
        self._dtypes = {col: train_df[col].dtype for col in self._columns}
        n = len(train_df)
        z_cols = []

        for col in self._columns:
            series = train_df[col]
            is_num = pd.api.types.is_numeric_dtype(series)
            self._is_numeric[col] = is_num
            if is_num:
                vals = series.to_numpy(dtype=float)
                self._sorted_vals[col] = np.sort(vals)
                ranks = stats.rankdata(vals, method="average")
                u = np.clip(ranks / (n + 1.0), 1e-6, 1.0 - 1e-6)
                z_cols.append(stats.norm.ppf(u))
            else:
                cats, counts = np.unique(series.astype(str), return_counts=True)
                probs = counts / counts.sum()
                self._cat_probs[col] = (cats, probs)
                # Map categories to cumulative midpoints for copula correlation
                cum = np.cumsum(probs)
                mids = cum - 0.5 * probs
                cat_to_u = dict(zip(cats, mids))
                u = np.clip(series.astype(str).map(cat_to_u).to_numpy(dtype=float), 1e-6, 1.0 - 1e-6)
                z_cols.append(stats.norm.ppf(u))

        z_mat = np.column_stack(z_cols)
        corr = np.corrcoef(z_mat, rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0)
        # Ensure positive semi-definite
        eigvals, eigvecs = np.linalg.eigh(corr)
        eigvals = np.maximum(eigvals, 1e-6)
        self._corr = (eigvecs * eigvals) @ eigvecs.T
        np.fill_diagonal(self._corr, 1.0)
        self._is_fitted = True
        return self

    def sample(self, n_rows: int) -> pd.DataFrame:
        if not self._is_fitted or self._corr is None:
            raise RuntimeError("Generator must be fitted before sampling.")
        rng = np.random.default_rng(self.seed)
        z_sim = rng.multivariate_normal(
            mean=np.zeros(len(self._columns)),
            cov=self._corr,
            size=n_rows,
        )
        u_sim = stats.norm.cdf(z_sim)
        data = {}
        for j, col in enumerate(self._columns):
            u_col = np.clip(u_sim[:, j], 0.0, 1.0 - 1e-9)
            if self._is_numeric[col]:
                sorted_v = self._sorted_vals[col]
                idx = np.clip((u_col * len(sorted_v)).astype(int), 0, len(sorted_v) - 1)
                data[col] = sorted_v[idx]
            else:
                cats, probs = self._cat_probs[col]
                cum = np.cumsum(probs)
                idx = np.searchsorted(cum, u_col, side="right")
                idx = np.clip(idx, 0, len(cats) - 1)
                data[col] = cats[idx]
        return pd.DataFrame(data).astype(self._dtypes, errors="ignore")


class LeakyCopyGenerator(BaseGenerator):
    """Deliberately leaky generator that copies training rows verbatim.

    Used to calibrate and prove that privacy attacks succeed against leaky outputs.
    """

    name = "leaky_copy"

    def __init__(self, seed: int = 42, copy_fraction: float = 1.0, **kwargs: object) -> None:
        super().__init__(seed=seed, copy_fraction=copy_fraction, **kwargs)
        self.copy_fraction = float(copy_fraction)
        self._train_df: pd.DataFrame | None = None
        self._indep = IndependentSampler(seed=seed)

    def fit(self, train_df: pd.DataFrame) -> "LeakyCopyGenerator":
        self._train_df = train_df.copy()
        self._indep.fit(train_df)
        self._is_fitted = True
        return self

    def sample(self, n_rows: int) -> pd.DataFrame:
        if not self._is_fitted or self._train_df is None:
            raise RuntimeError("Generator must be fitted before sampling.")
        rng = np.random.default_rng(self.seed)
        n_copy = int(round(n_rows * np.clip(self.copy_fraction, 0.0, 1.0)))
        n_indep = n_rows - n_copy
        parts = []
        if n_copy > 0:
            idx = rng.integers(0, len(self._train_df), size=n_copy)
            parts.append(self._train_df.iloc[idx].reset_index(drop=True))
        if n_indep > 0:
            parts.append(self._indep.sample(n_indep))
        out = pd.concat(parts, ignore_index=True)
        return out.sample(frac=1.0, random_state=self.seed).reset_index(drop=True)
