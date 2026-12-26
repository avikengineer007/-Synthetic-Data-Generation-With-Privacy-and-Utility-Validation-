"""Common plug-in interface for all synthetic data generators."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import pandas as pd


@dataclass(frozen=True)
class DPGuarantee:
    """Differential privacy guarantee metadata.

    Only claim is_dp=True when the entire pipeline (including preprocessing)
    satisfies differential privacy.
    """

    is_dp: bool = False
    epsilon: float | None = None
    delta: float | None = None
    notes: str = "No formal differential privacy guarantee."


class BaseGenerator(ABC):
    """Abstract base class for synthetic tabular data generators."""

    name: str = "base"

    def __init__(self, seed: int = 42, **kwargs: object) -> None:
        self.seed = seed
        self.params = kwargs
        self._is_fitted = False

    @property
    def dp_guarantee(self) -> DPGuarantee:
        """Return formal DP guarantee (defaults to non-DP)."""
        return DPGuarantee()

    @abstractmethod
    def fit(self, train_df: pd.DataFrame) -> "BaseGenerator":
        """Fit generator on training data only (never holdout)."""

    @abstractmethod
    def sample(self, n_rows: int) -> pd.DataFrame:
        """Generate n_rows of synthetic data."""

    def fit_sample(self, train_df: pd.DataFrame, n_rows: int | None = None) -> pd.DataFrame:
        """Fit on train_df and sample n_rows (defaults to len(train_df))."""
        self.fit(train_df)
        return self.sample(n_rows if n_rows is not None else len(train_df))
