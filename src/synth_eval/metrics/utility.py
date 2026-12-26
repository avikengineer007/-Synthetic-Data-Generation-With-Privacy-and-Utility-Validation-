"""Utility metrics: marginals, correlations, detection, TSTR/TRTR, and subgroup breakdown."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class UtilityReport:
    """Container for utility evaluation results."""

    mean_marginal_tvd: float
    mean_wasserstein_norm: float
    correlation_diff_frobenius: float
    detection_auc: float
    trtr_accuracy: float
    tstr_accuracy: float
    tstr_accuracy_drop: float
    trtr_f1: float
    tstr_f1: float
    subgroup_metrics: dict[str, dict[str, float]]


def _build_preprocessor(df: pd.DataFrame, feature_cols: list[str]) -> ColumnTransformer:
    num_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in feature_cols if c not in num_cols]
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ],
        remainder="drop",
    )


def compute_marginal_distances(real_df: pd.DataFrame, syn_df: pd.DataFrame) -> tuple[float, float]:
    """Compute mean TVD (categorical) and mean normalized Wasserstein (numeric)."""
    tvds: list[float] = []
    w_dists: list[float] = []

    for col in real_df.columns:
        if pd.api.types.is_numeric_dtype(real_df[col]):
            r_vals = real_df[col].dropna().to_numpy(dtype=float)
            s_vals = syn_df[col].dropna().to_numpy(dtype=float)
            if len(r_vals) == 0 or len(s_vals) == 0:
                continue
            std = float(np.std(r_vals))
            w = float(stats.wasserstein_distance(r_vals, s_vals))
            w_dists.append(w / std if std > 1e-9 else 0.0)
        else:
            r_counts = real_df[col].astype(str).value_counts(normalize=True)
            s_counts = syn_df[col].astype(str).value_counts(normalize=True)
            cats = r_counts.index.union(s_counts.index)
            tvd = 0.5 * float(sum(abs(r_counts.get(c, 0.0) - s_counts.get(c, 0.0)) for c in cats))
            tvds.append(tvd)

    mean_tvd = float(np.mean(tvds)) if tvds else 0.0
    mean_w = float(np.mean(w_dists)) if w_dists else 0.0
    return mean_tvd, mean_w


def compute_correlation_diff(real_df: pd.DataFrame, syn_df: pd.DataFrame) -> float:
    """Compute Frobenius norm of difference between numeric/encoded correlation matrices."""
    num_cols = [c for c in real_df.columns if pd.api.types.is_numeric_dtype(real_df[c])]
    if len(num_cols) < 2:
        return 0.0
    r_corr = np.nan_to_num(real_df[num_cols].corr().to_numpy(), nan=0.0)
    s_corr = np.nan_to_num(syn_df[num_cols].corr().to_numpy(), nan=0.0)
    return float(np.linalg.norm(r_corr - s_corr, ord="fro") / len(num_cols))


def compute_detection_auc(real_df: pd.DataFrame, syn_df: pd.DataFrame, seed: int = 42) -> float:
    """Train a classifier to distinguish real vs synthetic; 0.5 = indistinguishable."""
    n = min(len(real_df), len(syn_df))
    r_sub = real_df.sample(n=n, random_state=seed).copy()
    s_sub = syn_df.sample(n=n, random_state=seed).copy()
    r_sub["__is_real__"] = 1
    s_sub["__is_real__"] = 0
    combined = pd.concat([r_sub, s_sub], ignore_index=True).sample(frac=1.0, random_state=seed)

    feature_cols = [c for c in real_df.columns]
    split_idx = int(0.7 * len(combined))
    train_part = combined.iloc[:split_idx]
    test_part = combined.iloc[split_idx:]

    pre = _build_preprocessor(train_part, feature_cols)
    clf = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=500, random_state=seed))])
    clf.fit(train_part[feature_cols], train_part["__is_real__"])
    probs = clf.predict_proba(test_part[feature_cols])[:, 1]
    return float(roc_auc_score(test_part["__is_real__"], probs))


def evaluate_utility(
    train_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    syn_df: pd.DataFrame,
    target_column: str,
    subgroup_column: str | None = None,
    seed: int = 42,
) -> UtilityReport:
    """Run full utility evaluation suite."""
    mean_tvd, mean_w = compute_marginal_distances(holdout_df, syn_df)
    corr_diff = compute_correlation_diff(holdout_df, syn_df)
    det_auc = compute_detection_auc(holdout_df, syn_df, seed=seed)

    feature_cols = [c for c in train_df.columns if c != target_column]
    y_holdout = holdout_df[target_column].astype(str)

    # TRTR: Train on Real, Test on Real holdout
    pre_real = _build_preprocessor(train_df, feature_cols)
    clf_real = Pipeline([("pre", pre_real), ("clf", RandomForestClassifier(n_estimators=50, random_state=seed))])
    clf_real.fit(train_df[feature_cols], train_df[target_column].astype(str))
    pred_real = clf_real.predict(holdout_df[feature_cols])
    trtr_acc = float(accuracy_score(y_holdout, pred_real))
    trtr_f1 = float(f1_score(y_holdout, pred_real, average="weighted", zero_division=0))

    # TSTR: Train on Synthetic, Test on Real holdout
    pre_syn = _build_preprocessor(syn_df, feature_cols)
    clf_syn = Pipeline([("pre", pre_syn), ("clf", RandomForestClassifier(n_estimators=50, random_state=seed))])
    clf_syn.fit(syn_df[feature_cols], syn_df[target_column].astype(str))
    pred_syn = clf_syn.predict(holdout_df[feature_cols])
    tstr_acc = float(accuracy_score(y_holdout, pred_syn))
    tstr_f1 = float(f1_score(y_holdout, pred_syn, average="weighted", zero_division=0))

    subgroup_metrics: dict[str, dict[str, float]] = {}
    if subgroup_column and subgroup_column in holdout_df.columns:
        for grp, idx in holdout_df.groupby(subgroup_column).groups.items():
            idx_list = list(idx)
            if len(idx_list) < 5:
                continue
            y_g = y_holdout.iloc[idx_list]
            p_r = pd.Series(pred_real, index=holdout_df.index).iloc[idx_list]
            p_s = pd.Series(pred_syn, index=holdout_df.index).iloc[idx_list]
            acc_r = float(accuracy_score(y_g, p_r))
            acc_s = float(accuracy_score(y_g, p_s))
            subgroup_metrics[str(grp)] = {
                "count": float(len(idx_list)),
                "trtr_accuracy": acc_r,
                "tstr_accuracy": acc_s,
                "accuracy_drop": acc_r - acc_s,
            }

    return UtilityReport(
        mean_marginal_tvd=mean_tvd,
        mean_wasserstein_norm=mean_w,
        correlation_diff_frobenius=corr_diff,
        detection_auc=det_auc,
        trtr_accuracy=trtr_acc,
        tstr_accuracy=tstr_acc,
        tstr_accuracy_drop=trtr_acc - tstr_acc,
        trtr_f1=trtr_f1,
        tstr_f1=tstr_f1,
        subgroup_metrics=subgroup_metrics,
    )
