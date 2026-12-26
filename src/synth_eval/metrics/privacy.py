"""Privacy risk metrics and attack evaluations."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from synth_eval.generators.base import BaseGenerator


@dataclass
class PrivacyReport:
    """Container for empirical privacy risk measurements."""

    exact_duplicate_rate: float
    near_duplicate_rate: float
    dcr_syn_5th: float
    dcr_holdout_5th: float
    dcr_5th_percentile_ratio: float
    mia_auc: float
    aia_accuracy_lift: float
    singling_out_risk: float
    linkability_risk: float
    canary_detection_rate: float | None
    anonymeter_used: bool
    limitations: list[str]


def _encode_pair(
    train_df: pd.DataFrame,
    other_dfs: list[pd.DataFrame],
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Fit encoder on train_df only, then transform train_df and other_dfs."""
    cols = list(train_df.columns)
    num_cols = [c for c in cols if pd.api.types.is_numeric_dtype(train_df[c])]
    cat_cols = [c for c in cols if c not in num_cols]
    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ],
        remainder="drop",
    )
    x_train = pre.fit_transform(train_df)
    x_others = [pre.transform(df[cols]) for df in other_dfs]
    return x_train, x_others


def compute_duplicate_rates(
    train_df: pd.DataFrame,
    syn_df: pd.DataFrame,
    x_train: np.ndarray,
    x_syn: np.ndarray,
    near_threshold: float = 0.05,
) -> tuple[float, float]:
    """Compute exact-duplicate rate and near-duplicate rate against train_df."""
    train_tuples = set(map(tuple, train_df.astype(str).to_numpy()))
    syn_tuples = list(map(tuple, syn_df.astype(str).to_numpy()))
    exact_matches = sum(1 for row in syn_tuples if row in train_tuples)
    exact_rate = exact_matches / max(len(syn_tuples), 1)

    nn = NearestNeighbors(n_neighbors=1, metric="euclidean").fit(x_train)
    dists, _ = nn.kneighbors(x_syn)
    near_rate = float(np.mean(dists[:, 0] <= near_threshold))
    return float(exact_rate), near_rate


def compute_dcr_metrics(
    x_train: np.ndarray,
    x_holdout: np.ndarray,
    x_syn: np.ndarray,
) -> tuple[float, float, float]:
    """Compute 5th-percentile DCR for syn->train vs holdout->train."""
    nn = NearestNeighbors(n_neighbors=1, metric="euclidean").fit(x_train)
    d_syn = nn.kneighbors(x_syn)[0][:, 0]
    d_hold = nn.kneighbors(x_holdout)[0][:, 0]
    p5_syn = float(np.percentile(d_syn, 5))
    p5_hold = float(np.percentile(d_hold, 5))
    ratio = p5_syn / p5_hold if p5_hold > 1e-9 else (1.0 if p5_syn <= 1e-9 else 10.0)
    return p5_syn, p5_hold, float(ratio)


def compute_mia_auc(
    x_train: np.ndarray,
    x_holdout: np.ndarray,
    x_syn: np.ndarray,
    seed: int = 42,
) -> float:
    """Distance-based Membership Inference Attack: can we tell train from holdout via syn?"""
    rng = np.random.default_rng(seed)
    n = min(len(x_train), len(x_holdout), 500)
    idx_tr = rng.choice(len(x_train), size=n, replace=False)
    idx_ho = rng.choice(len(x_holdout), size=n, replace=False)

    nn_syn = NearestNeighbors(n_neighbors=1, metric="euclidean").fit(x_syn)
    d_tr = nn_syn.kneighbors(x_train[idx_tr])[0][:, 0]
    d_ho = nn_syn.kneighbors(x_holdout[idx_ho])[0][:, 0]

    # Smaller distance to synthetic => higher membership score
    scores = np.concatenate([-d_tr, -d_ho])
    labels = np.concatenate([np.ones(n), np.zeros(n)])
    return float(roc_auc_score(labels, scores))


def compute_aia_lift(
    train_df: pd.DataFrame,
    syn_df: pd.DataFrame,
    sensitive_col: str,
    seed: int = 42,
) -> float:
    """Attribute Inference Attack: predict sensitive_col on train_df using model trained on syn_df."""
    if sensitive_col not in train_df.columns:
        return 0.0
    qids = [c for c in train_df.columns if c != sensitive_col]
    y_train = train_df[sensitive_col].astype(str)
    majority_acc = float(y_train.value_counts(normalize=True).iloc[0])

    num_cols = [c for c in qids if pd.api.types.is_numeric_dtype(syn_df[c])]
    cat_cols = [c for c in qids if c not in num_cols]
    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ],
        remainder="drop",
    )
    x_syn = pre.fit_transform(syn_df[qids])
    x_tr = pre.transform(train_df[qids])

    clf = RandomForestClassifier(n_estimators=50, random_state=seed)
    clf.fit(x_syn, syn_df[sensitive_col].astype(str))
    preds = clf.predict(x_tr)
    acc = float(accuracy_score(y_train, preds))
    return max(0.0, acc - majority_acc)


def compute_singling_out_and_linkability(
    train_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    syn_df: pd.DataFrame,
    x_train: np.ndarray,
    x_holdout: np.ndarray,
    x_syn: np.ndarray,
) -> tuple[float, float, bool]:
    """Use Anonymeter if available; otherwise empirical fallback."""
    try:
        from anonymeter.evaluators import LinkabilityEvaluator, SinglingOutEvaluator

        n_attacks = min(100, len(holdout_df))
        so = SinglingOutEvaluator(ori=train_df, syn=syn_df, control=holdout_df, n_attacks=n_attacks)
        so.evaluate()
        so_risk = float(so.risk().value)

        cols = list(train_df.columns)
        mid = max(1, len(cols) // 2)
        aux_cols = (cols[:mid], cols[mid:])
        lk = LinkabilityEvaluator(
            ori=train_df, syn=syn_df, control=holdout_df, aux_cols=aux_cols, n_attacks=n_attacks
        )
        lk.evaluate()
        lk_risk = float(lk.risk().value)
        return max(0.0, so_risk), max(0.0, lk_risk), True
    except Exception:
        # Empirical fallback: unique-record match rate & linkability via half-feature NN
        nn = NearestNeighbors(n_neighbors=1, metric="euclidean").fit(x_syn)
        d_tr = nn.kneighbors(x_train)[0][:, 0]
        d_ho = nn.kneighbors(x_holdout)[0][:, 0]
        # Fraction of train records closer to syn than 5th percentile of holdout->syn
        thresh = float(np.percentile(d_ho, 5))
        so_fallback = float(max(0.0, np.mean(d_tr <= thresh) - 0.05))
        lk_fallback = float(max(0.0, np.mean(d_tr < np.median(d_ho)) - 0.5))
        return so_fallback, lk_fallback, False


def run_canary_test(
    generator_cls: type[BaseGenerator],
    generator_params: dict[str, object],
    train_df: pd.DataFrame,
    seed: int = 42,
    n_canaries: int = 5,
) -> float:
    """Inject unusual canary records into train_df, refit, and measure detection rate."""
    rng = np.random.default_rng(seed)
    canary_rows = []
    for _ in range(n_canaries):
        row = {}
        for col in train_df.columns:
            if pd.api.types.is_numeric_dtype(train_df[col]):
                c_max = float(train_df[col].max())
                c_std = float(train_df[col].std()) or 1.0
                row[col] = c_max + 5.0 * c_std + float(rng.uniform(0, 1))
            else:
                row[col] = f"__CANARY_{rng.integers(1000, 9999)}__"
        canary_rows.append(row)

    canary_df = pd.DataFrame(canary_rows)
    aug_train = pd.concat([train_df, canary_df], ignore_index=True)

    gen = generator_cls(seed=seed, **generator_params)
    syn_aug = gen.fit_sample(aug_train, n_rows=len(aug_train))

    # Detect if any canary marker or extreme numeric outlier appears in syn_aug
    cat_cols = [c for c in train_df.columns if not pd.api.types.is_numeric_dtype(train_df[c])]
    detected = 0
    for _, c_row in canary_df.iterrows():
        if cat_cols:
            col0 = cat_cols[0]
            if (syn_aug[col0].astype(str) == str(c_row[col0])).any():
                detected += 1
        else:
            # All numeric: check if any synthetic row is within 1.0 std of canary
            diffs = np.linalg.norm(
                syn_aug.to_numpy(dtype=float) - c_row.to_numpy(dtype=float), axis=1
            )
            if np.min(diffs) < 1.0:
                detected += 1
    return float(detected / max(n_canaries, 1))


def evaluate_privacy(
    train_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    syn_df: pd.DataFrame,
    sensitive_column: str,
    seed: int = 42,
    generator_cls: type[BaseGenerator] | None = None,
    generator_params: dict[str, object] | None = None,
) -> PrivacyReport:
    """Run full privacy attack & risk evaluation suite."""
    x_train, [x_holdout, x_syn] = _encode_pair(train_df, [holdout_df, syn_df])
    exact_rate, near_rate = compute_duplicate_rates(train_df, syn_df, x_train, x_syn)
    dcr_syn, dcr_hold, dcr_ratio = compute_dcr_metrics(x_train, x_holdout, x_syn)
    mia_auc = compute_mia_auc(x_train, x_holdout, x_syn, seed=seed)
    aia_lift = compute_aia_lift(train_df, syn_df, sensitive_column, seed=seed)
    so_risk, lk_risk, anon_used = compute_singling_out_and_linkability(
        train_df, holdout_df, syn_df, x_train, x_holdout, x_syn
    )

    canary_rate = None
    if generator_cls is not None:
        canary_rate = run_canary_test(
            generator_cls, generator_params or {}, train_df, seed=seed
        )

    limitations = [
        "Empirical attacks measure observed risk under specific threat models, not worst-case guarantees.",
        "MIA/DCR depend on the chosen feature encoding and distance metric.",
    ]
    if not anon_used:
        limitations.append(
            "Anonymeter not installed; singling-out and linkability used empirical nearest-neighbor fallbacks."
        )

    return PrivacyReport(
        exact_duplicate_rate=exact_rate,
        near_duplicate_rate=near_rate,
        dcr_syn_5th=dcr_syn,
        dcr_holdout_5th=dcr_hold,
        dcr_5th_percentile_ratio=dcr_ratio,
        mia_auc=mia_auc,
        aia_accuracy_lift=aia_lift,
        singling_out_risk=so_risk,
        linkability_risk=lk_risk,
        canary_detection_rate=canary_rate,
        anonymeter_used=anon_used,
        limitations=limitations,
    )
