"""Tests for Phase 3: utility metrics."""

import numpy as np
import pandas as pd

from synth_eval.data.split import split_train_holdout
from synth_eval.generators.baselines import GaussianCopulaGenerator, IndependentSampler
from synth_eval.metrics.utility import evaluate_utility


def _make_structured_df(n: int = 300, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0, 1, size=n)
    x2 = 0.8 * x1 + rng.normal(0, 0.4, size=n)
    grp = rng.choice(["A", "B"], size=n, p=[0.8, 0.2])
    y = np.where(x1 + x2 > 0, "pos", "neg")
    return pd.DataFrame({"x1": x1, "x2": x2, "grp": grp, "y": y})


def test_utility_copula_beats_independent_on_correlation() -> None:
    df = _make_structured_df(400)
    train, holdout = split_train_holdout(df, holdout_fraction=0.25, seed=42, stratify_col="y")

    indep_syn = IndependentSampler(seed=42).fit_sample(train, n_rows=300)
    copula_syn = GaussianCopulaGenerator(seed=42).fit_sample(train, n_rows=300)

    u_indep = evaluate_utility(train, holdout, indep_syn, target_column="y", subgroup_column="grp", seed=42)
    u_copula = evaluate_utility(train, holdout, copula_syn, target_column="y", subgroup_column="grp", seed=42)

    assert u_copula.correlation_diff_frobenius < u_indep.correlation_diff_frobenius
    assert "A" in u_copula.subgroup_metrics and "B" in u_copula.subgroup_metrics
    assert 0.0 <= u_copula.detection_auc <= 1.0
