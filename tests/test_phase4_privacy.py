"""Tests for Phase 4: privacy attacks and calibration against LeakyCopyGenerator."""

import numpy as np
import pandas as pd

from synth_eval.data.split import split_train_holdout
from synth_eval.generators.baselines import IndependentSampler, LeakyCopyGenerator
from synth_eval.metrics.privacy import evaluate_privacy


def _make_df(n: int = 300, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.integers(20, 70, size=n)
    hours = rng.integers(20, 60, size=n)
    edu = rng.choice(["HS", "Bachelors", "Masters"], size=n)
    income = np.where((age > 40) & (hours > 40), ">50K", "<=50K")
    return pd.DataFrame({"age": age, "hours": hours, "edu": edu, "income": income})


def test_attacks_succeed_against_leaky_copy_and_stay_low_for_independent() -> None:
    df = _make_df(300)
    train, holdout = split_train_holdout(df, holdout_fraction=0.3, seed=42)

    leaky_syn = LeakyCopyGenerator(seed=42, copy_fraction=1.0).fit_sample(train, n_rows=len(train))
    indep_syn = IndependentSampler(seed=42).fit_sample(train, n_rows=len(train))

    p_leaky = evaluate_privacy(
        train,
        holdout,
        leaky_syn,
        sensitive_column="income",
        seed=42,
        generator_cls=LeakyCopyGenerator,
        generator_params={"copy_fraction": 1.0},
    )
    p_indep = evaluate_privacy(
        train,
        holdout,
        indep_syn,
        sensitive_column="income",
        seed=42,
        generator_cls=IndependentSampler,
        generator_params={},
    )

    assert p_leaky.exact_duplicate_rate > 0.9
    assert p_leaky.mia_auc > 0.7
    assert p_leaky.canary_detection_rate is not None and p_leaky.canary_detection_rate > 0.0

    assert p_indep.exact_duplicate_rate < p_leaky.exact_duplicate_rate
    assert p_indep.mia_auc < p_leaky.mia_auc
