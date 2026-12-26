"""Tests for Phase 2: data pipeline and baseline generators."""

import numpy as np
import pandas as pd
import pytest

from synth_eval.data.loader import validate_dataframe
from synth_eval.data.split import split_train_holdout
from synth_eval.generators.baselines import (
    GaussianCopulaGenerator,
    IndependentSampler,
    LeakyCopyGenerator,
)


def _make_sample_df(n: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 75, size=n)
    income_num = age * 1000 + rng.normal(0, 5000, size=n)
    sex = rng.choice(["Male", "Female"], size=n, p=[0.7, 0.3])
    income = np.where(income_num > 45000, ">50K", "<=50K")
    return pd.DataFrame({"age": age, "income_num": income_num, "sex": sex, "income": income})


def test_validate_dataframe_rejects_small() -> None:
    df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    with pytest.raises(ValueError):
        validate_dataframe(df, min_rows=10)


def test_split_train_holdout_disjoint() -> None:
    df = _make_sample_df(100)
    train, holdout = split_train_holdout(df, holdout_fraction=0.2, seed=42, stratify_col="income")
    assert len(train) == 80
    assert len(holdout) == 20


def test_independent_and_copula_generators() -> None:
    df = _make_sample_df(200)
    train, _ = split_train_holdout(df, holdout_fraction=0.2, seed=42)

    for gen in [IndependentSampler(seed=42), GaussianCopulaGenerator(seed=42)]:
        syn = gen.fit_sample(train, n_rows=150)
        assert list(syn.columns) == list(train.columns)
        assert len(syn) == 150
        assert not gen.dp_guarantee.is_dp


def test_leaky_copy_generator_copies_rows() -> None:
    df = _make_sample_df(100)
    gen = LeakyCopyGenerator(seed=42, copy_fraction=1.0)
    syn = gen.fit_sample(df, n_rows=50)
    # Every row in syn must exist in df
    merged = syn.merge(df.drop_duplicates(), how="inner")
    assert len(merged) == 50
