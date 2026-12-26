"""End-to-end tests for Phases 5 & 6: registry, runner, report, and CLI."""

from pathlib import Path
import numpy as np
import pandas as pd

from synth_eval.config import AppConfig, ExperimentConfig, GeneratorConfig, ThresholdConfig
from synth_eval.generators.registry import get_generator_class
from synth_eval.report import generate_release_report
from synth_eval.runner import run_experiment


def _make_df(n: int = 180, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 70, size=n)
    score = age * 1.5 + rng.normal(0, 5, size=n)
    grp = rng.choice(["A", "B"], size=n, p=[0.75, 0.25])
    target = np.where(score > 65, "yes", "no")
    return pd.DataFrame({"age": age, "score": score, "grp": grp, "target": target})


def test_registry_has_all_generators() -> None:
    for name in ["independent", "gaussian_copula", "leaky_copy", "ctgan", "tvae", "mst", "aim", "dpctgan"]:
        cls = get_generator_class(name)
        assert cls is not None


def test_end_to_end_runner_and_report(tmp_path: Path) -> None:
    df = _make_df(180)
    cfg = AppConfig(
        experiment=ExperimentConfig(
            name="e2e_test",
            dataset="synthetic_test",
            target_column="target",
            sensitive_columns=["target"],
            subgroup_column="grp",
            holdout_fraction=0.25,
            seeds=[42, 43],
            n_synthetic=120,
        ),
        generators=[
            GeneratorConfig(name="independent", type="independent"),
            GeneratorConfig(name="gaussian_copula", type="gaussian_copula"),
            GeneratorConfig(name="leaky_copy", type="leaky_copy", params={"copy_fraction": 1.0}),
        ],
        thresholds=ThresholdConfig(),
    )
    results = run_experiment(df, cfg)
    assert len(results) == 3
    # Leaky copy must fail privacy thresholds
    leaky_res = [r for r in results if r.name == "leaky_copy"][0]
    assert not leaky_res.passed_all_thresholds

    md_path, json_path, plot_path = generate_release_report(results, cfg, tmp_path)
    assert md_path.exists()
    assert json_path.exists()
    assert plot_path.exists()
    md_text = md_path.read_text(encoding="utf-8")
    assert "Synthetic Data Release Report" in md_text
    assert "safe" in md_text.lower()  # from the disclaimer: does not certify as "safe"
