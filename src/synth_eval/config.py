"""Typed configuration models and YAML loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class GeneratorConfig(BaseModel):
    """Configuration for a single synthetic data generator."""

    name: str
    type: str
    params: dict[str, Any] = Field(default_factory=dict)


class ExperimentConfig(BaseModel):
    """Experiment-level settings."""

    name: str = "default_experiment"
    dataset: str = "adult"
    dataset_path: str | None = None
    target_column: str
    sensitive_columns: list[str] = Field(default_factory=list)
    subgroup_column: str | None = None
    holdout_fraction: float = Field(default=0.2, gt=0.0, lt=0.9)
    seeds: list[int] = Field(default_factory=lambda: [42, 43, 44])
    n_synthetic: int | None = None


class ThresholdConfig(BaseModel):
    """Configurable pass/fail release thresholds."""

    max_marginal_tvd: float = 0.15
    max_correlation_diff: float = 0.20
    max_detection_auc: float = 0.75
    max_tstr_accuracy_drop: float = 0.10
    max_exact_duplicate_rate: float = 0.01
    max_dcr_5th_percentile_ratio: float = 0.50
    max_mia_auc: float = 0.60
    max_aia_accuracy_lift: float = 0.10
    max_singling_out_risk: float = 0.10
    max_linkability_risk: float = 0.10
    max_canary_detection_rate: float = 0.10


class AppConfig(BaseModel):
    """Top-level configuration."""

    experiment: ExperimentConfig
    generators: list[GeneratorConfig]
    thresholds: ThresholdConfig = Field(default_factory=ThresholdConfig)


def load_config(path: str | Path) -> AppConfig:
    """Load and validate a YAML configuration file."""
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return AppConfig.model_validate(raw)
