"""Multi-seed experiment runner and threshold evaluator."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import numpy as np
import pandas as pd

from synth_eval.config import AppConfig, ThresholdConfig
from synth_eval.data.split import split_train_holdout
from synth_eval.generators.base import DPGuarantee
from synth_eval.generators.registry import get_generator_class
from synth_eval.metrics.privacy import PrivacyReport, evaluate_privacy
from synth_eval.metrics.utility import UtilityReport, evaluate_utility


@dataclass
class GeneratorRunResult:
    """Aggregated multi-seed result for one generator configuration."""

    name: str
    gen_type: str
    dp_guarantee: DPGuarantee
    seeds: list[int]
    utility_mean: dict[str, float]
    utility_std: dict[str, float]
    privacy_mean: dict[str, float]
    privacy_std: dict[str, float]
    subgroup_summary: dict[str, dict[str, float]]
    threshold_checks: dict[str, bool]
    passed_all_thresholds: bool
    limitations: list[str]


def _aggregate_dicts(items: list[dict[str, float]]) -> tuple[dict[str, float], dict[str, float]]:
    keys = list(items[0].keys())
    means = {k: float(np.mean([d[k] for d in items])) for k in keys}
    stds = {k: float(np.std([d[k] for d in items])) for k in keys}
    return means, stds


def _check_thresholds(
    u_mean: dict[str, float],
    p_mean: dict[str, float],
    t: ThresholdConfig,
) -> dict[str, bool]:
    return {
        "marginal_tvd": u_mean["mean_marginal_tvd"] <= t.max_marginal_tvd,
        "correlation_diff": u_mean["correlation_diff_frobenius"] <= t.max_correlation_diff,
        "detection_auc": u_mean["detection_auc"] <= t.max_detection_auc,
        "tstr_accuracy_drop": u_mean["tstr_accuracy_drop"] <= t.max_tstr_accuracy_drop,
        "exact_duplicate_rate": p_mean["exact_duplicate_rate"] <= t.max_exact_duplicate_rate,
        "dcr_5th_percentile_ratio": p_mean["dcr_5th_percentile_ratio"] >= t.max_dcr_5th_percentile_ratio,
        "mia_auc": p_mean["mia_auc"] <= t.max_mia_auc,
        "aia_accuracy_lift": p_mean["aia_accuracy_lift"] <= t.max_aia_accuracy_lift,
        "singling_out_risk": p_mean["singling_out_risk"] <= t.max_singling_out_risk,
        "linkability_risk": p_mean["linkability_risk"] <= t.max_linkability_risk,
    }


def run_experiment(df: pd.DataFrame, config: AppConfig) -> list[GeneratorRunResult]:
    """Run all configured generators across all configured seeds."""
    exp = config.experiment
    sensitive_col = exp.sensitive_columns[0] if exp.sensitive_columns else exp.target_column
    results: list[GeneratorRunResult] = []

    for gen_cfg in config.generators:
        gen_cls = get_generator_class(gen_cfg.type)
        u_dicts: list[dict[str, float]] = []
        p_dicts: list[dict[str, float]] = []
        last_subgroups: dict[str, dict[str, float]] = {}
        last_limitations: list[str] = []
        dp_info = DPGuarantee()

        for seed in exp.seeds:
            train_df, holdout_df = split_train_holdout(
                df,
                holdout_fraction=exp.holdout_fraction,
                seed=seed,
                stratify_col=exp.target_column,
            )
            n_syn = exp.n_synthetic if exp.n_synthetic is not None else len(train_df)
            gen = gen_cls(seed=seed, **gen_cfg.params)
            dp_info = gen.dp_guarantee
            syn_df = gen.fit_sample(train_df, n_rows=n_syn)

            u_rep: UtilityReport = evaluate_utility(
                train_df=train_df,
                holdout_df=holdout_df,
                syn_df=syn_df,
                target_column=exp.target_column,
                subgroup_column=exp.subgroup_column,
                seed=seed,
            )
            p_rep: PrivacyReport = evaluate_privacy(
                train_df=train_df,
                holdout_df=holdout_df,
                syn_df=syn_df,
                sensitive_column=sensitive_col,
                seed=seed,
                generator_cls=gen_cls,
                generator_params=gen_cfg.params,
            )

            u_dict = asdict(u_rep)
            last_subgroups = u_dict.pop("subgroup_summary", u_dict.pop("subgroup_metrics", {}))
            u_dicts.append({k: float(v) for k, v in u_dict.items()})

            p_dict = asdict(p_rep)
            last_limitations = p_dict.pop("limitations", [])
            p_dict.pop("anonymeter_used", None)
            if p_dict.get("canary_detection_rate") is None:
                p_dict["canary_detection_rate"] = 0.0
            p_dicts.append({k: float(v) for k, v in p_dict.items()})

        u_mean, u_std = _aggregate_dicts(u_dicts)
        p_mean, p_std = _aggregate_dicts(p_dicts)
        checks = _check_thresholds(u_mean, p_mean, config.thresholds)

        results.append(
            GeneratorRunResult(
                name=gen_cfg.name,
                gen_type=gen_cfg.type,
                dp_guarantee=dp_info,
                seeds=exp.seeds,
                utility_mean=u_mean,
                utility_std=u_std,
                privacy_mean=p_mean,
                privacy_std=p_std,
                subgroup_summary=last_subgroups,
                threshold_checks=checks,
                passed_all_thresholds=all(checks.values()),
                limitations=last_limitations,
            )
        )

    return results
