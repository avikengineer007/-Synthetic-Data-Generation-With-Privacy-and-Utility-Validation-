"""Release report generation (Markdown, JSON) and privacy-utility trade-off plot."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import platform
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn

from synth_eval import __version__
from synth_eval.config import AppConfig
from synth_eval.runner import GeneratorRunResult


def plot_tradeoff(results: list[GeneratorRunResult], out_path: str | Path) -> Path:
    """Plot Privacy (1 - MIA AUC) vs Utility (TSTR Accuracy) across generators."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    for r in results:
        x = 1.0 - r.privacy_mean["mia_auc"]
        y = r.utility_mean["tstr_accuracy"]
        x_err = r.privacy_std["mia_auc"]
        y_err = r.utility_std["tstr_accuracy"]
        label = r.name
        if r.dp_guarantee.is_dp and r.dp_guarantee.epsilon is not None:
            label = f"{r.name} (eps={r.dp_guarantee.epsilon})"
        ax.errorbar(x, y, xerr=x_err, yerr=y_err, fmt="o", capsize=4, label=label)
        ax.annotate(label, (x, y), textcoords="offset points", xytext=(6, 4), fontsize=8)

    ax.set_xlabel("Empirical Privacy (1 - MIA ROC-AUC; higher = less MIA risk)")
    ax.set_ylabel("Downstream Utility (TSTR Accuracy; higher = better)")
    ax.set_title("Privacy vs. Utility Trade-Off")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def generate_release_report(
    results: list[GeneratorRunResult],
    config: AppConfig,
    output_dir: str | Path,
) -> tuple[Path, Path, Path]:
    """Write report.md, report.json, and tradeoff.png to output_dir."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    plot_path = plot_tradeoff(results, out / "tradeoff.png")

    json_path = out / "report.json"
    payload = {
        "experiment": config.experiment.model_dump(),
        "thresholds": config.thresholds.model_dump(),
        "versions": {
            "synth_eval": __version__,
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "results": [asdict(r) for r in results],
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        f"# Synthetic Data Release Report: `{config.experiment.name}`",
        "",
        "> **Notice:** Synthetic data is not automatically private. This report does not certify any output as \"safe\" or \"anonymous\"; it reports measured empirical risk, formal DP parameters where applicable, and known test limitations.",
        "",
        f"- **Dataset:** `{config.experiment.dataset}`",
        f"- **Target column:** `{config.experiment.target_column}`",
        f"- **Holdout fraction:** `{config.experiment.holdout_fraction}`",
        f"- **Seeds:** `{config.experiment.seeds}`",
        f"- **Versions:** `synth-eval=={__version__}`, `python=={sys.version.split()[0]}`, `pandas=={pd.__version__}`, `scikit-learn=={sklearn.__version__}`",
        "",
        "## Summary Table (Mean ± Std across seeds)",
        "",
        "| Generator | DP (eps, delta) | TSTR Acc | Det AUC | Exact Dup | MIA AUC | Thresholds |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]

    for r in results:
        dp_str = (
            f"Yes (eps={r.dp_guarantee.epsilon}, delta={r.dp_guarantee.delta})"
            if r.dp_guarantee.is_dp
            else "No"
        )
        status = "PASS" if r.passed_all_thresholds else "FAIL"
        lines.append(
            f"| {r.name} | {dp_str} | "
            f"{r.utility_mean['tstr_accuracy']:.3f} ± {r.utility_std['tstr_accuracy']:.3f} | "
            f"{r.utility_mean['detection_auc']:.3f} ± {r.utility_std['detection_auc']:.3f} | "
            f"{r.privacy_mean['exact_duplicate_rate']:.4f} | "
            f"{r.privacy_mean['mia_auc']:.3f} ± {r.privacy_std['mia_auc']:.3f} | "
            f"**{status}** |"
        )

    lines.extend(["", "## Known Limitations", ""])
    all_lims = sorted({lim for r in results for lim in r.limitations})
    for lim in all_lims:
        lines.append(f"- {lim}")

    md_path = out / "report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path, json_path, plot_path
