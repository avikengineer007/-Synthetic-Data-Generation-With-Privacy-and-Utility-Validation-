"""CLI entrypoint for synth-eval."""

from __future__ import annotations

from pathlib import Path
import typer

from synth_eval.config import load_config
from synth_eval.data.loader import load_csv, load_public_dataset
from synth_eval.report import generate_release_report
from synth_eval.runner import run_experiment

app = typer.Typer(help="Synthetic Data Generation With Privacy and Utility Validation")


@app.command()
def run(
    config: Path = typer.Option(..., "--config", "-c", help="Path to YAML config file."),
    output: Path = typer.Option(Path("outputs"), "--output", "-o", help="Output directory for report & plot."),
    max_rows: int | None = typer.Option(None, "--max-rows", help="Optional row cap for quick runs."),
) -> None:
    """Run synthetic data benchmark and generate release report."""
    cfg = load_config(config)
    if cfg.experiment.dataset_path:
        df = load_csv(cfg.experiment.dataset_path)
    else:
        df, _ = load_public_dataset(cfg.experiment.dataset, max_rows=max_rows)

    results = run_experiment(df, cfg)
    md_path, json_path, plot_path = generate_release_report(results, cfg, output)
    typer.echo(f"Report written to: {md_path}")
    typer.echo(f"JSON written to:   {json_path}")
    typer.echo(f"Plot written to:   {plot_path}")


@app.command("validate-csv")
def validate_csv_cmd(path: Path = typer.Argument(..., help="Path to local CSV file.")) -> None:
    """Validate a local CSV file without logging raw rows."""
    df = load_csv(path)
    typer.echo(f"Valid CSV: {df.shape[0]} rows x {df.shape[1]} columns.")


if __name__ == "__main__":
    app()
