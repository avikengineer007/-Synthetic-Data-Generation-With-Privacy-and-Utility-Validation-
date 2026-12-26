"""Local Streamlit dashboard for upload, run, and compare."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from synth_eval.config import AppConfig, ExperimentConfig, GeneratorConfig, ThresholdConfig
from synth_eval.data.loader import validate_dataframe
from synth_eval.report import generate_release_report
from synth_eval.runner import run_experiment


def main() -> None:
    st.set_page_config(page_title="Synthetic Data Privacy & Utility Validator", layout="wide")
    st.title("Synthetic Data Generation With Privacy & Utility Validation")
    st.caption(
        "All uploaded data stays local. Synthetic data is not automatically private; "
        "review measured empirical risks, DP parameters, and test limitations before release."
    )

    uploaded = st.file_uploader("Upload a local CSV dataset", type=["csv"])
    if uploaded is None:
        st.info("Upload a CSV file to begin.")
        return

    df = validate_dataframe(pd.read_csv(uploaded))
    st.write(f"Loaded dataset: **{df.shape[0]} rows × {df.shape[1]} columns**")

    cols = list(df.columns)
    target_col = st.selectbox("Target column (for TSTR/TRTR)", cols, index=len(cols) - 1)
    subgroup_col = st.selectbox("Subgroup column (optional)", ["None"] + cols, index=0)
    gen_types = st.multiselect(
        "Select generators",
        ["independent", "gaussian_copula", "leaky_copy", "ctgan", "tvae", "mst", "aim", "dpctgan"],
        default=["independent", "gaussian_copula", "leaky_copy"],
    )
    seeds_str = st.text_input("Seeds (comma-separated)", value="42, 43")
    seeds = [int(s.strip()) for s in seeds_str.split(",") if s.strip()]

    if st.button("Run Evaluation"):
        cfg = AppConfig(
            experiment=ExperimentConfig(
                name="streamlit_run",
                dataset="uploaded_csv",
                target_column=target_col,
                sensitive_columns=[target_col],
                subgroup_column=None if subgroup_col == "None" else subgroup_col,
                seeds=seeds or [42],
            ),
            generators=[GeneratorConfig(name=g, type=g, params={}) for g in gen_types],
            thresholds=ThresholdConfig(),
        )
        with st.spinner("Running generators and evaluations..."):
            results = run_experiment(df, cfg)
            with tempfile.TemporaryDirectory() as tmpdir:
                md_path, _, plot_path = generate_release_report(results, cfg, Path(tmpdir))
                st.image(str(plot_path), caption="Privacy vs. Utility Trade-Off")
                st.markdown(md_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
