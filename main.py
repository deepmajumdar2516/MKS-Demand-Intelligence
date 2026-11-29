"""End-to-end automated pipeline orchestrator for MKS Demand Intelligence Control Tower."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

from src.anomaly_detection import detect_anomalies
from src.data_cleaning import run_data_cleaning
from src.data_loader import PROJECT_ROOT, load_raw_datasets, profile_datasets
from src.eda_analysis import run_eda
from src.feature_engineering import run_feature_engineering
from src.forecasting import generate_forecasts
from src.model_training import run_backtest_and_train
from src.stockout_correction import estimate_unconstrained_demand
from src.validation import validate_submission

LOGGER = logging.getLogger("mks_pipeline")


def _configure_logging() -> None:
    log_dir = PROJECT_ROOT / "outputs" / "reports"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "pipeline_run.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_path, mode="w", encoding="utf-8"),
        ],
    )


def run_pipeline(stage: str = "all") -> dict[str, Any]:
    """Execute full pipeline or an individual stage cleanly with timing and validation."""
    _configure_logging()
    t0 = time.perf_counter()
    summary: dict[str, Any] = {"stage": stage, "timings_sec": {}}

    def _run_step(name: str, fn: Any) -> Any:
        s0 = time.perf_counter()
        LOGGER.info("=== START STAGE: %s ===", name)
        res = fn()
        dt = round(time.perf_counter() - s0, 2)
        summary["timings_sec"][name] = dt
        LOGGER.info("=== DONE STAGE: %s (%.2fs) ===", name, dt)
        return res

    if stage in ("all", "profile"):
        datasets = _run_step("1_load_raw", load_raw_datasets)
        _run_step("2_profile_raw", lambda: profile_datasets(datasets))

    if stage in ("all", "clean"):
        clean_res = _run_step("3_data_cleaning", run_data_cleaning)
        so_res = _run_step(
            "4_stockout_correction",
            lambda: estimate_unconstrained_demand(
                clean_res["cleaned_train"],
                clean_res["raw_stockouts"],
                clean_res["cleaned_sku_master"],
            ),
        )
        unc_df, _, so_logs = so_res
        _run_step(
            "5_anomaly_detection",
            lambda: detect_anomalies(
                unc_df,
                clean_res["cleaned_events"],
                clean_res["cleaning_logs"],
                so_logs,
            ),
        )

    if stage in ("all", "eda"):
        eda_res = _run_step("6_eda_analysis", run_eda)
        summary["eda_summary"] = eda_res

    if stage in ("all", "features"):
        fe_res = _run_step("7_feature_engineering", run_feature_engineering)
        summary["feature_summary"] = fe_res["summary"]

    if stage in ("all", "train"):
        tr_res = _run_step("8_model_training_and_backtest", run_backtest_and_train)
        summary["selected_model"] = tr_res["selected_model"]

    if stage in ("all", "forecast"):
        fc_res = _run_step("9_forecast_generation", generate_forecasts)
        summary["submission_validation"] = fc_res["validation_report"]

    if stage == "validate":
        import pandas as pd

        sub_df = pd.read_csv(PROJECT_ROOT / "outputs" / "forecasts" / "final_submission.csv")
        raw_test = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "test.csv", low_memory=False)
        sm = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "cleaned_sku_master.csv")
        val_rep = _run_step(
            "9_validate_submission",
            lambda: validate_submission(
                sub_df,
                raw_test,
                sm,
                report_path=PROJECT_ROOT / "outputs" / "forecasts" / "submission_validation_report.json",
            ),
        )
        summary["submission_validation"] = val_rep
        if not val_rep["valid"]:
            raise ValueError(f"Submission validation failed: {val_rep['errors']}")

    summary["total_elapsed_sec"] = round(time.perf_counter() - t0, 2)
    out_rep = PROJECT_ROOT / "outputs" / "reports" / "pipeline_execution_summary.json"
    out_rep.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    LOGGER.info("Pipeline completed in %.2fs", summary["total_elapsed_sec"])
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="MKS Demand Intelligence Control Tower Pipeline")
    parser.add_argument(
        "--stage",
        default="all",
        choices=["all", "profile", "clean", "eda", "features", "train", "forecast", "validate"],
        help="Pipeline stage to execute (default: all)",
    )
    args = parser.parse_args()
    run_pipeline(stage=args.stage)


if __name__ == "__main__":
    main()
