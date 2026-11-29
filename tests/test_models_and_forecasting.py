"""Automated tests for Stage 4/5 modeling, evaluation, forecasting, and submission invariants."""

import json
import py_compile

import numpy as np
import pandas as pd

from src.data_loader import PROJECT_ROOT
from src.evaluation import compute_metrics
from src.model_training import _fit_croston_sba_levels
from src.validation import SUBMISSION_COLUMNS, validate_submission


def test_metrics_computation() -> None:
    y_true = np.array([10.0, 20.0, 30.0, 40.0])
    y_pred = np.array([12.0, 18.0, 30.0, 44.0])
    m = compute_metrics(y_true, y_pred)
    assert m["MAE"] == 2.0
    assert abs(m["WAPE_pct"] - 8.0) < 1e-6
    assert abs(m["Bias_pct"] - 4.0) < 1e-6


def test_croston_sba_non_negative() -> None:
    hist = np.array(
        [
            [0.0, 20.0, 0.0, 0.0, 24.0, 0.0, 0.0, 22.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [50.0, 52.0, 48.0, 55.0, 51.0, 49.0, 53.0, 50.0],
        ]
    )
    cro, sba = _fit_croston_sba_levels(hist)
    assert (cro >= 0).all()
    assert (sba >= 0).all()
    assert sba[0] < cro[0]
    assert cro[1] == 0.0


def test_validate_submission_catches_errors() -> None:
    raw_test = pd.DataFrame(
        {
            "Date": ["2026-11", "2027-06"],
            "SKU_ID": ["PTC-005", "PTC-005"],
            "Region": ["Europe", "Europe"],
        }
    )
    sm = pd.DataFrame(
        {
            "SKU_ID": ["PTC-005"],
            "Launch_Date": ["2014-04"],
            "EOL_Date": ["2027-05"],
        }
    )
    bad_sub = pd.DataFrame(
        {
            "Date": ["2026-11", "2027-06"],
            "SKU_ID": ["PTC-005", "PTC-005"],
            "Region": ["Europe", "Europe"],
            "Units_Sold_Forecast": [10, 5],
        }
    )
    res = validate_submission(bad_sub, raw_test, sm)
    assert not res["valid"]
    assert res["post_eol_violations"] == 1


def test_final_submission_and_hierarchy_if_present() -> None:
    fc_dir = PROJECT_ROOT / "outputs" / "forecasts"
    sub_path = fc_dir / "final_submission.csv"
    if not sub_path.is_file():
        return
    sub = pd.read_csv(sub_path)
    raw_test = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "test.csv", low_memory=False)
    sm = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "cleaned_sku_master.csv")
    rep = validate_submission(sub, raw_test, sm)
    assert list(sub.columns) == SUBMISSION_COLUMNS
    assert len(sub) == len(raw_test) == 58219
    assert rep["valid"], f"Submission invalid: {rep['errors']}"
    assert rep["post_eol_violations"] == 0
    assert rep["pre_launch_violations"] == 0

    # Check hierarchical coherence across summary outputs
    fam = pd.read_csv(fc_dir / "family_forecast.csv")
    reg = pd.read_csv(fc_dir / "regional_forecast.csv")
    sku = pd.read_csv(fc_dir / "sku_forecast.csv")
    intervals = pd.read_csv(fc_dir / "forecast_intervals.csv", low_memory=False)

    tot = int(sub["Units_Sold_Forecast"].sum())
    assert tot == int(fam["Units_Sold_Forecast"].sum())
    assert tot == int(reg["Units_Sold_Forecast"].sum())
    assert tot == int(sku["Total_19M_Forecast"].sum())
    assert (intervals["P10_Forecast"] <= intervals["P50_Forecast"]).all()
    assert (intervals["P50_Forecast"] <= intervals["P90_Forecast"]).all()

    # Check cold-start SKUs via Replaces_SKU actually received non-zero demand forecasts
    for cold_sku in ("PMP-020", "PTC-029", "THM-012"):
        assert int(sub.loc[sub["SKU_ID"] == cold_sku, "Units_Sold_Forecast"].sum()) > 0


def test_dashboard_compiles() -> None:
    app_path = PROJECT_ROOT / "dashboard" / "app.py"
    py_compile.compile(str(app_path), doraise=True)
