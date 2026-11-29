"""Recursive 19-month forecasting, P10/P50/P90 intervals, hierarchical aggregation, and submission generation."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.data_loader import PROJECT_ROOT
from src.feature_engineering import (
    N_TOTAL_MONTHS,
    TEST_START_IDX,
    DemandPanel,
    build_demand_panel,
    extract_step_features,
)
from src.model_training import (
    _apply_lifecycle_zero_rules,
    _classify_series_sbc_at_cutoff,
    _fit_croston_sba_levels,
    _forecast_baseline_horizon,
    _prepare_ml_frames,
    compute_regime_horizon_ensemble,
    recursive_hurdle_forecast,
    recursive_ml_forecast,
)
from src.validation import SUBMISSION_COLUMNS, validate_submission

LOGGER = logging.getLogger(__name__)


def _forecast_quantile_horizon(
    panel: DemandPanel,
    point_work_mat: np.ndarray,
    model: Any,
    val_start_t: int,
    val_end_t: int,
    feature_columns: list[str],
) -> np.ndarray:
    """Evaluate quantile LightGBM along the recursive state matrix."""
    n_series = point_work_mat.shape[0]
    horizon = val_end_t - val_start_t + 1
    q_mat = np.zeros((n_series, horizon), dtype=np.float64)

    for h_i, t in enumerate(range(val_start_t, val_end_t + 1)):
        active_s = np.where(panel.active_mask[:, t])[0]
        if len(active_s) == 0:
            continue
        x_step = extract_step_features(panel, point_work_mat, t, series_indices=active_s)[
            feature_columns
        ]
        x_in, _ = _prepare_ml_frames(x_step)
        p = np.asarray(model.predict(x_in), dtype=np.float64)
        p = _apply_lifecycle_zero_rules(p, panel, active_s, t)
        q_mat[active_s, h_i] = p
    return q_mat


def _apply_macro_deltas(
    panel: DemandPanel,
    pmi_delta: float = 0.0,
    auto_prod_delta: float = 0.0,
    raw_mat_delta: float = 0.0,
    ev_index_delta: float = 0.0,
) -> DemandPanel:
    """Create a shallow panel copy with perturbed future macro indicators (>= TEST_START_IDX)."""
    if (
        pmi_delta == 0.0
        and auto_prod_delta == 0.0
        and raw_mat_delta == 0.0
        and ev_index_delta == 0.0
    ):
        return panel

    new_macro = panel.macro_features.copy()
    delta_map = {
        "ISM_Manufacturing_PMI": pmi_delta,
        "Auto_Production_YoY_Pct": auto_prod_delta,
        "Raw_Material_Cost_Index": raw_mat_delta,
        "EV_Adoption_Index": ev_index_delta,
    }
    for j, name in enumerate(panel.macro_feature_names):
        for ind_key, d_val in delta_map.items():
            if d_val == 0.0 or ind_key not in name or "_diff3" in name:
                continue
            lag_k = int(name.split("_lag")[-1]) if "_lag" in name else 0
            eff_start = min(N_TOTAL_MONTHS, TEST_START_IDX + lag_k)
            if eff_start < N_TOTAL_MONTHS:
                new_macro[eff_start:, j] += d_val

    return DemandPanel(
        series_meta=panel.series_meta,
        month_list=panel.month_list,
        demand_mat=panel.demand_mat,
        observed_mask=panel.observed_mask,
        active_mask=panel.active_mask,
        customer_mat=panel.customer_mat,
        channel_mat=panel.channel_mat,
        price_mat=panel.price_mat,
        pred_series_idx=panel.pred_series_idx,
        macro_features=new_macro,
        macro_feature_names=panel.macro_feature_names,
        event_features=panel.event_features,
        event_feature_names=panel.event_feature_names,
        cat_encoders=panel.cat_encoders,
        test_index_map=panel.test_index_map,
    )


def generate_forecasts(
    processed_dir: Path | str | None = None,
    models_dir: Path | str | None = None,
    forecasts_dir: Path | str | None = None,
    reports_dir: Path | str | None = None,
    pmi_delta: float = 0.0,
    auto_prod_delta: float = 0.0,
    raw_mat_delta: float = 0.0,
    ev_index_delta: float = 0.0,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Generate recursive 19-month forecasts, intervals, hierarchical summaries, and final_submission.csv."""
    proc = Path(processed_dir) if processed_dir else PROJECT_ROOT / "data" / "processed"
    mod_dir = Path(models_dir) if models_dir else PROJECT_ROOT / "models"
    out_dir = Path(forecasts_dir) if forecasts_dir else PROJECT_ROOT / "outputs" / "forecasts"
    rep_dir = Path(reports_dir) if reports_dir else PROJECT_ROOT / "outputs" / "reports"
    if save_outputs:
        out_dir.mkdir(parents=True, exist_ok=True)
        rep_dir.mkdir(parents=True, exist_ok=True)

    metadata = json.loads((mod_dir / "model_metadata.json").read_text(encoding="utf-8"))
    feature_columns: list[str] = metadata["feature_columns"]
    long_feature_columns: list[str] = metadata["long_feature_columns"]
    selected_model: str = metadata["selected_model"]

    lgb_model = joblib.load(mod_dir / "lightgbm_model.joblib")
    xgb_model = joblib.load(mod_dir / "xgboost_model.joblib")
    lgb_long_model = joblib.load(mod_dir / "lightgbm_long_model.joblib")
    hurdle_clf = joblib.load(mod_dir / "hurdle_clf.joblib")
    hurdle_reg = joblib.load(mod_dir / "hurdle_reg.joblib")
    lgb_p10 = joblib.load(mod_dir / "lightgbm_p10.joblib")
    lgb_p90 = joblib.load(mod_dir / "lightgbm_p90.joblib")

    calib_path = rep_dir / "backtest_residual_calibration.csv"
    calib_df = pd.read_csv(calib_path) if calib_path.is_file() else pd.DataFrame()

    panel = build_demand_panel(proc)
    panel = _apply_macro_deltas(
        panel,
        pmi_delta=pmi_delta,
        auto_prod_delta=auto_prod_delta,
        raw_mat_delta=raw_mat_delta,
        ev_index_delta=ev_index_delta,
    )

    cutoff_mat = panel.demand_mat.copy()
    cutoff_mat[:, TEST_START_IDX:] = np.nan
    sbc_classes = _classify_series_sbc_at_cutoff(cutoff_mat[:, :TEST_START_IDX])

    val_end_t = N_TOTAL_MONTHS - 1  # 112 (2028-05)
    lgb_preds = recursive_ml_forecast(
        panel, cutoff_mat, lgb_model, "lgb", TEST_START_IDX, val_end_t, feature_columns
    )
    xgb_preds = recursive_ml_forecast(
        panel, cutoff_mat, xgb_model, "xgb", TEST_START_IDX, val_end_t, feature_columns
    )
    lgb_long_preds = recursive_ml_forecast(
        panel, cutoff_mat, lgb_long_model, "lgb", TEST_START_IDX, val_end_t, long_feature_columns
    )
    hurdle_preds = recursive_hurdle_forecast(
        panel, cutoff_mat, hurdle_clf, hurdle_reg, TEST_START_IDX, val_end_t, feature_columns
    )
    hist_seas_preds = _forecast_baseline_horizon(
        panel, cutoff_mat, "Historical_Seasonal_Avg", TEST_START_IDX, val_end_t
    )
    ensemble_preds = compute_regime_horizon_ensemble(
        lgb_preds, xgb_preds, lgb_long_preds, hurdle_preds, hist_seas_preds, sbc_classes
    )

    model_map = {
        "LightGBM": lgb_preds,
        "XGBoost": xgb_preds,
        "LightGBM_LongHorizon": lgb_long_preds,
        "Hurdle_Cycle_LGBM": hurdle_preds,
        "Historical_Seasonal_Avg": hist_seas_preds,
        "Regime_Horizon_Ensemble": ensemble_preds,
    }
    point_preds = model_map.get(selected_model, ensemble_preds)

    # Evaluate calibrated P10 and P90 bands around the selected point forecast
    work_point = cutoff_mat.copy()
    work_point[:, TEST_START_IDX:] = point_preds
    q10_raw = _forecast_quantile_horizon(
        panel, work_point, lgb_p10, TEST_START_IDX, val_end_t, feature_columns
    )
    q90_raw = _forecast_quantile_horizon(
        panel, work_point, lgb_p90, TEST_START_IDX, val_end_t, feature_columns
    )

    test_clean = pd.read_csv(proc / "cleaned_test.csv", low_memory=False)
    tmap = panel.test_index_map
    s_idx = tmap["series_idx"].to_numpy()
    h_idx = tmap["t_idx"].to_numpy() - TEST_START_IDX

    raw_point = point_preds[s_idx, h_idx]
    raw_p10 = q10_raw[s_idx, h_idx]
    raw_p90 = q90_raw[s_idx, h_idx]
    raw_sbc = sbc_classes[s_idx]
    unit_prices = panel.price_mat[s_idx, tmap["t_idx"].to_numpy()]

    launch_dates = test_clean["Launch_Date"].fillna("2000-01").astype(str)
    eol_dates = test_clean["EOL_Date"].fillna("2099-12").astype(str)
    test_dates = test_clean["Date"].astype(str)
    is_live = (test_dates >= launch_dates) & (test_dates <= eol_dates)

    horizon_num = h_idx + 1
    h_buckets = pd.cut(
        horizon_num, bins=[0, 3, 6, 12, 19], labels=["1-3m", "4-6m", "7-12m", "13-19m"]
    ).astype(str)
    if not calib_df.empty:
        calib_map_10 = calib_df.set_index(["horizon_bucket", "Intermittency_Class"])["q10_res"].to_dict()
        calib_map_90 = calib_df.set_index(["horizon_bucket", "Intermittency_Class"])["q90_res"].to_dict()
        emp_p10 = np.array(
            [
                raw_point[i] + calib_map_10.get((h_buckets[i], raw_sbc[i]), -0.25 * raw_point[i])
                for i in range(len(raw_point))
            ]
        )
        emp_p90 = np.array(
            [
                raw_point[i] + calib_map_90.get((h_buckets[i], raw_sbc[i]), 0.35 * raw_point[i])
                for i in range(len(raw_point))
            ]
        )
        p10_comb = 0.5 * raw_p10 + 0.5 * emp_p10
        p90_comb = 0.5 * raw_p90 + 0.5 * emp_p90
    else:
        p10_comb = raw_p10
        p90_comb = raw_p90

    point_int = np.where(is_live, np.maximum(np.rint(raw_point), 0), 0).astype(np.int64)
    p10_int = np.where(
        is_live, np.maximum(np.rint(np.minimum(p10_comb, point_int)), 0), 0
    ).astype(np.int64)
    p90_int = np.where(
        is_live, np.maximum(np.rint(np.maximum(p90_comb, point_int)), point_int), 0
    ).astype(np.int64)
    p50_int = point_int.copy()

    submission_df = pd.DataFrame(
        {
            "Date": test_clean["Date"].astype(str),
            "SKU_ID": test_clean["SKU_ID"].astype(str),
            "Region": test_clean["Region"].astype(str),
            "Units_Sold_Forecast": point_int,
        }
    )[SUBMISSION_COLUMNS]

    intervals_df = pd.DataFrame(
        {
            "Date": test_clean["Date"].astype(str),
            "Year": test_clean["Year"].astype(int),
            "Month": test_clean["Month"].astype(int),
            "SKU_ID": test_clean["SKU_ID"].astype(str),
            "SKU_Description": test_clean["SKU_Description"].astype(str),
            "Product_Family": test_clean["Product_Family"].astype(str),
            "Business_Unit": test_clean["Business_Unit"].astype(str),
            "Region": test_clean["Region"].astype(str),
            "Sales_Channel": test_clean["Sales_Channel"].astype(str),
            "Customer_Name": test_clean["Customer_Name"].astype(str),
            "Powertrain_Application": test_clean["Powertrain_Application"].astype(str),
            "Lifecycle_Status": test_clean["Lifecycle_Status"].astype(str),
            "Launch_Date": test_clean["Launch_Date"].astype(str),
            "EOL_Date": test_clean["EOL_Date"],
            "Replaces_SKU": test_clean["Replaces_SKU"],
            "Intermittency_Class": raw_sbc,
            "Unit_Price_USD": np.round(unit_prices, 2),
            "Units_Sold_Forecast": point_int,
            "P10_Forecast": p10_int,
            "P50_Forecast": p50_int,
            "P90_Forecast": p90_int,
            "Forecast_Revenue_USD": np.round(point_int * unit_prices, 2),
            "P90_Revenue_USD": np.round(p90_int * unit_prices, 2),
            "Selected_Model": selected_model,
        }
    )

    forecast_summary = (
        intervals_df.groupby("Date", as_index=False)
        .agg(
            Units_Sold_Forecast=("Units_Sold_Forecast", "sum"),
            P10_Forecast=("P10_Forecast", "sum"),
            P50_Forecast=("P50_Forecast", "sum"),
            P90_Forecast=("P90_Forecast", "sum"),
            Forecast_Revenue_USD=("Forecast_Revenue_USD", "sum"),
            Active_Forecast_Rows=("Units_Sold_Forecast", lambda s: int((s > 0).sum())),
        )
        .sort_values("Date")
    )
    family_forecast = (
        intervals_df.groupby(["Date", "Product_Family"], as_index=False)
        .agg(
            Units_Sold_Forecast=("Units_Sold_Forecast", "sum"),
            P10_Forecast=("P10_Forecast", "sum"),
            P90_Forecast=("P90_Forecast", "sum"),
            Forecast_Revenue_USD=("Forecast_Revenue_USD", "sum"),
        )
        .sort_values(["Date", "Product_Family"])
    )
    regional_forecast = (
        intervals_df.groupby(["Date", "Region"], as_index=False)
        .agg(
            Units_Sold_Forecast=("Units_Sold_Forecast", "sum"),
            P10_Forecast=("P10_Forecast", "sum"),
            P90_Forecast=("P90_Forecast", "sum"),
            Forecast_Revenue_USD=("Forecast_Revenue_USD", "sum"),
        )
        .sort_values(["Date", "Region"])
    )
    sku_forecast = (
        intervals_df.groupby(
            ["SKU_ID", "Product_Family", "Powertrain_Application", "Lifecycle_Status"],
            as_index=False,
        )
        .agg(
            Total_19M_Forecast=("Units_Sold_Forecast", "sum"),
            P10_19M_Forecast=("P10_Forecast", "sum"),
            P90_19M_Forecast=("P90_Forecast", "sum"),
            Total_19M_Revenue_USD=("Forecast_Revenue_USD", "sum"),
        )
        .sort_values("Total_19M_Forecast", ascending=False)
    )

    tot_sub = int(submission_df["Units_Sold_Forecast"].sum())
    tot_fam = int(family_forecast["Units_Sold_Forecast"].sum())
    tot_reg = int(regional_forecast["Units_Sold_Forecast"].sum())
    tot_sku = int(sku_forecast["Total_19M_Forecast"].sum())
    if not (tot_sub == tot_fam == tot_reg == tot_sku):
        raise AssertionError(
            f"Hierarchical reconciliation mismatch: sub={tot_sub}, fam={tot_fam}, reg={tot_reg}, sku={tot_sku}"
        )

    validation_report: dict[str, Any] = {}
    if save_outputs:
        raw_test = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "test.csv", low_memory=False)
        sku_master_clean = pd.read_csv(proc / "cleaned_sku_master.csv")

        submission_df.to_csv(out_dir / "final_submission.csv", index=False)
        forecast_summary.to_csv(out_dir / "forecast_summary.csv", index=False)
        intervals_df.to_csv(out_dir / "forecast_intervals.csv", index=False)
        family_forecast.to_csv(out_dir / "family_forecast.csv", index=False)
        regional_forecast.to_csv(out_dir / "regional_forecast.csv", index=False)
        sku_forecast.to_csv(out_dir / "sku_forecast.csv", index=False)

        validation_report = validate_submission(
            submission_df,
            raw_test,
            sku_master_clean,
            report_path=out_dir / "submission_validation_report.json",
        )
        if not validation_report["valid"]:
            raise ValueError(f"Submission validation failed: {validation_report['errors']}")

        LOGGER.info(
            "Saved validated final_submission.csv (%d rows, sum=%d units, selected_model=%s)",
            len(submission_df),
            tot_sub,
            selected_model,
        )

    return {
        "submission": submission_df,
        "intervals": intervals_df,
        "forecast_summary": forecast_summary,
        "family_forecast": family_forecast,
        "regional_forecast": regional_forecast,
        "sku_forecast": sku_forecast,
        "validation_report": validation_report,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    out = generate_forecasts()
    print("=== SUBMISSION VALIDATION ===")
    print(json.dumps(out["validation_report"], indent=2))
    print("=== FORECAST SUMMARY (19 MONTHS) ===")
    print(out["forecast_summary"].to_string(index=False))
