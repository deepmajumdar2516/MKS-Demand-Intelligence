"""Model training, rolling-origin 19-month backtesting, and artifact persistence (Stage 4)."""

from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

from src.data_loader import PROJECT_ROOT
from src.evaluation import evaluate_backtest_predictions
from src.feature_engineering import (
    HIST_END_IDX,
    MONTH_TO_IDX,
    DemandPanel,
    build_demand_panel,
    build_training_dataset,
    extract_step_features,
)

LOGGER = logging.getLogger(__name__)
RANDOM_SEED = 42

CATEGORICAL_COLS = [
    "Product_Family_code",
    "Business_Unit_code",
    "Region_code",
    "Size_Class_code",
    "Powertrain_Application_code",
    "Lifecycle_Status_code",
    "Customer_Name_code",
    "Sales_Channel_code",
    "intermittency_code",
]

# Short-range recursive features excluded from the horizon-invariant Long-Range ML model
SHORT_LAG_COLS = {
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_4",
    "lag_6",
    "roll_mean_3",
    "roll_mean_6",
    "roll_std_3",
    "roll_std_6",
    "roll_median_3",
    "roll_median_6",
    "ewm_mean_3",
    "ewm_mean_6",
    "recent_trend_3_vs_12",
    "yoy_ratio_1_vs_13",
    "zero_rate_shift_6_vs_24",
    "months_since_last_order",
    "last_nonzero_demand",
    "nonzero_roll_mean_6",
    "roll_zero_rate_6",
    "cycle_phase_ratio",
    "cycle_due_flag",
    "expected_sba_level",
}

# Two chronological 19-month rolling-origin backtest folds
BACKTEST_FOLDS: list[dict[str, Any]] = [
    {
        "fold": "Fold1_2023_10_to_2025_04",
        "train_end_t": MONTH_TO_IDX["2023-09"],  # 56
        "val_start_t": MONTH_TO_IDX["2023-10"],  # 57
        "val_end_t": MONTH_TO_IDX["2025-04"],    # 75 (19 months)
    },
    {
        "fold": "Fold2_2025_04_to_2026_10",
        "train_end_t": MONTH_TO_IDX["2025-03"],  # 74
        "val_start_t": MONTH_TO_IDX["2025-04"],  # 75
        "val_end_t": MONTH_TO_IDX["2026-10"],    # 93 (19 months)
    },
]


def _classify_series_sbc_at_cutoff(demand_slice: np.ndarray) -> np.ndarray:
    """Classify each series into SBC intermittency class using ONLY data <= cutoff."""
    pos_mask = np.isfinite(demand_slice) & (demand_slice > 0)
    nz_cnt = pos_mask.sum(axis=1)
    first_col = np.argmax(pos_mask, axis=1)
    w_len = demand_slice.shape[1]
    last_col = (w_len - 1) - np.argmax(pos_mask[:, ::-1], axis=1)
    adi = np.where(
        nz_cnt >= 2,
        (last_col - first_col) / np.maximum(nz_cnt - 1, 1),
        np.where(nz_cnt == 1, np.maximum(w_len - last_col, 1), 1.0),
    )
    nz_vals = np.where(pos_mask, demand_slice, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean_nz = np.nanmean(nz_vals, axis=1)
        std_nz = np.nanstd(nz_vals, axis=1)
    cv2 = np.where(nz_cnt >= 2, (std_nz / np.maximum(mean_nz, 1e-9)) ** 2, 0.0)

    out = np.full(demand_slice.shape[0], "Smooth", dtype=object)
    out[(adi < 1.32) & (cv2 >= 0.49)] = "Erratic"
    out[(adi >= 1.32) & (cv2 < 0.49)] = "Intermittent"
    out[(adi >= 1.32) & (cv2 >= 0.49)] = "Lumpy"
    return out


def _fit_croston_sba_levels(
    hist_slice: np.ndarray,
    alpha: float = 0.20,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit vectorized Croston and SBA demand-rate estimates strictly on hist_slice."""
    n, t_len = hist_slice.shape
    obs_mask = np.isfinite(hist_slice)
    pos_mask = obs_mask & (hist_slice > 0)
    nz_cnt = pos_mask.sum(axis=1)

    z_hat = np.full(n, np.nan, dtype=np.float64)
    p_hat = np.ones(n, dtype=np.float64)
    since_prev = np.zeros(n, dtype=np.float64)
    started = np.zeros(n, dtype=bool)

    for c in range(t_len):
        since_prev = np.where(started & obs_mask[:, c], since_prev + 1.0, since_prev)
        hit = pos_mask[:, c]
        if hit.any():
            first_hit = hit & (~started)
            next_hit = hit & started
            if first_hit.any():
                z_hat[first_hit] = hist_slice[first_hit, c]
                p_hat[first_hit] = 1.0
                since_prev[first_hit] = 0.0
                started[first_hit] = True
            if next_hit.any():
                z_hat[next_hit] = alpha * hist_slice[next_hit, c] + (1.0 - alpha) * z_hat[next_hit]
                p_hat[next_hit] = (
                    alpha * np.maximum(since_prev[next_hit], 1.0) + (1.0 - alpha) * p_hat[next_hit]
                )
                since_prev[next_hit] = 0.0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        series_mean = np.nanmean(hist_slice, axis=1)
    series_mean = np.where(np.isfinite(series_mean), series_mean, 0.0)

    croston = np.where(nz_cnt >= 2, z_hat / np.maximum(p_hat, 1.0), series_mean)
    sba = np.where(
        nz_cnt >= 2,
        (1.0 - alpha / 2.0) * (z_hat / np.maximum(p_hat, 1.0)),
        series_mean,
    )
    return np.maximum(croston, 0.0), np.maximum(sba, 0.0)


def _apply_lifecycle_zero_rules(
    preds: np.ndarray,
    panel: DemandPanel,
    s_idx: np.ndarray,
    t_idx: int,
) -> np.ndarray:
    """Enforce zero demand before Launch_Date and after EOL_Date."""
    meta = panel.series_meta.iloc[s_idx]
    launch_t = meta["launch_t_idx"].to_numpy()
    eol_t = meta["eol_t_idx"].to_numpy()
    valid_lifecycle = (t_idx >= launch_t) & (t_idx <= eol_t)
    out = np.where(valid_lifecycle, preds, 0.0)
    return np.clip(out, 0.0, None)


def _forecast_baseline_horizon(
    panel: DemandPanel,
    cutoff_mat: np.ndarray,
    method: str,
    val_start_t: int,
    val_end_t: int,
) -> np.ndarray:
    """Recursively forecast a baseline or intermittent method over [val_start_t..val_end_t]."""
    n_series = cutoff_mat.shape[0]
    horizon = val_end_t - val_start_t + 1
    preds_mat = np.zeros((n_series, horizon), dtype=np.float64)
    work = cutoff_mat.copy()

    croston_lvl, sba_lvl = _fit_croston_sba_levels(work[:, :val_start_t])
    all_idx = np.arange(n_series, dtype=np.int32)

    for h_i, t in enumerate(range(val_start_t, val_end_t + 1)):
        hist = work[:, :t]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            if method == "Seasonal_Naive":
                raw_p = hist[:, -12] if hist.shape[1] >= 12 else np.full(n_series, np.nan)
                fallback = np.nanmean(hist[:, max(0, t - 6) :], axis=1)
                p = np.where(np.isfinite(raw_p), raw_p, fallback)
            elif method == "Moving_Average":
                p = np.nanmean(hist[:, max(0, t - 6) :], axis=1)
            elif method == "Historical_Seasonal_Avg":
                same_cols = [c for c in range(t - 12, -1, -12)]
                s_avg = (
                    np.nanmean(hist[:, same_cols], axis=1)
                    if same_cols
                    else np.full(n_series, np.nan)
                )
                fallback = np.nanmean(hist[:, max(0, t - 6) :], axis=1)
                p = np.where(np.isfinite(s_avg), s_avg, fallback)
            elif method == "Croston":
                p = croston_lvl.copy()
            elif method == "SBA":
                p = sba_lvl.copy()
            else:
                raise ValueError(f"Unknown baseline method: {method}")

            # Cold-start predecessor fallback
            pred_idx = panel.pred_series_idx
            has_pred = pred_idx >= 0
            no_own = ~np.isfinite(p)
            if (has_pred & no_own).any():
                m_fix = has_pred & no_own
                p_ids = pred_idx[m_fix]
                p_fallback = np.nanmean(work[p_ids, max(0, t - 3) : t], axis=1)
                age = t - panel.series_meta["launch_t_idx"].to_numpy()[m_fix]
                ramp_w = np.where(age <= 0, 0.25, np.where(age == 1, 0.55, np.where(age == 2, 0.80, 1.0)))
                p[m_fix] = p_fallback * ramp_w

        p = np.where(np.isfinite(p), p, 0.0)
        p = _apply_lifecycle_zero_rules(p, panel, all_idx, t)
        preds_mat[:, h_i] = p
        work[:, t] = p

    return preds_mat


def _prepare_ml_frames(X: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Prepare feature matrices for LightGBM (with categorical dtype) and XGBoost."""
    x_lgb = X.copy()
    for col in CATEGORICAL_COLS:
        if col in x_lgb.columns:
            x_lgb[col] = x_lgb[col].fillna(-1).astype(int).astype("category")
    x_xgb = X.astype(np.float32)
    return x_lgb, x_xgb


def fit_xgboost_model(X_train: pd.DataFrame, y_train: np.ndarray) -> xgb.XGBRegressor:
    """Train global XGBoost forecasting model."""
    _, x_xgb = _prepare_ml_frames(X_train)
    model = xgb.XGBRegressor(
        n_estimators=360,
        max_depth=6,
        learning_rate=0.055,
        subsample=0.85,
        colsample_bytree=0.80,
        min_child_weight=20,
        reg_alpha=1.0,
        reg_lambda=2.0,
        objective="reg:squarederror",
        tree_method="hist",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    model.fit(x_xgb, y_train, verbose=False)
    return model


def fit_lightgbm_model(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    objective: str = "regression",
    alpha: float | None = None,
    n_estimators: int = 400,
    num_leaves: int = 47,
) -> lgb.LGBMRegressor:
    """Train global LightGBM forecasting model (point or quantile)."""
    x_lgb, _ = _prepare_ml_frames(X_train)
    params: dict[str, Any] = {
        "n_estimators": n_estimators,
        "num_leaves": num_leaves,
        "learning_rate": 0.05,
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.80,
        "min_child_samples": 30,
        "reg_alpha": 0.5,
        "reg_lambda": 2.0,
        "objective": objective,
        "random_state": RANDOM_SEED,
        "n_jobs": -1,
        "verbose": -1,
    }
    if alpha is not None:
        params["alpha"] = alpha
    model = lgb.LGBMRegressor(**params)
    model.fit(x_lgb, y_train)
    return model


def fit_hurdle_models(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
) -> tuple[lgb.LGBMClassifier, lgb.LGBMRegressor]:
    """Train two-stage hurdle models: order occurrence classifier + conditional size regressor."""
    x_lgb, _ = _prepare_ml_frames(X_train)
    y_bin = (y_train > 0).astype(int)

    clf = lgb.LGBMClassifier(
        n_estimators=260,
        num_leaves=31,
        learning_rate=0.05,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.80,
        min_child_samples=30,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbose=-1,
    )
    clf.fit(x_lgb, y_bin)

    nz_mask = y_train > 0
    reg = lgb.LGBMRegressor(
        n_estimators=320,
        num_leaves=47,
        learning_rate=0.05,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.80,
        min_child_samples=25,
        reg_alpha=0.5,
        reg_lambda=2.0,
        objective="regression",
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbose=-1,
    )
    reg.fit(x_lgb.loc[nz_mask], y_train[nz_mask])
    return clf, reg


def recursive_ml_forecast(
    panel: DemandPanel,
    cutoff_mat: np.ndarray,
    model: Any,
    model_kind: str,
    val_start_t: int,
    val_end_t: int,
    feature_columns: list[str],
    cold_start_blend: bool = True,
) -> np.ndarray:
    """Recursively predict across [val_start_t..val_end_t] updating lagged demand state step by step."""
    n_series = cutoff_mat.shape[0]
    horizon = val_end_t - val_start_t + 1
    preds_mat = np.zeros((n_series, horizon), dtype=np.float64)
    work = cutoff_mat.copy()

    for h_i, t in enumerate(range(val_start_t, val_end_t + 1)):
        active_s = np.where(panel.active_mask[:, t])[0]
        if len(active_s) == 0:
            continue
        x_step = extract_step_features(panel, work, t, series_indices=active_s)[feature_columns]
        if model_kind == "lgb":
            x_in, _ = _prepare_ml_frames(x_step)
        else:
            _, x_in = _prepare_ml_frames(x_step)

        p = np.asarray(model.predict(x_in), dtype=np.float64)
        p = np.clip(p, 0.0, None)

        if cold_start_blend and "pred_expected_ramp" in x_step.columns:
            has_own_hist = np.any(np.isfinite(work[active_s, :t]), axis=1)
            ramp_anchor = x_step["pred_expected_ramp"].to_numpy(dtype=np.float64)
            cs_mask = (~has_own_hist) & np.isfinite(ramp_anchor)
            if cs_mask.any():
                p[cs_mask] = 0.4 * p[cs_mask] + 0.6 * ramp_anchor[cs_mask]

        p = _apply_lifecycle_zero_rules(p, panel, active_s, t)
        preds_mat[active_s, h_i] = p
        work[active_s, t] = p

    return preds_mat


def recursive_hurdle_forecast(
    panel: DemandPanel,
    cutoff_mat: np.ndarray,
    clf: lgb.LGBMClassifier,
    reg: lgb.LGBMRegressor,
    val_start_t: int,
    val_end_t: int,
    feature_columns: list[str],
    prob_threshold: float = 0.48,
) -> np.ndarray:
    """Two-stage cycle-preserving recursive forecast: preserves exact 0s to protect cycle cadence."""
    n_series = cutoff_mat.shape[0]
    horizon = val_end_t - val_start_t + 1
    preds_mat = np.zeros((n_series, horizon), dtype=np.float64)
    work = cutoff_mat.copy()

    for h_i, t in enumerate(range(val_start_t, val_end_t + 1)):
        active_s = np.where(panel.active_mask[:, t])[0]
        if len(active_s) == 0:
            continue
        x_step = extract_step_features(panel, work, t, series_indices=active_s)[feature_columns]
        x_in, _ = _prepare_ml_frames(x_step)

        prob_nz = clf.predict_proba(x_in)[:, 1]
        size_pred = np.clip(np.asarray(reg.predict(x_in), dtype=np.float64), 0.0, None)
        # Gate intermittent off-cycle months cleanly to 0.0 so cycle features remain uncorrupted
        is_intermittent = x_step["adi_hist"].to_numpy() >= 1.32
        p = np.where(
            is_intermittent,
            np.where(prob_nz >= prob_threshold, size_pred, 0.0),
            prob_nz * size_pred,
        )

        if "pred_expected_ramp" in x_step.columns:
            has_own_hist = np.any(np.isfinite(work[active_s, :t]), axis=1)
            ramp_anchor = x_step["pred_expected_ramp"].to_numpy(dtype=np.float64)
            cs_mask = (~has_own_hist) & np.isfinite(ramp_anchor)
            if cs_mask.any():
                p[cs_mask] = 0.4 * p[cs_mask] + 0.6 * ramp_anchor[cs_mask]

        p = _apply_lifecycle_zero_rules(p, panel, active_s, t)
        preds_mat[active_s, h_i] = p
        work[active_s, t] = p

    return preds_mat


def compute_regime_horizon_ensemble(
    lgb_preds: np.ndarray,
    xgb_preds: np.ndarray,
    lgb_long_preds: np.ndarray,
    hurdle_preds: np.ndarray,
    hist_seas_preds: np.ndarray,
    sbc_classes: np.ndarray,
) -> np.ndarray:
    """Combine short-lag ML, horizon-invariant ML, and cycle-preserving Hurdle+Seasonal by SBC regime & horizon."""
    n_series, horizon = lgb_preds.shape
    h_vals = np.arange(1, horizon + 1, dtype=np.float64)[None, :]
    # Smoothly shift weight from short-lag recursive ML toward horizon-invariant Long ML over 19m
    w_short = np.where(h_vals <= 3, 0.55, np.where(h_vals <= 6, 0.35, 0.15))
    w_long = 1.0 - w_short

    rec_ml = 0.50 * lgb_preds + 0.50 * xgb_preds
    smooth_pred = w_short * rec_ml + w_long * lgb_long_preds

    # For Intermittent / Lumpy series, preserve customer cycle cadence via Hurdle + Historical Seasonal Anchor
    sparse_pred = 0.50 * hurdle_preds + 0.30 * hist_seas_preds + 0.20 * lgb_long_preds

    is_sparse = np.isin(sbc_classes, ["Intermittent", "Lumpy"])[:, None]
    return np.where(is_sparse, sparse_pred, smooth_pred)


def run_backtest_and_train(
    processed_dir: Path | str | None = None,
    models_dir: Path | str | None = None,
    reports_dir: Path | str | None = None,
    figures_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Execute rolling-origin 19m backtesting across 9 models, evaluate, and train final models."""
    proc = Path(processed_dir) if processed_dir else PROJECT_ROOT / "data" / "processed"
    mod_dir = Path(models_dir) if models_dir else PROJECT_ROOT / "models"
    rep_dir = Path(reports_dir) if reports_dir else PROJECT_ROOT / "outputs" / "reports"
    fig_dir = Path(figures_dir) if figures_dir else PROJECT_ROOT / "outputs" / "figures"
    mod_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    panel = build_demand_panel(proc)
    all_records: list[pd.DataFrame] = []
    feature_columns: list[str] = []
    long_feature_columns: list[str] = []

    baseline_names = [
        "Seasonal_Naive",
        "Moving_Average",
        "Historical_Seasonal_Avg",
        "Croston",
        "SBA",
    ]

    for fold_cfg in BACKTEST_FOLDS:
        fold_name = fold_cfg["fold"]
        train_end_t = fold_cfg["train_end_t"]
        val_start_t = fold_cfg["val_start_t"]
        val_end_t = fold_cfg["val_end_t"]
        LOGGER.info(
            "Running backtest %s (train<=%s, val=%s..%s)",
            fold_name,
            panel.month_list[train_end_t],
            panel.month_list[val_start_t],
            panel.month_list[val_end_t],
        )

        cutoff_mat = panel.demand_mat.copy()
        cutoff_mat[:, val_start_t:] = np.nan

        sbc_at_cutoff = _classify_series_sbc_at_cutoff(cutoff_mat[:, :val_start_t])

        X_tr, y_tr, _ = build_training_dataset(panel, start_t=12, end_t=train_end_t)
        feature_columns = list(X_tr.columns)
        long_feature_columns = [c for c in feature_columns if c not in SHORT_LAG_COLS]

        lgb_model = fit_lightgbm_model(X_tr, y_tr, objective="regression")
        xgb_model = fit_xgboost_model(X_tr, y_tr)
        lgb_long_model = fit_lightgbm_model(
            X_tr[long_feature_columns], y_tr, objective="regression"
        )
        hurdle_clf, hurdle_reg = fit_hurdle_models(X_tr, y_tr)

        model_preds: dict[str, np.ndarray] = {}
        for b_name in baseline_names:
            model_preds[b_name] = _forecast_baseline_horizon(
                panel, cutoff_mat, b_name, val_start_t, val_end_t
            )
        model_preds["LightGBM"] = recursive_ml_forecast(
            panel, cutoff_mat, lgb_model, "lgb", val_start_t, val_end_t, feature_columns
        )
        model_preds["XGBoost"] = recursive_ml_forecast(
            panel, cutoff_mat, xgb_model, "xgb", val_start_t, val_end_t, feature_columns
        )
        model_preds["LightGBM_LongHorizon"] = recursive_ml_forecast(
            panel, cutoff_mat, lgb_long_model, "lgb", val_start_t, val_end_t, long_feature_columns
        )
        model_preds["Hurdle_Cycle_LGBM"] = recursive_hurdle_forecast(
            panel, cutoff_mat, hurdle_clf, hurdle_reg, val_start_t, val_end_t, feature_columns
        )
        model_preds["Regime_Horizon_Ensemble"] = compute_regime_horizon_ensemble(
            model_preds["LightGBM"],
            model_preds["XGBoost"],
            model_preds["LightGBM_LongHorizon"],
            model_preds["Hurdle_Cycle_LGBM"],
            model_preds["Historical_Seasonal_Avg"],
            sbc_at_cutoff,
        )

        for h_i, t in enumerate(range(val_start_t, val_end_t + 1)):
            obs_active = panel.active_mask[:, t] & panel.observed_mask[:, t]
            s_idx = np.where(obs_active)[0]
            if len(s_idx) == 0:
                continue
            y_true = panel.demand_mat[s_idx, t]
            skus = panel.series_meta["SKU_ID"].iloc[s_idx].to_numpy()
            fams = panel.series_meta["Product_Family"].iloc[s_idx].to_numpy()
            regs = panel.series_meta["Region"].iloc[s_idx].to_numpy()
            sbcs = sbc_at_cutoff[s_idx]

            for m_name, p_mat in model_preds.items():
                all_records.append(
                    pd.DataFrame(
                        {
                            "fold": fold_name,
                            "Date": panel.month_list[t],
                            "horizon": h_i + 1,
                            "SKU_ID": skus,
                            "Product_Family": fams,
                            "Region": regs,
                            "Intermittency_Class": sbcs,
                            "model": m_name,
                            "y_true": y_true,
                            "y_pred": p_mat[s_idx, h_i],
                        }
                    )
                )

    backtest_df = pd.concat(all_records, ignore_index=True)
    eval_tables = evaluate_backtest_predictions(backtest_df, reports_dir=rep_dir, figures_dir=fig_dir)

    best_model_name = str(eval_tables["overall"].iloc[0]["model"])
    best_bt = backtest_df[backtest_df["model"] == best_model_name].copy()
    best_bt["residual"] = best_bt["y_true"] - best_bt["y_pred"]
    best_bt["horizon_bucket"] = pd.cut(
        best_bt["horizon"],
        bins=[0, 3, 6, 12, 19],
        labels=["1-3m", "4-6m", "7-12m", "13-19m"],
    ).astype(str)
    calib = (
        best_bt.groupby(["horizon_bucket", "Intermittency_Class"], as_index=False)
        .agg(
            q10_res=("residual", lambda s: float(np.quantile(s, 0.10))),
            q90_res=("residual", lambda s: float(np.quantile(s, 0.90))),
            mae=("residual", lambda s: float(np.mean(np.abs(s)))),
        )
    )
    calib.to_csv(rep_dir / "backtest_residual_calibration.csv", index=False)
    backtest_df.to_csv(rep_dir / "backtest_predictions_all.csv", index=False)

    # Train final production models on full historical dataset [12..HIST_END_IDX]
    LOGGER.info("Training final production models on full history (t=12..%d)", HIST_END_IDX)
    X_full, y_full, _ = build_training_dataset(panel, start_t=12, end_t=HIST_END_IDX)
    feature_columns = list(X_full.columns)
    long_feature_columns = [c for c in feature_columns if c not in SHORT_LAG_COLS]

    final_lgb = fit_lightgbm_model(X_full, y_full, objective="regression")
    final_xgb = fit_xgboost_model(X_full, y_full)
    final_lgb_long = fit_lightgbm_model(
        X_full[long_feature_columns], y_full, objective="regression"
    )
    final_hurdle_clf, final_hurdle_reg = fit_hurdle_models(X_full, y_full)
    final_lgb_p10 = fit_lightgbm_model(
        X_full, y_full, objective="quantile", alpha=0.10, n_estimators=220, num_leaves=31
    )
    final_lgb_p90 = fit_lightgbm_model(
        X_full, y_full, objective="quantile", alpha=0.90, n_estimators=220, num_leaves=31
    )

    joblib.dump(final_lgb, mod_dir / "lightgbm_model.joblib")
    joblib.dump(final_xgb, mod_dir / "xgboost_model.joblib")
    joblib.dump(final_lgb_long, mod_dir / "lightgbm_long_model.joblib")
    joblib.dump(final_hurdle_clf, mod_dir / "hurdle_clf.joblib")
    joblib.dump(final_hurdle_reg, mod_dir / "hurdle_reg.joblib")
    joblib.dump(final_lgb_p10, mod_dir / "lightgbm_p10.joblib")
    joblib.dump(final_lgb_p90, mod_dir / "lightgbm_p90.joblib")

    fi_df = pd.DataFrame(
        {
            "feature": feature_columns,
            "importance_gain": final_lgb.booster_.feature_importance(importance_type="gain"),
            "importance_split": final_lgb.booster_.feature_importance(importance_type="split"),
        }
    ).sort_values("importance_gain", ascending=False)
    fi_df.to_csv(rep_dir / "feature_importances.csv", index=False)

    metadata = {
        "random_seed": RANDOM_SEED,
        "training_rows_full": int(len(X_full)),
        "feature_columns": feature_columns,
        "long_feature_columns": long_feature_columns,
        "categorical_cols": CATEGORICAL_COLS,
        "selected_model": best_model_name,
        "model_comparison_top": eval_tables["overall"].to_dict(orient="records"),
    }
    (mod_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "eval_tables": eval_tables,
        "selected_model": best_model_name,
        "metadata": metadata,
        "feature_importances": fi_df,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    res = run_backtest_and_train()
    print("=== MODEL COMPARISON (19-MONTH ROLLING BACKTEST) ===")
    print(res["eval_tables"]["overall"].to_string(index=False))
