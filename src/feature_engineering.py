"""Leak-free feature engineering and vectorized state panel for demand forecasting."""

from __future__ import annotations

import json
import logging
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data_loader import PROJECT_ROOT

LOGGER = logging.getLogger(__name__)

ALL_MONTHS: list[str] = [
    f"{y:04d}-{m:02d}"
    for y in range(2019, 2029)
    for m in range(1, 13)
    if ("2019-01" <= f"{y:04d}-{m:02d}" <= "2028-05")
]
MONTH_TO_IDX: dict[str, int] = {m: i for i, m in enumerate(ALL_MONTHS)}
N_TOTAL_MONTHS = len(ALL_MONTHS)  # 113 months: 2019-01 (0) .. 2026-10 (93) .. 2028-05 (112)
HIST_END_IDX = MONTH_TO_IDX["2026-10"]  # 93
TEST_START_IDX = MONTH_TO_IDX["2026-11"]  # 94


@dataclass
class DemandPanel:
    """Compact vectorized panel for leak-free training, rolling backtesting, and recursive inference."""

    series_meta: pd.DataFrame
    month_list: list[str]
    demand_mat: np.ndarray  # (N, T) float64, NaN where missing or future
    observed_mask: np.ndarray  # (N, T) bool, True where valid ground truth observed
    active_mask: np.ndarray  # (N, T) bool, True within Launch..EOL and region entry
    customer_mat: np.ndarray  # (N, T) int32
    channel_mat: np.ndarray  # (N, T) int32
    price_mat: np.ndarray  # (N, T) float64
    pred_series_idx: np.ndarray  # (N,) int32, -1 if no Replaces_SKU
    macro_features: np.ndarray  # (T, M) float64
    macro_feature_names: list[str]
    event_features: np.ndarray  # (N, T, E) float32
    event_feature_names: list[str]
    cat_encoders: dict[str, dict[str, int]]
    test_index_map: pd.DataFrame  # maps cleaned_test rows -> (series_idx, t_idx)


def _build_macro_matrix(macro_clean: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Build macro indicator matrix aligned to ALL_MONTHS with lags 0, 1, 2, 3, 6 and 3m deltas."""
    m_df = macro_clean.set_index("Date").reindex(ALL_MONTHS).sort_index()
    ind_cols = [c for c in m_df.columns if c not in ("Year", "Month")]
    m_df[ind_cols] = m_df[ind_cols].ffill().bfill()

    feat_cols: list[pd.Series] = []
    feat_names: list[str] = []
    for col in ind_cols:
        s = m_df[col].astype(float)
        for lag in (0, 1, 2, 3, 6):
            feat_cols.append(s.shift(lag).bfill())
            feat_names.append(f"macro_{col}_lag{lag}")
        feat_cols.append((s - s.shift(3)).fillna(0.0))
        feat_names.append(f"macro_{col}_diff3")

    mat = np.column_stack([c.to_numpy(dtype=np.float64) for c in feat_cols])
    return mat, feat_names


def _build_event_tensor(
    series_meta: pd.DataFrame,
    customer_mat: np.ndarray,
    channel_mat: np.ndarray,
    events_clean: pd.DataFrame,
    inv_cust: dict[int, str],
    inv_chan: dict[int, str],
) -> tuple[np.ndarray, list[str]]:
    """Precompute per-(series, month) binary/intensity event indicators from events_calendar."""
    n_series = len(series_meta)
    n_months = N_TOTAL_MONTHS
    event_names = [
        "ev_price_change",
        "ev_price_pre_announcement",
        "ev_price_hike_next_2m",
        "ev_holiday",
        "ev_disruption",
        "ev_supply_constraint",
        "ev_customer_event",
        "ev_permanent_capacity",
        "ev_logistics",
        "ev_market_entry",
    ]
    tensor = np.zeros((n_series, n_months, len(event_names)), dtype=np.float32)

    s_fam = series_meta["Product_Family"].to_numpy()
    s_reg = series_meta["Region"].to_numpy()
    cust_str = np.vectorize(lambda x: inv_cust.get(int(x), ""))(customer_mat)
    chan_str = np.vectorize(lambda x: inv_chan.get(int(x), ""))(channel_mat)

    type_to_slot = {
        "Price Change": 0,
        "Announcement": 1,
        "Holiday": 3,
        "Disruption": 4,
        "Supply Constraint": 5,
        "Customer Event": 6,
        "Logistics": 8,
        "Market Entry": 9,
    }

    for _, ev in events_clean.iterrows():
        s_m = str(ev["Start_Month"])
        e_m = str(ev["End_Month"]) if pd.notna(ev["End_Month"]) else "2028-05"
        t0 = MONTH_TO_IDX.get(max(s_m, ALL_MONTHS[0]), 0)
        t1 = MONTH_TO_IDX.get(min(e_m, ALL_MONTHS[-1]), n_months - 1)
        if t1 < t0:
            continue

        sc_type = str(ev["Scope_Type"])
        sc_val = str(ev["Scope_Value"])
        ev_type = str(ev["Event_Type"])
        desc = str(ev["Description"]).lower()

        if sc_type == "Global":
            mask = np.ones((n_series, t1 - t0 + 1), dtype=bool)
        elif sc_type == "Region":
            mask = (s_reg == sc_val)[:, None] * np.ones((1, t1 - t0 + 1), dtype=bool)
        elif sc_type == "Product_Family":
            mask = (s_fam == sc_val)[:, None] * np.ones((1, t1 - t0 + 1), dtype=bool)
        elif sc_type == "Channel":
            mask = chan_str[:, t0 : t1 + 1] == sc_val
        elif sc_type == "Customer":
            parts = [p.strip() for p in sc_val.split("|")]
            if len(parts) == 2:
                c_mask = cust_str[:, t0 : t1 + 1] == parts[0]
                r_mask = (s_reg == parts[1])[:, None]
                mask = c_mask & r_mask
            else:
                mask = cust_str[:, t0 : t1 + 1] == parts[0]
        else:
            continue

        slot = type_to_slot.get(ev_type)
        if slot is not None:
            tensor[:, t0 : t1 + 1, slot] = np.maximum(
                tensor[:, t0 : t1 + 1, slot], mask.astype(np.float32)
            )
        # Forward-buying indicator 1-2 months before scheduled Jan annual price hikes
        if ev_type == "Price Change" and "annual list-price increase" in desc:
            for pre_t in (t0 - 2, t0 - 1):
                if 0 <= pre_t < n_months:
                    tensor[:, pre_t, 2] = 1.0
        # Permanent capacity increase (e.g. EV-052 Helios second line)
        if ev_type == "Customer Event" and "permanent" in desc:
            tensor[:, t0 : t1 + 1, 7] = np.maximum(
                tensor[:, t0 : t1 + 1, 7], mask.astype(np.float32)
            )

    return tensor, event_names


def build_demand_panel(processed_dir: Path | str | None = None) -> DemandPanel:
    """Construct dense multi-series state panel from Stage 2 processed datasets."""
    proc = Path(processed_dir) if processed_dir else PROJECT_ROOT / "data" / "processed"
    ud = pd.read_csv(proc / "unconstrained_demand.csv", low_memory=False)
    test = pd.read_csv(proc / "cleaned_test.csv", low_memory=False)
    sm = pd.read_csv(proc / "cleaned_sku_master.csv")
    macro = pd.read_csv(proc / "cleaned_macro_indicators.csv")
    events = pd.read_csv(proc / "cleaned_events_calendar.csv")

    # Combine all unique (SKU_ID, Region) keys across history and test
    hist_keys = ud[["SKU_ID", "Region"]].drop_duplicates()
    test_keys = test[["SKU_ID", "Region"]].drop_duplicates()
    all_keys = (
        pd.concat([hist_keys, test_keys], ignore_index=True)
        .drop_duplicates()
        .sort_values(["SKU_ID", "Region"])
        .reset_index(drop=True)
    )
    in_test_set = set(zip(test_keys["SKU_ID"], test_keys["Region"]))
    all_keys["in_test"] = [
        (s, r) in in_test_set for s, r in zip(all_keys["SKU_ID"], all_keys["Region"])
    ]

    # Merge SKU master attributes
    sm_cols = sm[
        [
            "SKU_ID",
            "Product_Family",
            "Business_Unit",
            "Size_Class",
            "Powertrain_Application",
            "Launch_Date",
            "EOL_Date",
            "Replaces_SKU",
            "Lifecycle_Status",
        ]
    ].drop_duplicates("SKU_ID")
    series_meta = all_keys.merge(sm_cols, on="SKU_ID", how="left")
    series_meta["series_idx"] = np.arange(len(series_meta), dtype=np.int32)

    key_to_idx: dict[tuple[str, str], int] = {
        (s, r): int(i)
        for i, s, r in zip(
            series_meta["series_idx"], series_meta["SKU_ID"], series_meta["Region"]
        )
    }

    # Map Replaces_SKU predecessor in the same Region
    pred_idx = np.full(len(series_meta), -1, dtype=np.int32)
    for i, row in series_meta.iterrows():
        rep = row["Replaces_SKU"]
        if pd.notna(rep):
            p_i = key_to_idx.get((str(rep), str(row["Region"])), -1)
            pred_idx[i] = p_i

    # Categorical encoders
    cat_cols = [
        "SKU_ID",
        "Product_Family",
        "Business_Unit",
        "Region",
        "Size_Class",
        "Powertrain_Application",
        "Lifecycle_Status",
    ]
    cat_encoders: dict[str, dict[str, int]] = {}
    for col in cat_cols:
        vals = sorted(series_meta[col].dropna().astype(str).unique().tolist())
        enc = {v: idx for idx, v in enumerate(vals)}
        cat_encoders[col] = enc
        series_meta[f"{col}_code"] = series_meta[col].astype(str).map(enc).fillna(-1).astype(np.int32)

    all_custs = sorted(
        set(ud["Customer_Name"].dropna().astype(str))
        | set(test["Customer_Name"].dropna().astype(str))
    )
    all_chans = sorted(
        set(ud["Sales_Channel"].dropna().astype(str))
        | set(test["Sales_Channel"].dropna().astype(str))
    )
    cat_encoders["Customer_Name"] = {v: i for i, v in enumerate(all_custs)}
    cat_encoders["Sales_Channel"] = {v: i for i, v in enumerate(all_chans)}
    inv_cust = {i: v for v, i in cat_encoders["Customer_Name"].items()}
    inv_chan = {i: v for v, i in cat_encoders["Sales_Channel"].items()}

    n_series = len(series_meta)
    demand_mat = np.full((n_series, N_TOTAL_MONTHS), np.nan, dtype=np.float64)
    observed_mask = np.zeros((n_series, N_TOTAL_MONTHS), dtype=bool)
    customer_mat = np.full((n_series, N_TOTAL_MONTHS), -1, dtype=np.int32)
    channel_mat = np.full((n_series, N_TOTAL_MONTHS), -1, dtype=np.int32)
    price_mat = np.full((n_series, N_TOTAL_MONTHS), np.nan, dtype=np.float64)

    # Populate from unconstrained_demand.csv
    ud_sidx = [key_to_idx[(s, r)] for s, r in zip(ud["SKU_ID"], ud["Region"])]
    ud_tidx = [MONTH_TO_IDX[d] for d in ud["Date"]]
    ud_vals = ud["Unconstrained_Demand"].to_numpy(dtype=np.float64)
    ud_cust = ud["Customer_Name"].astype(str).map(cat_encoders["Customer_Name"]).fillna(-1).to_numpy(dtype=np.int32)
    ud_chan = ud["Sales_Channel"].astype(str).map(cat_encoders["Sales_Channel"]).fillna(-1).to_numpy(dtype=np.int32)
    ud_price = ud["Unit_Price_USD"].to_numpy(dtype=np.float64)

    for si, ti, val, ci, ch, pr in zip(ud_sidx, ud_tidx, ud_vals, ud_cust, ud_chan, ud_price):
        if np.isfinite(val):
            demand_mat[si, ti] = val
            observed_mask[si, ti] = True
        if ci >= 0:
            customer_mat[si, ti] = ci
        if ch >= 0:
            channel_mat[si, ti] = ch
        if np.isfinite(pr) and pr > 0:
            price_mat[si, ti] = pr

    # Populate future Customer, Sales_Channel and test_index_map from cleaned_test
    t_sidx = np.array([key_to_idx[(s, r)] for s, r in zip(test["SKU_ID"], test["Region"])], dtype=np.int32)
    t_tidx = np.array([MONTH_TO_IDX[d] for d in test["Date"]], dtype=np.int32)
    t_cust = test["Customer_Name"].astype(str).map(cat_encoders["Customer_Name"]).fillna(-1).to_numpy(dtype=np.int32)
    t_chan = test["Sales_Channel"].astype(str).map(cat_encoders["Sales_Channel"]).fillna(-1).to_numpy(dtype=np.int32)
    customer_mat[t_sidx, t_tidx] = t_cust
    channel_mat[t_sidx, t_tidx] = t_chan

    test_index_map = pd.DataFrame(
        {
            "test_row_idx": np.arange(len(test), dtype=np.int32),
            "series_idx": t_sidx,
            "t_idx": t_tidx,
            "Date": test["Date"].to_numpy(),
            "SKU_ID": test["SKU_ID"].to_numpy(),
            "Region": test["Region"].to_numpy(),
        }
    )

    # Forward/backward fill customer, channel, and price along each series
    for si in range(n_series):
        c_row = pd.Series(customer_mat[si]).replace(-1, np.nan).ffill().bfill().fillna(0)
        customer_mat[si] = c_row.to_numpy(dtype=np.int32)
        ch_row = pd.Series(channel_mat[si]).replace(-1, np.nan).ffill().bfill().fillna(0)
        channel_mat[si] = ch_row.to_numpy(dtype=np.int32)

    # Fill SKU-level list prices across time & project scheduled Jan price hikes (EV-059: +4.5%, EV-065: +4.0%)
    sku_year_price = (
        ud[ud["Unit_Price_USD"] > 0]
        .groupby(["SKU_ID", "Year"])["Unit_Price_USD"]
        .median()
        .to_dict()
    )
    sku_2026_price = (
        ud[(ud["Unit_Price_USD"] > 0) & (ud["Year"] == 2026)]
        .groupby("SKU_ID")["Unit_Price_USD"]
        .median()
        .to_dict()
    )
    sku_any_price = (
        ud[ud["Unit_Price_USD"] > 0].groupby("SKU_ID")["Unit_Price_USD"].median().to_dict()
    )
    for si, row in series_meta.iterrows():
        sku = row["SKU_ID"]
        base_2026 = sku_2026_price.get(sku) or sku_any_price.get(sku)
        if base_2026 is None and pd.notna(row["Replaces_SKU"]):
            base_2026 = sku_2026_price.get(row["Replaces_SKU"]) or sku_any_price.get(row["Replaces_SKU"], 500.0)
        base_2026 = float(base_2026 or 500.0)
        for ti, dt_str in enumerate(ALL_MONTHS):
            if np.isnan(price_mat[si, ti]):
                yr = int(dt_str[:4])
                if yr <= 2026:
                    price_mat[si, ti] = float(sku_year_price.get((sku, yr), base_2026))
                elif yr == 2027:
                    price_mat[si, ti] = round(base_2026 * 1.045, 2)
                else:
                    price_mat[si, ti] = round(base_2026 * 1.045 * 1.040, 2)

    # Active window mask per series (respecting Launch_Date, EOL_Date, MEA entry 2022-01, and test rows)
    active_mask = np.zeros((n_series, N_TOTAL_MONTHS), dtype=bool)
    first_obs = np.full(n_series, N_TOTAL_MONTHS, dtype=np.int32)
    for si in range(n_series):
        obs_t = np.where(observed_mask[si])[0]
        if len(obs_t) > 0:
            first_obs[si] = int(obs_t[0])

    for si, row in series_meta.iterrows():
        launch_str = str(row["Launch_Date"]) if pd.notna(row["Launch_Date"]) else "2019-01"
        if row["Region"] == "Middle East & Africa" and launch_str < "2022-01":
            launch_str = "2022-01"
        start_t = MONTH_TO_IDX.get(max(launch_str, "2019-01"), 0)
        if first_obs[si] < start_t:
            start_t = int(first_obs[si])

        eol_str = str(row["EOL_Date"]) if pd.notna(row["EOL_Date"]) else "2028-05"
        end_t = MONTH_TO_IDX.get(min(eol_str, "2028-05"), N_TOTAL_MONTHS - 1)
        max_hist_or_test = (N_TOTAL_MONTHS - 1) if row["in_test"] else min(HIST_END_IDX, end_t)
        active_end = min(end_t, max_hist_or_test)
        if active_end >= start_t:
            active_mask[si, start_t : active_end + 1] = True

    series_meta["launch_t_idx"] = [
        MONTH_TO_IDX.get(str(d), 0) if pd.notna(d) and str(d) >= "2019-01" else -max(1, (2019 - int(str(d)[:4])) * 12 - (int(str(d)[5:7]) - 1))
        for d in series_meta["Launch_Date"]
    ]
    series_meta["eol_t_idx"] = [
        MONTH_TO_IDX.get(str(d), 999) if pd.notna(d) else 999
        for d in series_meta["EOL_Date"]
    ]

    macro_mat, macro_names = _build_macro_matrix(macro)
    event_tensor, event_names = _build_event_tensor(
        series_meta, customer_mat, channel_mat, events, inv_cust, inv_chan
    )

    LOGGER.info(
        "Built DemandPanel: n_series=%d, months=%d, observed=%d",
        n_series,
        N_TOTAL_MONTHS,
        int(observed_mask.sum()),
    )
    return DemandPanel(
        series_meta=series_meta,
        month_list=ALL_MONTHS,
        demand_mat=demand_mat,
        observed_mask=observed_mask,
        active_mask=active_mask,
        customer_mat=customer_mat,
        channel_mat=channel_mat,
        price_mat=price_mat,
        pred_series_idx=pred_idx,
        macro_features=macro_mat,
        macro_feature_names=macro_names,
        event_features=event_tensor,
        event_feature_names=event_names,
        cat_encoders=cat_encoders,
        test_index_map=test_index_map,
    )


def _causal_lag(hist: np.ndarray, k: int) -> np.ndarray:
    """Return lag k from strictly causal history slice (:, :t_idx)."""
    if hist.shape[1] < k:
        return np.full(hist.shape[0], np.nan, dtype=np.float64)
    return hist[:, -k]


def _causal_nanmean(arr: np.ndarray) -> np.ndarray:
    """Fast row-wise nanmean returning NaN if row is all-NaN without RuntimeWarning."""
    valid = np.isfinite(arr)
    cnt = valid.sum(axis=1)
    s = np.where(valid, arr, 0.0).sum(axis=1)
    out = np.full(arr.shape[0], np.nan, dtype=np.float64)
    m = cnt > 0
    out[m] = s[m] / cnt[m]
    return out


def _causal_nanstd(arr: np.ndarray) -> np.ndarray:
    """Fast row-wise nanstd returning NaN if fewer than 2 valid entries."""
    valid = np.isfinite(arr)
    cnt = valid.sum(axis=1)
    mean = _causal_nanmean(arr)
    diff_sq = np.where(valid, (arr - np.where(np.isfinite(mean)[:, None], mean[:, None], 0.0)) ** 2, 0.0)
    out = np.full(arr.shape[0], np.nan, dtype=np.float64)
    m = cnt >= 2
    out[m] = np.sqrt(diff_sq[m].sum(axis=1) / cnt[m])
    return out


def _causal_nanmedian(arr: np.ndarray) -> np.ndarray:
    """Row-wise nanmedian suppressing empty-slice warnings."""
    if arr.shape[1] == 0:
        return np.full(arr.shape[0], np.nan, dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmedian(arr, axis=1)


def _compute_cycle_and_sba_stats(hist: np.ndarray) -> dict[str, np.ndarray]:
    """Compute strictly causal ordering-cycle, ADI, CV2, and SBA estimates from history <= t-1."""
    n, t_len = hist.shape
    if t_len == 0:
        zeros = np.zeros(n, dtype=np.float64)
        nans = np.full(n, np.nan, dtype=np.float64)
        return {
            "months_since_last_order": zeros,
            "last_nonzero_demand": nans,
            "nonzero_roll_mean_6": nans,
            "nonzero_roll_mean_12": nans,
            "est_order_interval": np.ones(n, dtype=np.float64),
            "cycle_phase_ratio": np.ones(n, dtype=np.float64),
            "cycle_due_flag": np.ones(n, dtype=np.float64),
            "adi_hist": np.ones(n, dtype=np.float64),
            "cv2_hist": zeros,
            "intermittency_code": zeros,
            "expected_sba_level": nans,
        }

    # Trailing window up to 36 months for cycle estimation (fully vectorized)
    w_hist = hist[:, max(0, t_len - 36) :]
    w_len = w_hist.shape[1]
    pos_mask = np.isfinite(w_hist) & (w_hist > 0)
    obs_mask = np.isfinite(w_hist)

    nz_cnt = pos_mask.sum(axis=1)
    obs_cnt = obs_mask.sum(axis=1)
    has_nz = nz_cnt > 0

    first_col = np.argmax(pos_mask, axis=1)
    last_col = (w_len - 1) - np.argmax(pos_mask[:, ::-1], axis=1)

    col_grid = np.arange(w_len)[None, :]
    after_last_zero = (col_grid > last_col[:, None]) & obs_mask & (w_hist == 0)
    months_since = np.where(has_nz, after_last_zero.sum(axis=1), obs_cnt).astype(np.float64)
    last_nz = np.where(has_nz, w_hist[np.arange(n), last_col], np.nan).astype(np.float64)

    est_interval = np.where(
        nz_cnt >= 2,
        (last_col - first_col) / np.maximum(nz_cnt - 1, 1),
        np.where(nz_cnt == 1, np.maximum(w_len - last_col, 1), np.maximum(obs_cnt, 1)),
    ).astype(np.float64)

    nz_vals = np.where(pos_mask, w_hist, np.nan)
    nz_mean_w = _causal_nanmean(nz_vals)
    nz_std_w = _causal_nanstd(nz_vals)
    cv2_arr = np.where(
        nz_cnt >= 2,
        (nz_std_w / np.maximum(nz_mean_w, 1e-9)) ** 2,
        0.0,
    ).astype(np.float64)

    alpha = 0.25
    z_hat = np.full(n, np.nan, dtype=np.float64)
    p_hat = np.ones(n, dtype=np.float64)
    since_prev = np.zeros(n, dtype=np.float64)
    started = np.zeros(n, dtype=bool)
    for c in range(w_len):
        obs_c = obs_mask[:, c]
        since_prev = np.where(started & obs_c, since_prev + 1.0, since_prev)
        hit = pos_mask[:, c]
        if hit.any():
            first_hit = hit & (~started)
            next_hit = hit & started
            if first_hit.any():
                z_hat[first_hit] = w_hist[first_hit, c]
                p_hat[first_hit] = 1.0
                since_prev[first_hit] = 0.0
                started[first_hit] = True
            if next_hit.any():
                z_hat[next_hit] = alpha * w_hist[next_hit, c] + (1.0 - alpha) * z_hat[next_hit]
                p_hat[next_hit] = (
                    alpha * np.maximum(since_prev[next_hit], 1.0) + (1.0 - alpha) * p_hat[next_hit]
                )
                since_prev[next_hit] = 0.0

    sba_arr = np.where(
        nz_cnt >= 2,
        (1.0 - alpha / 2.0) * (z_hat / np.maximum(p_hat, 1.0)),
        np.where(nz_cnt == 1, nz_mean_w / np.maximum(est_interval, 1.0), np.nan),
    ).astype(np.float64)

    # Non-zero rolling means over last 6 and 12 months
    w6 = hist[:, max(0, t_len - 6) :]
    w12 = hist[:, max(0, t_len - 12) :]
    nz_w6 = np.where(np.isfinite(w6) & (w6 > 0), w6, np.nan)
    nz_w12 = np.where(np.isfinite(w12) & (w12 > 0), w12, np.nan)
    nz_mean6 = _causal_nanmean(nz_w6)
    nz_mean12 = _causal_nanmean(nz_w12)

    cycle_ratio = (months_since + 1.0) / np.maximum(est_interval, 1.0)
    rounded_int = np.maximum(np.round(est_interval), 1.0)
    cycle_due = (
        (est_interval <= 1.35)
        | (np.abs((months_since + 1.0) - rounded_int) <= 0.5)
    ).astype(np.float64)

    # SBC class code: 0=Smooth, 1=Erratic, 2=Intermittent, 3=Lumpy
    sbc_code = np.zeros(n, dtype=np.float64)
    sbc_code[(est_interval < 1.32) & (cv2_arr >= 0.49)] = 1.0
    sbc_code[(est_interval >= 1.32) & (cv2_arr < 0.49)] = 2.0
    sbc_code[(est_interval >= 1.32) & (cv2_arr >= 0.49)] = 3.0

    return {
        "months_since_last_order": months_since,
        "last_nonzero_demand": last_nz,
        "nonzero_roll_mean_6": nz_mean6,
        "nonzero_roll_mean_12": nz_mean12,
        "est_order_interval": est_interval,
        "cycle_phase_ratio": cycle_ratio,
        "cycle_due_flag": cycle_due,
        "adi_hist": est_interval,
        "cv2_hist": cv2_arr,
        "intermittency_code": sbc_code,
        "expected_sba_level": sba_arr,
    }


def extract_step_features(
    panel: DemandPanel,
    work_demand_mat: np.ndarray,
    t_idx: int,
    series_indices: np.ndarray | None = None,
) -> pd.DataFrame:
    """Extract strictly leak-free features for month t_idx using only work_demand_mat[:, :t_idx]."""
    if series_indices is None:
        series_indices = np.arange(len(panel.series_meta), dtype=np.int32)

    s_idx = series_indices
    n = len(s_idx)
    meta = panel.series_meta.iloc[s_idx]
    hist_all = work_demand_mat[:, :t_idx]  # strictly < t_idx
    hist = hist_all[s_idx]

    dt_str = panel.month_list[t_idx]
    yr = int(dt_str[:4])
    mo = int(dt_str[5:7])
    qtr = (mo - 1) // 3 + 1

    # Calendar
    feats: dict[str, Any] = {
        "year": np.full(n, yr, dtype=np.float64),
        "month": np.full(n, mo, dtype=np.float64),
        "quarter": np.full(n, qtr, dtype=np.float64),
        "month_sin": np.full(n, np.sin(2.0 * np.pi * mo / 12.0), dtype=np.float64),
        "month_cos": np.full(n, np.cos(2.0 * np.pi * mo / 12.0), dtype=np.float64),
        "time_idx": np.full(n, float(t_idx), dtype=np.float64),
        "is_january": np.full(n, float(mo == 1), dtype=np.float64),
        "is_q4": np.full(n, float(qtr == 4), dtype=np.float64),
    }

    # Historical lags
    for k in (1, 2, 3, 4, 6, 12, 18, 24):
        feats[f"lag_{k}"] = _causal_lag(hist, k)

    # Rolling windows (3, 6, 12, 24)
    for w in (3, 6, 12, 24):
        sl = hist[:, max(0, hist.shape[1] - w) :]
        feats[f"roll_mean_{w}"] = _causal_nanmean(sl)
        if w in (3, 6, 12):
            feats[f"roll_std_{w}"] = _causal_nanstd(sl)
            feats[f"roll_median_{w}"] = _causal_nanmedian(sl)
        if w in (6, 12, 24):
            valid_w = np.isfinite(sl)
            cnt_w = np.maximum(valid_w.sum(axis=1), 1)
            feats[f"roll_zero_rate_{w}"] = (
                (valid_w & (sl == 0)).sum(axis=1) / cnt_w
            ).astype(np.float64)

    # EWM approximations (alpha=0.5 for span~3, alpha=0.28 for span~6) on last 12 months
    sl12 = hist[:, max(0, hist.shape[1] - 12) :]
    for span, alpha in ((3, 0.50), (6, 0.2857)):
        w_len = sl12.shape[1]
        if w_len == 0:
            feats[f"ewm_mean_{span}"] = np.full(n, np.nan, dtype=np.float64)
        else:
            wts = (1.0 - alpha) ** np.arange(w_len - 1, -1, -1, dtype=np.float64)
            valid = np.isfinite(sl12)
            num = np.where(valid, sl12 * wts[None, :], 0.0).sum(axis=1)
            den = np.where(valid, wts[None, :], 0.0).sum(axis=1)
            ewm = np.full(n, np.nan, dtype=np.float64)
            m_ok = den > 0
            ewm[m_ok] = num[m_ok] / den[m_ok]
            feats[f"ewm_mean_{span}"] = ewm

    # Same-calendar-month historical average (t-12, t-24, t-36, ...)
    same_cols = [c for c in range(t_idx - 12, -1, -12)]
    if same_cols:
        feats["seasonal_same_month_avg"] = _causal_nanmean(hist[:, same_cols])
    else:
        feats["seasonal_same_month_avg"] = np.full(n, np.nan, dtype=np.float64)

    # Trend & cycle shift ratios
    feats["recent_trend_3_vs_12"] = (feats["roll_mean_3"] + 1.0) / (feats["roll_mean_12"] + 1.0)
    lag13 = _causal_lag(hist, 13)
    feats["yoy_ratio_1_vs_13"] = (feats["lag_1"] + 1.0) / (lag13 + 1.0)
    feats["zero_rate_shift_6_vs_24"] = feats["roll_zero_rate_6"] - feats["roll_zero_rate_24"]

    # Ordering cycle, ADI, CV2, SBA
    cycle_stats = _compute_cycle_and_sba_stats(hist)
    feats.update(cycle_stats)

    # Business & Lifecycle features
    for c in (
        "SKU_ID_code",
        "Product_Family_code",
        "Business_Unit_code",
        "Region_code",
        "Size_Class_code",
        "Powertrain_Application_code",
        "Lifecycle_Status_code",
    ):
        feats[c] = meta[c].to_numpy(dtype=np.float64)

    feats["Customer_Name_code"] = panel.customer_mat[s_idx, t_idx].astype(np.float64)
    feats["Sales_Channel_code"] = panel.channel_mat[s_idx, t_idx].astype(np.float64)
    feats["sku_age_months"] = (t_idx - meta["launch_t_idx"].to_numpy(dtype=np.float64)).clip(min=0.0)
    eol_t = meta["eol_t_idx"].to_numpy(dtype=np.float64)
    feats["has_eol_planned"] = (eol_t < 900).astype(np.float64)
    feats["months_until_eol"] = np.where(eol_t < 900, eol_t - t_idx, 999.0)
    feats["is_eol_transition_window"] = np.where((eol_t < 900) & (eol_t - t_idx >= 0) & (eol_t - t_idx <= 3), 1.0, 0.0)

    # Customer switch recency flag (changed customer within past 6 months)
    if t_idx >= 1:
        prev_c = panel.customer_mat[s_idx, max(0, t_idx - 6) : t_idx]
        curr_c = panel.customer_mat[s_idx, t_idx][:, None]
        feats["customer_switched_6m"] = np.any(prev_c != curr_c, axis=1).astype(np.float64)
    else:
        feats["customer_switched_6m"] = np.zeros(n, dtype=np.float64)

    # Predecessor (Replaces_SKU) demand transfer features (strictly <= t_idx - 1)
    pred_idx = panel.pred_series_idx[s_idx]
    has_pred = pred_idx >= 0
    feats["has_replaces_sku"] = has_pred.astype(np.float64)
    pred_lag1 = np.full(n, np.nan, dtype=np.float64)
    pred_lag2 = np.full(n, np.nan, dtype=np.float64)
    pred_lag3 = np.full(n, np.nan, dtype=np.float64)
    pred_lag12 = np.full(n, np.nan, dtype=np.float64)
    pred_rm3 = np.full(n, np.nan, dtype=np.float64)
    pred_rm12 = np.full(n, np.nan, dtype=np.float64)

    if has_pred.any():
        p_ids = pred_idx[has_pred]
        p_hist = hist_all[p_ids]
        pred_lag1[has_pred] = _causal_lag(p_hist, 1)
        pred_lag2[has_pred] = _causal_lag(p_hist, 2)
        pred_lag3[has_pred] = _causal_lag(p_hist, 3)
        pred_lag12[has_pred] = _causal_lag(p_hist, 12)
        pred_rm3[has_pred] = _causal_nanmean(p_hist[:, max(0, p_hist.shape[1] - 3) :])
        pred_rm12[has_pred] = _causal_nanmean(p_hist[:, max(0, p_hist.shape[1] - 12) :])

    feats["pred_lag_1"] = pred_lag1
    feats["pred_lag_2"] = pred_lag2
    feats["pred_lag_3"] = pred_lag3
    feats["pred_lag_12"] = pred_lag12
    feats["pred_roll_mean_3"] = pred_rm3
    feats["pred_roll_mean_12"] = pred_rm12
    # Empirical transition ramp observed across historical Replaces_SKU launches
    age = feats["sku_age_months"]
    ramp_w = np.where(age <= 0, 0.25, np.where(age == 1, 0.55, np.where(age == 2, 0.80, 1.0)))
    feats["pred_expected_ramp"] = np.where(has_pred & np.isfinite(pred_rm3), pred_rm3 * ramp_w, np.nan)

    # Price features
    curr_p = panel.price_mat[s_idx, t_idx]
    prev_yr_p = panel.price_mat[s_idx, max(0, t_idx - 12)]
    feats["sku_ref_price"] = curr_p
    feats["price_yoy_pct"] = (curr_p - prev_yr_p) / np.maximum(prev_yr_p, 1.0)

    # Powertrain & EV Adoption interactions
    pt_vals = meta["Powertrain_Application"].to_numpy()
    is_ev = (pt_vals == "EV").astype(np.float64)
    is_ice = (pt_vals == "ICE").astype(np.float64)
    feats["is_ev_powertrain"] = is_ev
    feats["is_ice_powertrain"] = is_ice

    # Macro features
    m_vec = panel.macro_features[t_idx]
    for j, m_name in enumerate(panel.macro_feature_names):
        feats[m_name] = np.full(n, m_vec[j], dtype=np.float64)
        if m_name == "macro_EV_Adoption_Index_lag0":
            feats["ev_index_x_ev_sku"] = m_vec[j] * is_ev
            feats["ev_index_x_ice_sku"] = m_vec[j] * is_ice

    # Events features
    ev_mat = panel.event_features[s_idx, t_idx, :]
    for j, ev_name in enumerate(panel.event_feature_names):
        feats[ev_name] = ev_mat[:, j].astype(np.float64)

    return pd.DataFrame(feats)


def build_training_dataset(
    panel: DemandPanel,
    start_t: int = 12,
    end_t: int = HIST_END_IDX,
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Assemble strictly causal training DataFrame X, target y, and metadata across [start_t..end_t]."""
    x_chunks: list[pd.DataFrame] = []
    y_chunks: list[np.ndarray] = []
    m_chunks: list[pd.DataFrame] = []

    for t in range(start_t, end_t + 1):
        valid_mask = panel.active_mask[:, t] & panel.observed_mask[:, t]
        s_idx = np.where(valid_mask)[0]
        if len(s_idx) == 0:
            continue
        x_step = extract_step_features(panel, panel.demand_mat, t, series_indices=s_idx)
        y_step = panel.demand_mat[s_idx, t]
        meta_step = pd.DataFrame(
            {
                "series_idx": s_idx,
                "t_idx": np.full(len(s_idx), t, dtype=np.int32),
                "Date": panel.month_list[t],
                "SKU_ID": panel.series_meta["SKU_ID"].iloc[s_idx].to_numpy(),
                "Region": panel.series_meta["Region"].iloc[s_idx].to_numpy(),
                "Product_Family": panel.series_meta["Product_Family"].iloc[s_idx].to_numpy(),
            }
        )
        x_chunks.append(x_step)
        y_chunks.append(y_step)
        m_chunks.append(meta_step)

    X = pd.concat(x_chunks, ignore_index=True)
    y = np.concatenate(y_chunks)
    meta = pd.concat(m_chunks, ignore_index=True)
    return X, y, meta


def run_feature_engineering(
    processed_dir: Path | str | None = None,
    reports_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Execute feature engineering verification and export feature summary & sample."""
    proc = Path(processed_dir) if processed_dir else PROJECT_ROOT / "data" / "processed"
    rep = Path(reports_dir) if reports_dir else PROJECT_ROOT / "outputs" / "reports"
    rep.mkdir(parents=True, exist_ok=True)

    panel = build_demand_panel(proc)
    X, y, meta = build_training_dataset(panel, start_t=12, end_t=HIST_END_IDX)

    sample = pd.concat([meta.tail(1000).reset_index(drop=True), X.tail(1000).reset_index(drop=True)], axis=1)
    sample["target_unconstrained_demand"] = y[-1000:]
    sample.to_csv(proc / "engineered_features_sample.csv", index=False)

    summary = {
        "n_series": len(panel.series_meta),
        "n_months_total": len(panel.month_list),
        "training_rows": int(len(X)),
        "feature_count": int(X.shape[1]),
        "feature_names": list(X.columns),
        "target_mean": round(float(np.mean(y)), 3),
        "target_median": round(float(np.median(y)), 3),
        "target_zero_pct": round(float((y == 0).mean() * 100), 2),
        "test_rows_mapped": int(len(panel.test_index_map)),
    }
    (rep / "feature_engineering_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    LOGGER.info(
        "Feature engineering complete: rows=%d, features=%d",
        len(X),
        X.shape[1],
    )
    return {"panel": panel, "X": X, "y": y, "meta": meta, "summary": summary}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    run_feature_engineering()
