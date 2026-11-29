"""Anomaly detection and comprehensive anomaly register builder (Stage 2C)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data_loader import PROJECT_ROOT

LOGGER = logging.getLogger(__name__)


def _match_events_to_panel(
    panel: pd.DataFrame,
    events_clean: pd.DataFrame,
) -> pd.DataFrame:
    """Annotate panel rows with matching business events from events_calendar."""
    out = panel[["Date", "SKU_ID", "Region", "Product_Family", "Sales_Channel", "Customer_Name"]].copy()
    matched_ids = pd.Series("", index=out.index, dtype="object")
    matched_types = pd.Series("", index=out.index, dtype="object")

    for _, ev in events_clean.iterrows():
        s_m = str(ev["Start_Month"])
        e_m = str(ev["End_Month"]) if pd.notna(ev["End_Month"]) else "2099-12"
        in_win = (out["Date"] >= s_m) & (out["Date"] <= e_m)
        if not in_win.any():
            continue

        sc_type = str(ev["Scope_Type"])
        sc_val = str(ev["Scope_Value"])
        if sc_type == "Global":
            mask = in_win
        elif sc_type == "Region":
            mask = in_win & (out["Region"] == sc_val)
        elif sc_type == "Product_Family":
            mask = in_win & (out["Product_Family"] == sc_val)
        elif sc_type == "Channel":
            mask = in_win & (out["Sales_Channel"] == sc_val)
        elif sc_type == "Customer":
            parts = [p.strip() for p in sc_val.split("|")]
            if len(parts) == 2:
                mask = in_win & (out["Customer_Name"] == parts[0]) & (out["Region"] == parts[1])
            else:
                mask = in_win & (out["Customer_Name"] == parts[0])
        else:
            continue

        if mask.any():
            eid = str(ev["Event_ID"])
            etype = str(ev["Event_Type"])
            matched_ids.loc[mask] = np.where(
                matched_ids.loc[mask] == "", eid, matched_ids.loc[mask] + ";" + eid
            )
            matched_types.loc[mask] = np.where(
                matched_types.loc[mask] == "", etype, matched_types.loc[mask] + ";" + etype
            )

    out["Matched_Event_IDs"] = matched_ids
    out["Matched_Event_Types"] = matched_types
    return out


def detect_anomalies(
    unconstrained_df: pd.DataFrame,
    events_clean: pd.DataFrame,
    cleaning_logs: pd.DataFrame | list[dict[str, Any]],
    stockout_logs: list[dict[str, Any]],
    processed_dir: Path | str | None = None,
    reports_dir: Path | str | None = None,
) -> pd.DataFrame:
    """Build full anomaly register combining data errors, statistical outliers, structural breaks, and cycle shifts."""
    out_path = Path(processed_dir) if processed_dir else PROJECT_ROOT / "data" / "processed"
    out_path.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []

    # 1) Add cleaning & stockout batch/row audit records
    if isinstance(cleaning_logs, pd.DataFrame):
        records.extend(cleaning_logs.to_dict(orient="records"))
    else:
        records.extend(cleaning_logs)
    records.extend(stockout_logs)

    # 2) Statistical outlier & real-event classification on Unconstrained_Demand
    df = unconstrained_df.copy()
    ev_matches = _match_events_to_panel(df, events_clean)
    df["Matched_Event_IDs"] = ev_matches["Matched_Event_IDs"]
    df["Matched_Event_Types"] = ev_matches["Matched_Event_Types"]

    pos = df[df["Unconstrained_Demand"].notna() & (df["Unconstrained_Demand"] > 0)].copy()
    grp_stats = pos.groupby(["SKU_ID", "Region"])["Unconstrained_Demand"].agg(
        med="median",
        mad=lambda x: float(np.median(np.abs(x - np.median(x)))) if len(x) > 0 else 0.0,
        n="count",
    )
    pos = pos.merge(grp_stats, on=["SKU_ID", "Region"], how="left")
    scale = (1.4826 * pos["mad"]).clip(lower=1.0)
    pos["robust_z"] = (pos["Unconstrained_Demand"] - pos["med"]) / scale

    # Early buying before 2023 9% price hike (EV-030: 2022-11 & 2022-12) or major spike
    spike_mask = (pos["n"] >= 12) & (pos["robust_z"] >= 4.0) & (pos["Unconstrained_Demand"] >= pos["med"] * 2.0)
    for _, row in pos.loc[spike_mask].head(500).iterrows():
        dt = str(row["Date"])
        ev_ids = str(row["Matched_Event_IDs"])
        if dt in ("2022-11", "2022-12"):
            cat = "Real Event: Early Buying Before Price Rise"
            reason = "Demand pull-forward ahead of 2023 ~9% price increase (EV-030)."
            action = "Preserved real demand spike and modeled price-announcement forward-buy feature"
        elif ev_ids:
            cat = f"Real Event Spike ({row['Matched_Event_Types']})"
            reason = f"High-volume spike coincident with calendar event(s): {ev_ids}."
            action = "Preserved real event spike and encoded event indicator"
        else:
            cat = "Genuine Demand Spike (Reconciled)"
            reason = (
                f"Demand {row['Unconstrained_Demand']:.0f} vs series median {row['med']:.0f} "
                f"(robust z={row['robust_z']:.1f}); price & revenue reconciled."
            )
            action = "Preserved legitimate bulk/project order (not deleted)"

        records.append(
            {
                "dataset": "unconstrained_demand",
                "issue_category": cat,
                "record_id": str(row["Record_ID"]),
                "date": dt,
                "sku_id": str(row["SKU_ID"]),
                "region": str(row["Region"]),
                "original_value": f"{row['Units_Sold']:.0f}",
                "corrected_value": f"{row['Unconstrained_Demand']:.0f}",
                "reason": reason,
                "action": action,
            }
        )

    # 3) Detect customer switches per (SKU_ID, Region)
    cust_changes = (
        df.dropna(subset=["Customer_Name"])
        .sort_values("Date")
        .groupby(["SKU_ID", "Region"], as_index=False)
        .agg(
            n_cust=("Customer_Name", "nunique"),
            first_cust=("Customer_Name", "first"),
            last_cust=("Customer_Name", "last"),
            first_date=("Date", "first"),
            last_date=("Date", "last"),
        )
    )
    switched = cust_changes[cust_changes["n_cust"] > 1]
    for _, row in switched.iterrows():
        sub = df[(df["SKU_ID"] == row["SKU_ID"]) & (df["Region"] == row["Region"])].sort_values("Date")
        switch_rows = sub[sub["Customer_Name"] != sub["Customer_Name"].shift(1)].iloc[1:]
        switch_dt = str(switch_rows.iloc[0]["Date"]) if not switch_rows.empty else str(row["last_date"])
        pre_mean = sub[sub["Date"] < switch_dt]["Unconstrained_Demand"].mean()
        post_mean = sub[sub["Date"] >= switch_dt]["Unconstrained_Demand"].mean()
        records.append(
            {
                "dataset": "unconstrained_demand",
                "issue_category": "Account Change: Customer Switch",
                "record_id": f"CUST-SW-{row['SKU_ID']}-{row['Region']}",
                "date": switch_dt,
                "sku_id": str(row["SKU_ID"]),
                "region": str(row["Region"]),
                "original_value": f"{row['first_cust']} (mean={pre_mean:.1f})",
                "corrected_value": f"{row['last_cust']} (mean={post_mean:.1f})",
                "reason": f"Regional customer account transitioned from {row['first_cust']} to {row['last_cust']}.",
                "action": "Retained series continuity and added customer-level & switch-recency features",
            }
        )

    # 4) Detect ordering-cycle changes & structural breaks (early vs late zero-rate or level shift)
    valid_df = df[df["Unconstrained_Demand"].notna()].sort_values("Date")
    for (sku, reg), grp in valid_df.groupby(["SKU_ID", "Region"]):
        if len(grp) < 24:
            continue
        mid = len(grp) // 2
        early = grp.iloc[:mid]["Unconstrained_Demand"]
        late = grp.iloc[mid:]["Unconstrained_Demand"]
        z_early = float((early == 0).mean())
        z_late = float((late == 0).mean())
        if abs(z_late - z_early) >= 0.30:
            records.append(
                {
                    "dataset": "unconstrained_demand",
                    "issue_category": "Ordering-Cycle Change",
                    "record_id": f"CYCLE-{sku}-{reg}",
                    "date": str(grp.iloc[mid]["Date"]),
                    "sku_id": str(sku),
                    "region": str(reg),
                    "original_value": f"Early zero-rate={z_early:.0%}",
                    "corrected_value": f"Late zero-rate={z_late:.0%}",
                    "reason": "Significant shift in customer ordering cadence (monthly vs periodic/intermittent).",
                    "action": "Captured via rolling zero-rate and order-interval features",
                }
            )
        m_early = float(early.mean())
        m_late = float(late.mean())
        if m_early > 5.0 and (m_late / m_early >= 2.2 or m_late / m_early <= 0.4):
            records.append(
                {
                    "dataset": "unconstrained_demand",
                    "issue_category": "Structural Demand Break",
                    "record_id": f"BREAK-{sku}-{reg}",
                    "date": str(grp.iloc[mid]["Date"]),
                    "sku_id": str(sku),
                    "region": str(reg),
                    "original_value": f"Early mean={m_early:.1f}",
                    "corrected_value": f"Late mean={m_late:.1f}",
                    "reason": "Sustained structural shift (>2.2x expansion or >60% contraction) across half-series.",
                    "action": "Modeled with recent rolling windows, trend slope, and customer/event features",
                }
            )

    # 5) Document major macro/calendar disruptions at summary level
    for _, ev in events_clean[
        events_clean["Event_Type"].isin(["Disruption", "Supply Constraint", "System", "Market Entry", "Customer Event"])
    ].iterrows():
        records.append(
            {
                "dataset": "events_calendar",
                "issue_category": f"Calendar Event ({ev['Event_Type']})",
                "record_id": str(ev["Event_ID"]),
                "date": f"{ev['Start_Month']}..{ev['End_Month'] if pd.notna(ev['End_Month']) else 'Ongoing'}",
                "sku_id": str(ev["Scope_Value"]) if ev["Scope_Type"] == "Product_Family" else "ALL",
                "region": str(ev["Scope_Value"]) if ev["Scope_Type"] == "Region" else "Global/Scoped",
                "original_value": str(ev["Scope_Type"]),
                "corrected_value": str(ev["Scope_Value"]),
                "reason": str(ev["Description"]),
                "action": "Encoded as exogenous event feature in forecasting model",
            }
        )

    reg_df = pd.DataFrame(records)
    reg_df.to_csv(out_path / "anomaly_register.csv", index=False)

    summary_df = (
        reg_df.groupby("issue_category", as_index=False)
        .agg(occurrences=("record_id", "count"), datasets=("dataset", lambda s: ", ".join(sorted(set(s)))))
        .sort_values("occurrences", ascending=False)
    )
    rep_dir = Path(reports_dir) if reports_dir else PROJECT_ROOT / "outputs" / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(rep_dir / "anomaly_summary.csv", index=False)

    LOGGER.info(
        "Anomaly register built: %d records across %d categories",
        len(reg_df),
        len(summary_df),
    )
    return reg_df
