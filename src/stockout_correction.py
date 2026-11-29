"""Stockout validation and unconstrained demand estimation (Stage 2B)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data_cleaning import normalize_region, normalize_sku_id, parse_flexible_month
from src.data_loader import PROJECT_ROOT

LOGGER = logging.getLogger(__name__)


def validate_stockout_records(stockouts_raw: pd.DataFrame) -> pd.DataFrame:
    """Standardize and audit accounting consistency of inventory_stockouts.csv."""
    so = stockouts_raw.copy()
    so["Date"] = parse_flexible_month(so["Date"]).astype(str)
    so["SKU_ID"] = so["SKU_ID"].map(normalize_sku_id)
    so["Region"] = so["Region"].map(normalize_region)

    num_cols = [
        "Requested_Units",
        "Carried_In_Units",
        "Shipped_Units",
        "Backordered_Units",
        "Lost_Units",
        "Fill_Rate_Pct",
        "Stockout_Days",
    ]
    for col in num_cols:
        so[col] = pd.to_numeric(so[col], errors="coerce")

    so["Total_Due_Units"] = so["Requested_Units"] + so["Carried_In_Units"]
    so["Total_Accounted_Units"] = (
        so["Shipped_Units"] + so["Backordered_Units"] + so["Lost_Units"]
    )
    so["Balance_Diff"] = so["Total_Due_Units"] - so["Total_Accounted_Units"]
    so["Is_Balance_Valid"] = (
        (so["Balance_Diff"].abs() <= 1e-6)
        & (so["Requested_Units"] >= 0)
        & (so["Shipped_Units"] >= 0)
        & (so["Lost_Units"] >= 0)
    )

    denom = so["Total_Due_Units"].replace(0, np.nan)
    so["Expected_Fill_Rate_Pct"] = (so["Shipped_Units"] / denom) * 100.0
    so["Fill_Rate_Diff_Pct"] = (
        so["Fill_Rate_Pct"] - so["Expected_Fill_Rate_Pct"]
    ).abs()
    return so


def estimate_unconstrained_demand(
    cleaned_train: pd.DataFrame,
    stockouts_raw: pd.DataFrame,
    sku_master_clean: pd.DataFrame,
    processed_dir: Path | str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    """Reconcile shipped sales with stockout records and incomplete chip-shortage coverage."""
    out_path = Path(processed_dir) if processed_dir else PROJECT_ROOT / "data" / "processed"
    out_path.mkdir(parents=True, exist_ok=True)

    so = validate_stockout_records(stockouts_raw)
    logs: list[dict[str, Any]] = []

    # Exclude unresolved missing-Region records from the clean SKU-Region monthly panel
    base = cleaned_train[cleaned_train["Region"].notna()].copy()
    base = base.sort_values(["Date", "SKU_ID", "Region"]).reset_index(drop=True)

    # Identify stockout keys missing from resolved cleaned_train
    train_keys = set(zip(base["Date"], base["SKU_ID"], base["Region"]))
    so_missing_mask = [
        (d, s, r) not in train_keys
        for d, s, r in zip(so["Date"], so["SKU_ID"], so["Region"])
    ]
    so_missing = so.loc[so_missing_mask].copy()

    if not so_missing.empty:
        # Enrich missing rows from sku_master and sibling SKU-Region metadata (never fabricating if absent)
        sm_lu = sku_master_clean.drop_duplicates("SKU_ID").set_index("SKU_ID")
        pair_meta = (
            base.sort_values("Date")
            .groupby(["SKU_ID", "Region"], as_index=False)
            .agg(
                Customer_Name=("Customer_Name", "last"),
                Sales_Channel=("Sales_Channel", "last"),
                Unit_Price_USD=("Unit_Price_USD", lambda x: x[x > 0].median() if (x > 0).any() else 0.0),
            )
        )
        add_rows = so_missing[["Date", "SKU_ID", "Region", "Shipped_Units"]].copy()
        add_rows = add_rows.rename(columns={"Shipped_Units": "Units_Sold"})
        add_rows["Record_ID"] = [f"SO-REC-{i:04d}" for i in range(len(add_rows))]
        add_rows["Year"] = add_rows["Date"].str[:4].astype(int)
        add_rows["Month"] = add_rows["Date"].str[5:7].astype(int)
        add_rows = add_rows.merge(pair_meta, on=["SKU_ID", "Region"], how="left")
        for col in [
            "Product_Family",
            "Business_Unit",
            "SKU_Description",
            "Size_Class",
            "Powertrain_Application",
            "Launch_Date",
            "EOL_Date",
            "Replaces_SKU",
            "Lifecycle_Status",
        ]:
            add_rows[col] = add_rows["SKU_ID"].map(sm_lu[col])
        add_rows["Revenue_USD"] = (
            add_rows["Units_Sold"] * add_rows["Unit_Price_USD"].fillna(0.0)
        ).round(2)
        add_rows["Data_Correction_Flag"] = "Recovered_From_Stockouts"
        add_rows["Load_Timestamp"] = pd.NA
        add_rows["Units_Sold_Raw"] = add_rows["Units_Sold"]
        add_rows["Unit_Price_Raw"] = add_rows["Unit_Price_USD"]
        add_rows["Revenue_Raw"] = add_rows["Revenue_USD"]
        base = pd.concat([base, add_rows[base.columns]], ignore_index=True)
        logs.append(
            {
                "dataset": "inventory_stockouts",
                "issue_category": "Missing Train Row Recovered via Stockouts",
                "record_id": f"BATCH-SO-REC-{len(so_missing)}",
                "date": f"{so_missing['Date'].min()}..{so_missing['Date'].max()}",
                "sku_id": "MULTIPLE",
                "region": "MULTIPLE",
                "original_value": "Missing from train.csv",
                "corrected_value": f"Added {len(so_missing)} stockout-evidenced rows",
                "reason": "Rule 4: Missing train rows are not zero; stockout log proves customer requests.",
                "action": "Inserted stockout-evidenced rows into unconstrained demand panel",
            }
        )

    # Merge validated stockouts onto panel
    so_cols = [
        "Date",
        "SKU_ID",
        "Region",
        "Requested_Units",
        "Carried_In_Units",
        "Shipped_Units",
        "Backordered_Units",
        "Lost_Units",
        "Fill_Rate_Pct",
        "Stockout_Days",
        "Reason",
        "Is_Balance_Valid",
        "Expected_Fill_Rate_Pct",
    ]
    merged = base.merge(
        so[so_cols].drop_duplicates(subset=["Date", "SKU_ID", "Region"]),
        on=["Date", "SKU_ID", "Region"],
        how="left",
    )

    merged["Stockout_Present"] = merged["Requested_Units"].notna()
    merged["Unconstrained_Demand"] = merged["Units_Sold"].astype("float64")
    merged["Correction_Source"] = np.where(
        merged["Units_Sold"].isna(), "unresolved_missing", "observed_unconstrained"
    )

    # Direct verified stockout replacement using Requested_Units
    valid_so = merged["Stockout_Present"] & merged["Is_Balance_Valid"].fillna(False)
    zero_req_no_carry = valid_so & (merged["Requested_Units"] == 0) & (merged["Carried_In_Units"] == 0)
    zero_req_carry = valid_so & (merged["Requested_Units"] == 0) & (merged["Carried_In_Units"] > 0)
    pos_req = valid_so & (merged["Requested_Units"] > 0)

    merged.loc[zero_req_no_carry, "Unconstrained_Demand"] = 0.0
    merged.loc[zero_req_no_carry, "Correction_Source"] = "stockout_zero_requested"

    merged.loc[zero_req_carry, "Unconstrained_Demand"] = 0.0
    merged.loc[zero_req_carry, "Correction_Source"] = "stockout_carried_in_only"

    merged.loc[pos_req, "Unconstrained_Demand"] = merged.loc[pos_req, "Requested_Units"]
    merged.loc[pos_req, "Correction_Source"] = "stockout_requested"

    logs.append(
        {
            "dataset": "inventory_stockouts",
            "issue_category": "Stockout Unconstrained Demand Correction",
            "record_id": f"BATCH-SO-DIRECT-{int(valid_so.sum())}",
            "date": "2019-01..2026-10",
            "sku_id": "MULTIPLE",
            "region": "Global",
            "original_value": f"Sum(Units_Sold)={merged.loc[valid_so, 'Units_Sold'].sum():.0f}",
            "corrected_value": f"Sum(Requested)={merged.loc[valid_so, 'Unconstrained_Demand'].sum():.0f}",
            "reason": (
                f"{int(pos_req.sum())} positive-demand stockouts replaced with Requested_Units; "
                f"{int(zero_req_carry.sum())} backorder-only shipment months set to 0 current demand."
            ),
            "action": "Set Unconstrained_Demand = Requested_Units for verified stockout records",
        }
    )

    # Account for incomplete stockout coverage during EV-019 Semiconductor Shortage (2021-03..2022-09)
    ela_mask = merged["Product_Family"] == "Electrical Assemblies"
    shortage_win = merged["Date"].between("2021-03", "2022-09")
    non_shortage_med = (
        merged[ela_mask & (~shortage_win) & merged["Units_Sold"].notna()]
        .groupby(["SKU_ID", "Region"])["Unconstrained_Demand"]
        .median()
        .to_dict()
    )

    # Monthly ELA allocation fill factor from observed stockout rows
    ela_so = merged[ela_mask & shortage_win & pos_req]
    monthly_fill = (
        ela_so.groupby("Date")
        .agg(req=("Requested_Units", "sum"), shp=("Shipped_Units", "sum"))
        .assign(fill=lambda d: (d["shp"] / d["req"].replace(0, np.nan)).clip(0.50, 1.0))
        ["fill"]
        .to_dict()
    )

    inferred_mask = (
        ela_mask
        & shortage_win
        & (~merged["Stockout_Present"])
        & (merged["Units_Sold"] > 0)
    )
    inferred_count = 0
    inferred_uplift_sum = 0.0
    for idx in merged.index[inferred_mask]:
        dt = merged.at[idx, "Date"]
        sku = merged.at[idx, "SKU_ID"]
        reg = merged.at[idx, "Region"]
        obs_u = float(merged.at[idx, "Units_Sold"])
        base_med = non_shortage_med.get((sku, reg))
        fill_f = monthly_fill.get(dt, 1.0)
        if base_med and base_med > 0 and fill_f < 0.90 and obs_u < 0.85 * base_med:
            est_u = min(round(obs_u / fill_f), round(base_med * 1.10))
            if est_u > obs_u:
                merged.at[idx, "Unconstrained_Demand"] = float(est_u)
                merged.at[idx, "Correction_Source"] = "inferred_semiconductor_allocation"
                inferred_count += 1
                inferred_uplift_sum += est_u - obs_u

    if inferred_count > 0:
        logs.append(
            {
                "dataset": "inventory_stockouts",
                "issue_category": "Incomplete Stockout Coverage (EV-019 Semiconductor Shortage)",
                "record_id": f"BATCH-SO-ELA-INF-{inferred_count}",
                "date": "2021-03..2022-09",
                "sku_id": "ELA-*",
                "region": "Global",
                "original_value": f"{inferred_count} unrecorded depressed ELA observations",
                "corrected_value": f"+{inferred_uplift_sum:.0f} estimated unconstrained units",
                "reason": (
                    "inventory_stockouts.csv omits ~30% of Electrical Assemblies rows during EV-019; "
                    "unrecorded rows exhibited identical ~28-30% drop vs non-shortage baseline."
                ),
                "action": "Applied capped monthly ELA fill-rate uplift when below 85% of SKU-Region baseline",
            }
        )

    merged["Stockout_Uplift_Units"] = (
        merged["Unconstrained_Demand"] - merged["Units_Sold"]
    )
    merged["Unconstrained_Revenue_USD"] = (
        merged["Unconstrained_Demand"] * merged["Unit_Price_USD"].fillna(0.0)
    ).round(2)

    merged = merged.sort_values(["Date", "SKU_ID", "Region"]).reset_index(drop=True)
    merged.to_csv(out_path / "unconstrained_demand.csv", index=False)

    # Stockout analysis report (row-level validated + enriched with train & family info)
    stockout_analysis = so.merge(
        merged[
            [
                "Date",
                "SKU_ID",
                "Region",
                "Product_Family",
                "Units_Sold",
                "Unconstrained_Demand",
                "Stockout_Uplift_Units",
                "Unit_Price_USD",
            ]
        ],
        on=["Date", "SKU_ID", "Region"],
        how="left",
    )
    stockout_analysis["Estimated_Lost_Revenue_USD"] = (
        stockout_analysis["Lost_Units"] * stockout_analysis["Unit_Price_USD"].fillna(0.0)
    ).round(2)
    stockout_analysis.to_csv(out_path / "stockout_analysis.csv", index=False)

    LOGGER.info(
        "Stockout correction complete: panel=%d rows, direct_stockouts=%d, inferred_ela=%d, total_uplift=%.0f",
        len(merged),
        int(valid_so.sum()),
        inferred_count,
        float(merged["Stockout_Uplift_Units"].fillna(0).sum()),
    )
    return merged, stockout_analysis, logs
