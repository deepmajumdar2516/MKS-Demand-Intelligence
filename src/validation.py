"""Programmatic validation helpers for cleaned data and final hackathon submissions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SUBMISSION_COLUMNS = ["Date", "SKU_ID", "Region", "Units_Sold_Forecast"]


def validate_cleaned_datasets(
    cleaned_train: pd.DataFrame,
    cleaned_test: pd.DataFrame,
    cleaned_macro: pd.DataFrame,
    unconstrained: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Validate structural invariants of processed datasets."""
    checks: dict[str, Any] = {}

    # Key uniqueness in cleaned_train where Region is resolved
    resolved_train = cleaned_train[cleaned_train["Region"].notna()]
    dup_resolved = int(resolved_train.duplicated(subset=["Date", "SKU_ID", "Region"]).sum())
    checks["train_rows"] = int(len(cleaned_train))
    checks["train_unique_record_id"] = int(cleaned_train["Record_ID"].nunique())
    checks["train_duplicate_record_id"] = int(cleaned_train["Record_ID"].duplicated().sum())
    checks["train_duplicate_resolved_grain"] = dup_resolved
    checks["train_missing_region"] = int(cleaned_train["Region"].isna().sum())
    checks["train_negative_units"] = int((cleaned_train["Units_Sold"] < 0).sum())

    checks["test_rows"] = int(len(cleaned_test))
    checks["test_duplicate_grain"] = int(
        cleaned_test.duplicated(subset=["Date", "SKU_ID", "Region"]).sum()
    )

    checks["macro_rows"] = int(len(cleaned_macro))
    checks["macro_duplicate_dates"] = int(cleaned_macro["Date"].duplicated().sum())
    checks["macro_missing_cells"] = int(cleaned_macro.isna().sum().sum())

    if unconstrained is not None:
        checks["unconstrained_rows"] = int(len(unconstrained))
        checks["unconstrained_duplicate_grain"] = int(
            unconstrained.duplicated(subset=["Date", "SKU_ID", "Region"]).sum()
        )
        checks["unconstrained_negative_demand"] = int(
            (unconstrained["Unconstrained_Demand"] < 0).sum()
        )

    return checks


def validate_submission(
    submission_df: pd.DataFrame,
    test_df: pd.DataFrame,
    sku_master_df: pd.DataFrame,
    report_path: Path | str | None = None,
) -> dict[str, Any]:
    """Strictly validate final_submission.csv against all hackathon rules."""
    errors: list[str] = []

    cols_exact = list(submission_df.columns) == SUBMISSION_COLUMNS
    if not cols_exact:
        errors.append(
            f"Columns mismatch: got {list(submission_df.columns)}, expected {SUBMISSION_COLUMNS}"
        )

    row_count_match = len(submission_df) == len(test_df)
    if not row_count_match:
        errors.append(f"Row count mismatch: got {len(submission_df)}, expected {len(test_df)}")

    null_count = int(submission_df.isna().sum().sum())
    if null_count > 0:
        errors.append(f"Found {null_count} null values in submission")

    # Alignment check (Date, SKU_ID, Region exact order)
    order_match = False
    if row_count_match and all(c in submission_df.columns for c in ["Date", "SKU_ID", "Region"]):
        key_cols = ["Date", "SKU_ID", "Region"]
        sub_keys = submission_df[key_cols].reset_index(drop=True).astype(str)
        tst_keys = test_df[key_cols].reset_index(drop=True).astype(str)
        order_match = bool(sub_keys.equals(tst_keys))
        if not order_match:
            errors.append("Submission row ordering or key values do not match test.csv")

    dup_keys = 0
    if all(c in submission_df.columns for c in ["Date", "SKU_ID", "Region"]):
        dup_keys = int(submission_df.duplicated(subset=["Date", "SKU_ID", "Region"]).sum())
        if dup_keys > 0:
            errors.append(f"Found {dup_keys} duplicate (Date, SKU_ID, Region) keys")

    # Numeric, non-negative, integer validation
    non_negative = False
    all_integers = False
    forecast_min = None
    forecast_max = None
    forecast_sum = None
    if "Units_Sold_Forecast" in submission_df.columns:
        vals = pd.to_numeric(submission_df["Units_Sold_Forecast"], errors="coerce")
        if vals.isna().any():
            errors.append("Non-numeric values found in Units_Sold_Forecast")
        else:
            non_negative = bool((vals >= 0).all())
            all_integers = bool(np.all(np.isfinite(vals)) and np.all(vals == np.floor(vals)))
            if not non_negative:
                errors.append("Negative forecasts found in Units_Sold_Forecast")
            if not all_integers:
                errors.append("Non-integer forecasts found in Units_Sold_Forecast")
            forecast_min = int(vals.min())
            forecast_max = int(vals.max())
            forecast_sum = int(vals.sum())

    # Horizon check
    months = sorted(submission_df["Date"].astype(str).unique().tolist()) if "Date" in submission_df.columns else []
    horizon_valid = (
        len(months) == 19
        and (months[0] == "2026-11" if months else False)
        and (months[-1] == "2028-05" if months else False)
    )
    if not horizon_valid:
        errors.append(f"Horizon invalid: {len(months)} months ({months[:2]} .. {months[-2:]})")

    # Lifecycle rule checks (no positive forecast before launch or after EOL)
    pre_launch_violations = 0
    post_eol_violations = 0
    if cols_exact and order_match:
        sm = sku_master_df[["SKU_ID", "Launch_Date", "EOL_Date"]].drop_duplicates("SKU_ID")
        merged = submission_df.merge(sm, on="SKU_ID", how="left")
        f_vals = pd.to_numeric(merged["Units_Sold_Forecast"], errors="coerce").fillna(0)
        d_str = merged["Date"].astype(str)
        pre_mask = merged["Launch_Date"].notna() & (d_str < merged["Launch_Date"].astype(str)) & (f_vals > 0)
        eol_mask = merged["EOL_Date"].notna() & (d_str > merged["EOL_Date"].astype(str)) & (f_vals > 0)
        pre_launch_violations = int(pre_mask.sum())
        post_eol_violations = int(eol_mask.sum())
        if pre_launch_violations > 0:
            errors.append(f"Found {pre_launch_violations} pre-launch positive forecast rows")
        if post_eol_violations > 0:
            errors.append(f"Found {post_eol_violations} post-EOL positive forecast rows")

    summary = {
        "valid": len(errors) == 0,
        "errors": errors,
        "columns_exact": cols_exact,
        "row_count": int(len(submission_df)),
        "expected_row_count": int(len(test_df)),
        "row_count_match": row_count_match,
        "order_match": order_match,
        "null_count": null_count,
        "duplicate_keys": dup_keys,
        "non_negative": non_negative,
        "all_integers": all_integers,
        "horizon_months": len(months),
        "horizon_valid": horizon_valid,
        "pre_launch_violations": pre_launch_violations,
        "post_eol_violations": post_eol_violations,
        "forecast_min": forecast_min,
        "forecast_max": forecast_max,
        "forecast_sum": forecast_sum,
    }

    if report_path is not None:
        out = Path(report_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary
