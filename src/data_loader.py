"""Data ingestion and initial raw dataset profiling for MKS Demand Intelligence."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"

RAW_FILES: dict[str, str] = {
    "train": "train.csv",
    "test": "test.csv",
    "sku_master": "sku_master.csv",
    "macro_indicators": "macro_indicators.csv",
    "events_calendar": "events_calendar.csv",
    "inventory_stockouts": "inventory_stockouts.csv",
    "sample_submission": "sample_submission.csv",
}

EXPECTED_COLUMNS: dict[str, list[str]] = {
    "train": [
        "Record_ID",
        "Date",
        "Year",
        "Month",
        "Product_Family",
        "Business_Unit",
        "SKU_ID",
        "SKU_Description",
        "Customer_Name",
        "Sales_Channel",
        "Region",
        "Units_Sold",
        "Unit_Price_USD",
        "Revenue_USD",
        "Load_Timestamp",
    ],
    "test": [
        "Date",
        "Year",
        "Month",
        "Product_Family",
        "Business_Unit",
        "SKU_ID",
        "SKU_Description",
        "Customer_Name",
        "Sales_Channel",
        "Region",
    ],
    "sku_master": [
        "SKU_ID",
        "Product_Family",
        "Business_Unit",
        "SKU_Description",
        "Size_Class",
        "Powertrain_Application",
        "Launch_Date",
        "EOL_Date",
        "Replaces_SKU",
        "Lifecycle_Status",
    ],
    "macro_indicators": [
        "Date",
        "Year",
        "Month",
        "ISM_Manufacturing_PMI",
        "Auto_Production_YoY_Pct",
        "Vehicle_Inventory_Days",
        "Raw_Material_Cost_Index",
        "New_Vehicle_Orders_Index",
        "Industrial_Util_Rate_Pct",
        "Fuel_Price_Index",
        "EV_Adoption_Index",
    ],
    "events_calendar": [
        "Event_ID",
        "Start_Date",
        "End_Date",
        "Scope_Type",
        "Scope_Value",
        "Event_Type",
        "Description",
    ],
    "inventory_stockouts": [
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
    ],
    "sample_submission": [
        "Date",
        "SKU_ID",
        "Region",
        "Units_Sold_Forecast",
    ],
}


def verify_raw_files(raw_dir: Path | str = DEFAULT_RAW_DIR) -> dict[str, Path]:
    """Verify all seven required raw CSV files exist and return their resolved paths."""
    base = Path(raw_dir)
    if not base.exists():
        raise FileNotFoundError(f"Raw data directory does not exist: {base}")

    resolved: dict[str, Path] = {}
    missing: list[str] = []
    for key, filename in RAW_FILES.items():
        path = base / filename
        if not path.is_file():
            missing.append(str(path))
        else:
            resolved[key] = path

    if missing:
        raise FileNotFoundError(
            "Missing required raw data file(s):\n" + "\n".join(f" - {m}" for m in missing)
        )
    return resolved


def load_raw_datasets(
    raw_dir: Path | str = DEFAULT_RAW_DIR,
    validate_columns: bool = True,
) -> dict[str, pd.DataFrame]:
    """Load all seven raw CSV files without modifying the source files."""
    paths = verify_raw_files(raw_dir)
    datasets: dict[str, pd.DataFrame] = {}

    for name, path in paths.items():
        df = pd.read_csv(path, low_memory=False)
        if validate_columns and name in EXPECTED_COLUMNS:
            missing_cols = [c for c in EXPECTED_COLUMNS[name] if c not in df.columns]
            if missing_cols:
                raise ValueError(
                    f"Dataset '{name}' ({path.name}) is missing expected columns: {missing_cols}"
                )
        datasets[name] = df
        LOGGER.info("Loaded %-20s rows=%d cols=%d", name, len(df), df.shape[1])

    return datasets


def _classify_date_pattern(val: Any) -> str:
    """Classify raw date string format for anomaly reporting."""
    if pd.isna(val):
        return "MISSING"
    s = str(val).strip()
    if re.fullmatch(r"\d{4}-\d{2}", s):
        return "YYYY-MM"
    if re.fullmatch(r"\d{4}/\d{2}", s):
        return "YYYY/MM"
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        return "YYYY-MM-DD"
    if re.fullmatch(r"\d{4}/\d{2}/\d{2}", s):
        return "YYYY/MM/DD"
    if re.fullmatch(r"\d{2}-\d{2}-\d{4}", s):
        return "DD-MM-YYYY_or_MM-DD-YYYY"
    if re.fullmatch(r"\d{2}/\d{2}/\d{4}", s):
        return "DD/MM/YYYY_or_MM/DD/YYYY"
    if re.fullmatch(r"[A-Za-z]{3,9}[- ]\d{4}", s):
        return "MON-YYYY"
    if re.fullmatch(r"\d{6}", s):
        return "YYYYMM"
    return f"OTHER:{s}"


def _parse_flexible_month(series: pd.Series) -> pd.Series:
    """Parse messy date strings into monthly Period('M') without mutating input."""
    cleaned = series.astype("string").str.strip()
    parsed = pd.to_datetime(cleaned, format="%Y-%m", errors="coerce")
    mask = parsed.isna() & cleaned.notna()
    if mask.any():
        parsed.loc[mask] = pd.to_datetime(cleaned.loc[mask], errors="coerce", format="mixed")
    return parsed.dt.to_period("M")


def _normalize_label(series: pd.Series) -> pd.Series:
    """Collapse surrounding/internal extra whitespace and lowercase for drift detection."""
    return (
        series.astype("string")
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
        .str.lower()
    )


def _profile_single_table(name: str, df: pd.DataFrame, path: Path) -> dict[str, Any]:
    """Generate schema, missingness, and duplicate metrics for one raw table."""
    col_profiles: list[dict[str, Any]] = []
    for col in df.columns:
        s = df[col]
        null_count = int(s.isna().sum())
        non_null = s.dropna()
        sample_vals = [str(v) for v in non_null.head(3).tolist()]
        ws_issues = 0
        if pd.api.types.is_string_dtype(s) or s.dtype == object:
            str_vals = non_null.astype(str)
            ws_issues = int((str_vals != str_vals.str.strip()).sum())

        col_profiles.append(
            {
                "column": col,
                "dtype": str(s.dtype),
                "non_null_count": int(len(df) - null_count),
                "null_count": null_count,
                "null_pct": round(float(null_count / max(len(df), 1) * 100.0), 4),
                "unique_count": int(s.nunique(dropna=True)),
                "whitespace_issues": ws_issues,
                "sample_values": sample_vals,
            }
        )

    return {
        "file_name": path.name,
        "file_size_bytes": int(path.stat().st_size),
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "total_missing_cells": int(df.isna().sum().sum()),
        "column_profiles": col_profiles,
    }


def _profile_categorical_drift(df: pd.DataFrame, columns: list[str]) -> dict[str, Any]:
    """Inspect unique raw labels vs whitespace/case-normalized labels."""
    drift: dict[str, Any] = {}
    for col in columns:
        if col not in df.columns:
            continue
        non_null = df[col].dropna().astype(str)
        raw_unique = sorted(non_null.unique().tolist())
        norm = _normalize_label(non_null)
        norm_groups: dict[str, list[str]] = {}
        for raw_val, norm_val in zip(non_null.tolist(), norm.tolist()):
            norm_groups.setdefault(norm_val, [])
            if raw_val not in norm_groups[norm_val]:
                norm_groups[norm_val].append(raw_val)
        variants = {k: sorted(v) for k, v in norm_groups.items() if len(v) > 1}
        drift[col] = {
            "raw_unique_count": len(raw_unique),
            "normalized_unique_count": len(norm_groups),
            "raw_values_preview": raw_unique[:40],
            "case_or_whitespace_variants": variants,
        }
    return drift


def _profile_train_quality(train: pd.DataFrame) -> dict[str, Any]:
    """Run deep domain quality checks on raw train.csv."""
    out: dict[str, Any] = {}
    out["duplicate_record_ids"] = int(train["Record_ID"].duplicated().sum())
    out["unique_record_ids"] = int(train["Record_ID"].nunique(dropna=True))

    date_patterns = train["Date"].map(_classify_date_pattern).value_counts().to_dict()
    parsed_period = _parse_flexible_month(train["Date"])
    out["date_patterns"] = {str(k): int(v) for k, v in date_patterns.items()}
    out["unparseable_dates"] = int(parsed_period.isna().sum())
    valid_periods = parsed_period.dropna()
    out["parsed_date_min"] = str(valid_periods.min()) if not valid_periods.empty else None
    out["parsed_date_max"] = str(valid_periods.max()) if not valid_periods.empty else None

    year_num = pd.to_numeric(train["Year"], errors="coerce")
    month_num = pd.to_numeric(train["Month"], errors="coerce")
    both_valid = parsed_period.notna() & year_num.notna() & month_num.notna()
    year_mismatch = int((parsed_period[both_valid].dt.year != year_num[both_valid]).sum())
    month_mismatch = int((parsed_period[both_valid].dt.month != month_num[both_valid]).sum())
    out["year_non_numeric"] = int(year_num.isna().sum() - train["Year"].isna().sum())
    out["month_non_numeric"] = int(month_num.isna().sum() - train["Month"].isna().sum())
    out["year_mismatch_vs_date"] = year_mismatch
    out["month_mismatch_vs_date"] = month_mismatch
    out["invalid_month_range"] = int(((month_num < 1) | (month_num > 12)).sum())

    # Raw & normalized Date-SKU-Region grain duplicates
    out["raw_date_sku_region_duplicates"] = int(
        train.duplicated(subset=["Date", "SKU_ID", "Region"]).sum()
    )
    norm_key = pd.DataFrame(
        {
            "p": parsed_period.astype(str),
            "sku": train["SKU_ID"].astype("string").str.strip().str.upper(),
            "reg": _normalize_label(train["Region"]),
        }
    )
    out["normalized_period_sku_region_duplicates"] = int(norm_key.duplicated().sum())

    # Numeric checks
    units = pd.to_numeric(train["Units_Sold"], errors="coerce")
    price = pd.to_numeric(train["Unit_Price_USD"], errors="coerce")
    rev = pd.to_numeric(train["Revenue_USD"], errors="coerce")
    out["units_non_numeric"] = int(units.isna().sum() - train["Units_Sold"].isna().sum())
    out["price_non_numeric"] = int(price.isna().sum() - train["Unit_Price_USD"].isna().sum())
    out["revenue_non_numeric"] = int(rev.isna().sum() - train["Revenue_USD"].isna().sum())

    out["units_zero_count"] = int((units == 0).sum())
    out["units_negative_count"] = int((units < 0).sum())
    out["units_fractional_count"] = int(
        ((units.notna()) & (np.abs(units - np.round(units)) > 1e-6)).sum()
    )
    out["units_max"] = float(units.max()) if units.notna().any() else None
    out["units_min"] = float(units.min()) if units.notna().any() else None
    out["units_p99"] = float(units.quantile(0.99)) if units.notna().any() else None

    out["price_le_zero_count"] = int((price <= 0).sum())
    out["revenue_negative_count"] = int((rev < 0).sum())

    recon_mask = units.notna() & price.notna() & rev.notna()
    expected_rev = units[recon_mask] * price[recon_mask]
    diff = (rev[recon_mask] - expected_rev).abs()
    rel_diff = diff / expected_rev.abs().clip(lower=1.0)
    mismatch_mask = diff > 0.05
    out["revenue_reconciliation_checked"] = int(recon_mask.sum())
    out["revenue_mismatch_gt_0_05"] = int(mismatch_mask.sum())
    out["revenue_mismatch_gt_5pct"] = int((rel_diff > 0.05).sum())

    # Load_Timestamp parse check
    ts = pd.to_datetime(train["Load_Timestamp"], errors="coerce", format="mixed")
    out["unparseable_load_timestamp"] = int(
        ts.isna().sum() - train["Load_Timestamp"].isna().sum()
    )

    out["categorical_drift"] = _profile_categorical_drift(
        train,
        ["Product_Family", "Business_Unit", "Sales_Channel", "Region", "Customer_Name"],
    )

    # Price vs SKU median & negative-quantity quick breakdown
    valid_price_mask = price.notna() & (price > 0)
    sku_norm = train["SKU_ID"].astype("string").str.strip().str.upper()
    sku_med_price = (
        pd.DataFrame({"sku": sku_norm[valid_price_mask], "p": price[valid_price_mask]})
        .groupby("sku")["p"]
        .transform("median")
    )
    price_ratio = price[valid_price_mask] / sku_med_price
    out["price_outliers_vs_sku_median"] = {
        "gt_2x_median": int((price_ratio > 2.0).sum()),
        "lt_0_5x_median": int((price_ratio < 0.5).sum()),
    }
    neg_mask = units < 0
    out["negative_units_details"] = {
        "count": int(neg_mask.sum()),
        "with_negative_revenue": int((neg_mask & (rev < 0)).sum()),
        "with_positive_revenue": int((neg_mask & (rev > 0)).sum()),
        "with_zero_or_null_revenue": int((neg_mask & (rev.isna() | (rev == 0))).sum()),
    }
    return out


def _profile_macro_quality(macro: pd.DataFrame) -> dict[str, Any]:
    """Inspect macro_indicators.csv quality, duplicates, date coverage, and numeric anomalies."""
    parsed_period = _parse_flexible_month(macro["Date"])
    year_num = pd.to_numeric(macro["Year"], errors="coerce")
    month_num = pd.to_numeric(macro["Month"], errors="coerce")
    both_valid = parsed_period.notna() & year_num.notna() & month_num.notna()

    indicator_cols = [c for c in macro.columns if c not in ("Date", "Year", "Month")]
    ind_stats: dict[str, Any] = {}
    for col in indicator_cols:
        num = pd.to_numeric(macro[col], errors="coerce")
        non_num = int(num.isna().sum() - macro[col].isna().sum())
        ind_stats[col] = {
            "missing_count": int(macro[col].isna().sum()),
            "non_numeric_strings": non_num,
            "min": float(num.min()) if num.notna().any() else None,
            "p05": float(num.quantile(0.05)) if num.notna().any() else None,
            "median": float(num.median()) if num.notna().any() else None,
            "p95": float(num.quantile(0.95)) if num.notna().any() else None,
            "max": float(num.max()) if num.notna().any() else None,
        }

    return {
        "rows": int(len(macro)),
        "duplicate_dates": int(macro["Date"].duplicated().sum()),
        "date_patterns": {
            str(k): int(v) for k, v in macro["Date"].map(_classify_date_pattern).value_counts().items()
        },
        "parsed_date_min": str(parsed_period.dropna().min()) if parsed_period.notna().any() else None,
        "parsed_date_max": str(parsed_period.dropna().max()) if parsed_period.notna().any() else None,
        "year_mismatch_vs_date": int(
            (parsed_period[both_valid].dt.year != year_num[both_valid]).sum()
        ),
        "month_mismatch_vs_date": int(
            (parsed_period[both_valid].dt.month != month_num[both_valid]).sum()
        ),
        "indicators": ind_stats,
    }


def _profile_stockout_quality(
    stockouts: pd.DataFrame,
    train: pd.DataFrame,
) -> dict[str, Any]:
    """Inspect inventory_stockouts.csv accounting consistency and overlap with train.csv."""
    req = pd.to_numeric(stockouts["Requested_Units"], errors="coerce")
    car = pd.to_numeric(stockouts["Carried_In_Units"], errors="coerce")
    shp = pd.to_numeric(stockouts["Shipped_Units"], errors="coerce")
    bck = pd.to_numeric(stockouts["Backordered_Units"], errors="coerce")
    lst = pd.to_numeric(stockouts["Lost_Units"], errors="coerce")
    fill = pd.to_numeric(stockouts["Fill_Rate_Pct"], errors="coerce")
    days = pd.to_numeric(stockouts["Stockout_Days"], errors="coerce")

    balance_err = (req + car - shp - bck - lst).abs()
    denom = (req + car).replace(0, np.nan)
    calc_fill = (shp / denom) * 100.0
    fill_err = (fill - calc_fill).abs()

    parsed_period = _parse_flexible_month(stockouts["Date"])
    s_keys = set(
        zip(
            parsed_period.astype(str),
            stockouts["SKU_ID"].astype(str).str.strip().str.upper(),
            _normalize_label(stockouts["Region"]),
        )
    )
    train_period = _parse_flexible_month(train["Date"])
    t_keys = set(
        zip(
            train_period.astype(str),
            train["SKU_ID"].astype(str).str.strip().str.upper(),
            _normalize_label(train["Region"]),
        )
    )
    overlap = len(s_keys & t_keys)

    return {
        "rows": int(len(stockouts)),
        "duplicate_date_sku_region": int(
            stockouts.duplicated(subset=["Date", "SKU_ID", "Region"]).sum()
        ),
        "parsed_date_min": str(parsed_period.dropna().min()) if parsed_period.notna().any() else None,
        "parsed_date_max": str(parsed_period.dropna().max()) if parsed_period.notna().any() else None,
        "negative_requested": int((req < 0).sum()),
        "negative_shipped": int((shp < 0).sum()),
        "negative_lost": int((lst < 0).sum()),
        "balance_equation_mismatches": int((balance_err > 1e-6).sum()),
        "fill_rate_mismatch_gt_0_5pct": int((fill_err > 0.5).sum()),
        "stockout_days_out_of_range": int(((days < 0) | (days > 31)).sum()),
        "unique_keys_in_stockouts": len(s_keys),
        "keys_present_in_train": overlap,
        "keys_missing_from_train": len(s_keys) - overlap,
        "reasons": {
            str(k): int(v) for k, v in stockouts["Reason"].value_counts(dropna=False).items()
        },
        "categorical_drift": _profile_categorical_drift(stockouts, ["Region", "Reason"]),
    }


def _profile_relationships(datasets: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Cross-table integrity checks: SKU master coverage, test alignment, lifecycle rules."""
    train = datasets["train"]
    test = datasets["test"]
    sku_master = datasets["sku_master"]
    events = datasets["events_calendar"]
    sample_sub = datasets["sample_submission"]
    stockouts = datasets["inventory_stockouts"]

    norm_sku_train = set(train["SKU_ID"].astype(str).str.strip().str.upper())
    norm_sku_test = set(test["SKU_ID"].astype(str).str.strip().str.upper())
    norm_sku_master = set(sku_master["SKU_ID"].astype(str).str.strip().str.upper())
    norm_sku_stock = set(stockouts["SKU_ID"].astype(str).str.strip().str.upper())

    train_regions = set(_normalize_label(train["Region"]).dropna())
    test_regions = set(_normalize_label(test["Region"]).dropna())

    # Lifecycle checks on train & test vs sku_master
    master_lu = sku_master.copy()
    master_lu["sku_norm"] = master_lu["SKU_ID"].astype(str).str.strip().str.upper()
    master_lu["launch_p"] = _parse_flexible_month(master_lu["Launch_Date"])
    master_lu["eol_p"] = _parse_flexible_month(master_lu["EOL_Date"])
    lu_dedup = master_lu.drop_duplicates(subset=["sku_norm"])

    def _lifecycle_violations(df: pd.DataFrame, units_col: str | None = None) -> dict[str, int]:
        tmp = pd.DataFrame(
            {
                "sku_norm": df["SKU_ID"].astype(str).str.strip().str.upper(),
                "p": _parse_flexible_month(df["Date"]),
            }
        )
        if units_col is not None:
            tmp["units"] = pd.to_numeric(df[units_col], errors="coerce")
        merged = tmp.merge(lu_dedup[["sku_norm", "launch_p", "eol_p"]], on="sku_norm", how="left")
        pre_launch = merged["p"].notna() & merged["launch_p"].notna() & (merged["p"] < merged["launch_p"])
        post_eol = merged["p"].notna() & merged["eol_p"].notna() & (merged["p"] > merged["eol_p"])
        res = {
            "rows_before_launch": int(pre_launch.sum()),
            "rows_after_eol": int(post_eol.sum()),
        }
        if units_col is not None:
            pos = merged["units"].fillna(0) > 0
            res["positive_units_before_launch"] = int((pre_launch & pos).sum())
            res["positive_units_after_eol"] = int((post_eol & pos).sum())
        return res

    test_periods = _parse_flexible_month(test["Date"])
    test_keys = set(
        zip(
            test["SKU_ID"].astype(str).str.strip().str.upper(),
            _normalize_label(test["Region"]),
        )
    )
    train_keys = set(
        zip(
            train["SKU_ID"].astype(str).str.strip().str.upper(),
            _normalize_label(train["Region"]),
        )
    )

    # Family <-> Business_Unit consistency across master, train, test
    def _bu_mismatches(df: pd.DataFrame) -> list[dict[str, Any]]:
        fam = _normalize_label(df["Product_Family"])
        bu = _normalize_label(df["Business_Unit"])
        sub = pd.DataFrame({"fam": fam, "bu": bu, "sku": df["SKU_ID"].astype(str).str.strip().str.upper()})
        counts = sub.groupby(["fam", "bu"], dropna=False).size().reset_index(name="n")
        modal_bu = counts.sort_values("n", ascending=False).drop_duplicates("fam")[["fam", "bu"]].rename(
            columns={"bu": "expected_bu"}
        )
        merged = sub.merge(modal_bu, on="fam", how="left")
        bad = merged[merged["bu"] != merged["expected_bu"]]
        if bad.empty:
            return []
        grp = (
            bad.groupby(["fam", "bu", "expected_bu", "sku"])
            .size()
            .reset_index(name="rows")
            .head(20)
        )
        return grp.to_dict(orient="records")

    return {
        "sku_counts": {
            "sku_master_rows": int(len(sku_master)),
            "sku_master_unique": len(norm_sku_master),
            "train_unique": len(norm_sku_train),
            "test_unique": len(norm_sku_test),
            "stockouts_unique": len(norm_sku_stock),
            "train_skus_missing_in_master": sorted(norm_sku_train - norm_sku_master),
            "test_skus_missing_in_master": sorted(norm_sku_test - norm_sku_master),
            "test_skus_not_in_train_cold_start": sorted(norm_sku_test - norm_sku_train),
            "train_skus_not_in_test_count": len(norm_sku_train - norm_sku_test),
        },
        "sku_master_lifecycle_counts": {
            str(k): int(v)
            for k, v in sku_master["Lifecycle_Status"].value_counts(dropna=False).items()
        },
        "sku_master_replaces_sku_non_null": int(sku_master["Replaces_SKU"].notna().sum()),
        "sku_master_eol_non_null": int(sku_master["EOL_Date"].notna().sum()),
        "region_coverage": {
            "train_normalized_regions": sorted(train_regions),
            "test_normalized_regions": sorted(test_regions),
        },
        "series_coverage": {
            "train_sku_region_pairs": len(train_keys),
            "test_sku_region_pairs": len(test_keys),
            "test_pairs_not_in_train": len(test_keys - train_keys),
        },
        "test_window": {
            "rows": int(len(test)),
            "date_min": str(test_periods.min()),
            "date_max": str(test_periods.max()),
            "unique_months": int(test_periods.nunique()),
            "duplicate_date_sku_region": int(
                test.duplicated(subset=["Date", "SKU_ID", "Region"]).sum()
            ),
        },
        "train_lifecycle_check": _lifecycle_violations(train, units_col="Units_Sold"),
        "test_lifecycle_check": _lifecycle_violations(test),
        "events_calendar_summary": {
            "rows": int(len(events)),
            "unique_event_ids": int(events["Event_ID"].nunique()),
            "scope_types": {
                str(k): int(v) for k, v in events["Scope_Type"].value_counts(dropna=False).items()
            },
            "event_types": {
                str(k): int(v) for k, v in events["Event_Type"].value_counts(dropna=False).items()
            },
            "open_ended_events": int(events["End_Date"].isna().sum()),
        },
        "sample_submission_columns": list(sample_sub.columns),
        "sample_submission_rows": int(len(sample_sub)),
        "family_bu_contradictions": {
            "sku_master": _bu_mismatches(sku_master),
            "train": _bu_mismatches(train),
            "test": _bu_mismatches(test),
        },
    }


def profile_datasets(
    datasets: dict[str, pd.DataFrame],
    raw_dir: Path | str = DEFAULT_RAW_DIR,
    reports_dir: Path | str = DEFAULT_REPORTS_DIR,
) -> dict[str, Any]:
    """Profile all raw datasets and write JSON, CSV, and Markdown profiling reports."""
    paths = verify_raw_files(raw_dir)
    out_dir = Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tables_profile = {
        name: _profile_single_table(name, df, paths[name]) for name, df in datasets.items()
    }
    train_quality = _profile_train_quality(datasets["train"])
    macro_quality = _profile_macro_quality(datasets["macro_indicators"])
    stockout_quality = _profile_stockout_quality(
        datasets["inventory_stockouts"], datasets["train"]
    )
    relationships = _profile_relationships(datasets)

    report = {
        "tables": tables_profile,
        "train_quality": train_quality,
        "macro_quality": macro_quality,
        "stockout_quality": stockout_quality,
        "relationships": relationships,
    }

    # Save machine-readable JSON
    json_path = out_dir / "initial_data_profile.json"
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, default=str)

    # Save flat per-column CSV summary
    summary_rows: list[dict[str, Any]] = []
    for table_name, t_prof in tables_profile.items():
        for c_prof in t_prof["column_profiles"]:
            summary_rows.append(
                {
                    "dataset": table_name,
                    "file_name": t_prof["file_name"],
                    "table_rows": t_prof["rows"],
                    "exact_duplicate_rows": t_prof["exact_duplicate_rows"],
                    **c_prof,
                    "sample_values": " | ".join(c_prof["sample_values"]),
                }
            )
    pd.DataFrame(summary_rows).to_csv(
        out_dir / "data_profiling_summary.csv", index=False
    )

    # Save concise Markdown report
    md_lines = [
        "# Initial Data Profiling Report (Stage 1)",
        "",
        "## 1. File Inventory & Dimensions",
        "| Dataset | File | Rows | Columns | Exact Dup Rows | Missing Cells | Size (KB) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for name, tp in tables_profile.items():
        md_lines.append(
            f"| {name} | {tp['file_name']} | {tp['rows']:,} | {tp['columns']} | "
            f"{tp['exact_duplicate_rows']:,} | {tp['total_missing_cells']:,} | "
            f"{tp['file_size_bytes'] / 1024:.1f} |"
        )

    md_lines.extend(
        [
            "",
            "## 2. Key Quality Findings in `train.csv`",
            f"- Duplicate `Record_ID` rows: **{train_quality['duplicate_record_ids']:,}**",
            f"- Raw `(Date, SKU_ID, Region)` duplicates: **{train_quality['raw_date_sku_region_duplicates']:,}**",
            f"- Normalized `(Period, SKU_ID, Region)` duplicates: **{train_quality['normalized_period_sku_region_duplicates']:,}**",
            f"- Date patterns: `{train_quality['date_patterns']}` (unparseable: {train_quality['unparseable_dates']})",
            f"- `Year` mismatch vs `Date`: **{train_quality['year_mismatch_vs_date']:,}** | `Month` mismatch vs `Date`: **{train_quality['month_mismatch_vs_date']:,}**",
            f"- Non-numeric strings -> Units: {train_quality['units_non_numeric']}, Price: {train_quality['price_non_numeric']}, Revenue: {train_quality['revenue_non_numeric']}",
            f"- `Units_Sold == 0`: **{train_quality['units_zero_count']:,}** | `Units_Sold < 0`: **{train_quality['units_negative_count']:,}** | Fractional: **{train_quality['units_fractional_count']:,}**",
            f"- `Unit_Price_USD <= 0`: **{train_quality['price_le_zero_count']:,}** | `Revenue_USD < 0`: **{train_quality['revenue_negative_count']:,}**",
            f"- Revenue reconciliation (`|Revenue - Units * Price| > 0.05`): **{train_quality['revenue_mismatch_gt_0_05']:,}** (>{5}% rel diff: **{train_quality['revenue_mismatch_gt_5pct']:,}**)",
            "",
            "## 3. Macro, Stockouts & Cross-Table Relationships",
            f"- `macro_indicators.csv`: {macro_quality['rows']} rows, range `{macro_quality['parsed_date_min']}` -> `{macro_quality['parsed_date_max']}`, duplicate dates: {macro_quality['duplicate_dates']}",
            f"- `inventory_stockouts.csv`: {stockout_quality['rows']:,} rows, range `{stockout_quality['parsed_date_min']}` -> `{stockout_quality['parsed_date_max']}`, balance mismatches: {stockout_quality['balance_equation_mismatches']}, keys in train: {stockout_quality['keys_present_in_train']:,} / {stockout_quality['unique_keys_in_stockouts']:,}",
            f"- `sku_master.csv`: {relationships['sku_counts']['sku_master_rows']} rows ({relationships['sku_counts']['sku_master_unique']} unique SKUs); test cold-start SKUs not in train: {len(relationships['sku_counts']['test_skus_not_in_train_cold_start'])}",
            f"- `test.csv`: {relationships['test_window']['rows']:,} rows (`{relationships['test_window']['date_min']}` -> `{relationships['test_window']['date_max']}`, {relationships['test_window']['unique_months']} months), new `(SKU, Region)` pairs not in train: {relationships['series_coverage']['test_pairs_not_in_train']:,}",
            f"- Lifecycle violations in train: before launch={relationships['train_lifecycle_check']['rows_before_launch']:,} (pos units={relationships['train_lifecycle_check']['positive_units_before_launch']:,}), after EOL={relationships['train_lifecycle_check']['rows_after_eol']:,} (pos units={relationships['train_lifecycle_check']['positive_units_after_eol']:,})",
            f"- Lifecycle violations in test: before launch={relationships['test_lifecycle_check']['rows_before_launch']:,}, after EOL={relationships['test_lifecycle_check']['rows_after_eol']:,}",
        ]
    )
    (out_dir / "initial_data_profiling_report.md").write_text(
        "\n".join(md_lines), encoding="utf-8"
    )

    return report


def main() -> None:
    """CLI entrypoint for loading and profiling all raw datasets."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    datasets = load_raw_datasets()
    report = profile_datasets(datasets)
    print(json.dumps(
        {
            "tables": {
                k: {
                    "rows": v["rows"],
                    "columns": v["columns"],
                    "exact_duplicate_rows": v["exact_duplicate_rows"],
                    "total_missing_cells": v["total_missing_cells"],
                }
                for k, v in report["tables"].items()
            },
            "train_quality_summary": {
                k: v for k, v in report["train_quality"].items() if k != "categorical_drift"
            },
            "macro_quality": report["macro_quality"],
            "stockout_quality_summary": {
                k: v for k, v in report["stockout_quality"].items() if k != "categorical_drift"
            },
            "relationships": report["relationships"],
        },
        indent=2,
        default=str,
    ))


if __name__ == "__main__":
    main()
