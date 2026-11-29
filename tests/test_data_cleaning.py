"""Automated tests for Stage 2 data cleaning and validation rules."""

import pandas as pd

from src.data_cleaning import (
    clean_macro_indicators,
    clean_sku_master,
    clean_train,
    normalize_region,
    normalize_sales_channel,
    normalize_sku_id,
    parse_flexible_month,
)


def test_normalize_helpers() -> None:
    assert normalize_sku_id(" bss_10 ") == "BSS-010"
    assert normalize_sku_id("PTC001") == "PTC-001"
    assert normalize_sku_id("ela-5") == "ELA-005"

    assert normalize_region("APAC") == "Asia Pacific"
    assert normalize_region("N. America") == "North America"
    assert normalize_region("ME&A") == "Middle East & Africa"
    assert normalize_region("LatAm") == "Latin America"
    assert normalize_region("EU") == "Europe"
    assert normalize_region("INDIA ") == "India"

    assert normalize_sales_channel("T1 Distributor") == "Tier-1 Distributor"
    assert normalize_sales_channel("OEM Direct") == "Direct OEM"
    assert normalize_sales_channel("After-market") == "Aftermarket"


def test_parse_flexible_month() -> None:
    s = pd.Series(["2019-01", "Jan 2019", "2019/02", "2019-03-15", "04-2020", "05/2021"])
    p = parse_flexible_month(s)
    assert p.astype(str).tolist() == [
        "2019-01",
        "2019-01",
        "2019-02",
        "2019-03",
        "2020-04",
        "2021-05",
    ]


def test_clean_macro_indicators() -> None:
    macro = pd.DataFrame(
        {
            "Date": ["2019-01", "2019-02", "2022-06", "2022-06", "2023-05", "2023-06"],
            "Year": [2019, 2019, 2022, 2022, 2023, 2023],
            "Month": [1, 2, 6, 6, 5, 6],
            "ISM_Manufacturing_PMI": [54.0, 52.9, 53.9, 52.7, 4.79, 46.1],
            "Auto_Production_YoY_Pct": [-0.015, -0.023, 3.2, 3.2, 7.9, 10.5],
            "Vehicle_Inventory_Days": [68.0, None, 33.9, 33.9, 48.3, 47.8],
        }
    )
    cleaned, logs = clean_macro_indicators(macro)
    assert len(cleaned) == 5
    assert cleaned["Date"].is_unique
    assert cleaned["Vehicle_Inventory_Days"].isna().sum() == 0
    assert abs(cleaned.loc[cleaned["Date"] == "2019-01", "Auto_Production_YoY_Pct"].iloc[0] - (-1.5)) < 1e-6
    assert abs(cleaned.loc[cleaned["Date"] == "2023-05", "ISM_Manufacturing_PMI"].iloc[0] - 47.9) < 1e-6
    assert len(logs) >= 3


def test_clean_train_rules() -> None:
    sm_raw = pd.DataFrame(
        {
            "SKU_ID": ["BSS-001", "PMP-004"],
            "Product_Family": ["Brake & Safety Systems", "Precision Machined Parts"],
            "Business_Unit": ["Safety & Compliance", "Power & Drive Systems"],
            "SKU_Description": ["Caliper", "Spindle"],
            "Size_Class": ["Industrial 100", "Compact 12"],
            "Powertrain_Application": ["Universal", "Universal"],
            "Launch_Date": ["2018-01", "2018-01"],
            "EOL_Date": [None, None],
            "Replaces_SKU": [None, None],
            "Lifecycle_Status": ["Active", "Active"],
        }
    )
    tr_raw = pd.DataFrame(
        {
            "Record_ID": ["R1", "R1", "R2", "R3", "R4", "R5", "R6"],
            "Date": ["2026-01", "2026-01", "2062-02", "2026-03", "2026-04", "2026-05", "2026-06"],
            "Year": [2026, 2026, 2026, 2026, 2026, 2026, 2026],
            "Month": [2, 1, 2, 3, 4, 5, 6],
            "Product_Family": ["Brake & Safety Systems"] * 6 + ["Precision Machined Parts"],
            "Business_Unit": ["Safety & Compliance"] * 6 + ["Advanced Manufacturing"],
            "SKU_ID": ["bss_1", "BSS-001", "BSS001", "BSS-1", "BSS-001", "BSS-001", "PMP-004"],
            "SKU_Description": ["Caliper"] * 6 + ["Spindle"],
            "Customer_Name": ["Apex TierOne"] * 7,
            "Sales_Channel": ["T1 Distributor"] * 7,
            "Region": ["N. America", "North America", "APAC", "EU", "India", "LATAM", "North America"],
            "Units_Sold": ["10", "20", "-15", "10", None, "1,000", "30"],
            "Unit_Price_USD": [100.0, 100.0, 100.0, 10000.0, 100.0, 100.0, 200.0],
            "Revenue_USD": [1000.0, 2000.0, -1500.0, 1000.0, 2500.0, 10000.0, 6000.0],
            "Load_Timestamp": [
                "2026-02-01 01:00:00",
                "2026-02-02 01:00:00",
                "2026-03-01 01:00:00",
                "2026-04-01 01:00:00",
                "2026-05-01 01:00:00",
                "2026-06-01 01:00:00",
                "2026-07-01 01:00:00",
            ],
        }
    )
    sm_clean, sm_logs = clean_sku_master(sm_raw, tr_raw, None)
    assert sm_clean.loc[sm_clean["SKU_ID"] == "PMP-004", "Business_Unit"].iloc[0] == "Advanced Manufacturing"
    assert len(sm_logs) == 1

    ev_clean = pd.DataFrame(
        {
            "Event_ID": [],
            "Start_Date": [],
            "End_Date": [],
            "Scope_Type": [],
            "Scope_Value": [],
            "Event_Type": [],
            "Description": [],
            "Start_Month": [],
            "End_Month": [],
        }
    )
    cleaned, logs, unres, metrics = clean_train(tr_raw, sm_clean, ev_clean)
    assert len(cleaned) == 6
    assert cleaned.loc[cleaned["Record_ID"] == "R1", "Units_Sold"].iloc[0] == 20
    assert cleaned.loc[cleaned["Record_ID"] == "R2", "Date"].iloc[0] == "2026-02"
    assert cleaned.loc[cleaned["Record_ID"] == "R2", "Units_Sold"].iloc[0] == 15
    assert cleaned.loc[cleaned["Record_ID"] == "R3", "Unit_Price_USD"].iloc[0] == 100.0
    assert cleaned.loc[cleaned["Record_ID"] == "R4", "Units_Sold"].iloc[0] == 25
    assert cleaned.loc[cleaned["Record_ID"] == "R5", "Units_Sold"].iloc[0] == 100
    assert cleaned["Units_Sold"].isna().sum() == 0
    assert len(unres) == 0
