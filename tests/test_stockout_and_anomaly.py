"""Unit tests for stockout correction and anomaly detection."""

import pandas as pd

from src.anomaly_detection import detect_anomalies
from src.stockout_correction import (
    estimate_unconstrained_demand,
    validate_stockout_records,
)


def test_stockout_accounting_and_correction(tmp_path) -> None:
    sm = pd.DataFrame(
        {
            "SKU_ID": ["ELA-001", "BSS-001"],
            "Product_Family": ["Electrical Assemblies", "Brake & Safety Systems"],
            "Business_Unit": ["Electronics & Controls", "Safety & Compliance"],
            "SKU_Description": ["ECM", "Caliper"],
            "Size_Class": ["Heavy-Duty 70", "Industrial 100"],
            "Powertrain_Application": ["ICE", "Universal"],
            "Launch_Date": ["2015-01", "2015-01"],
            "EOL_Date": [None, None],
            "Replaces_SKU": [None, None],
            "Lifecycle_Status": ["Active", "Active"],
        }
    )
    train_clean = pd.DataFrame(
        {
            "Record_ID": ["R1", "R2"],
            "Date": ["2021-04", "2021-05"],
            "Year": [2021, 2021],
            "Month": [4, 5],
            "SKU_ID": ["ELA-001", "ELA-001"],
            "Customer_Name": ["Apex Tier One", "Apex Tier One"],
            "Sales_Channel": ["Direct OEM", "Direct OEM"],
            "Region": ["Europe", "Europe"],
            "Units_Sold": [20.0, 5.0],
            "Unit_Price_USD": [500.0, 500.0],
            "Revenue_USD": [10000.0, 2500.0],
            "Load_Timestamp": ["2021-05-01", "2021-06-01"],
            "Product_Family": ["Electrical Assemblies", "Electrical Assemblies"],
            "Business_Unit": ["Electronics & Controls", "Electronics & Controls"],
            "SKU_Description": ["ECM", "ECM"],
            "Size_Class": ["Heavy-Duty 70", "Heavy-Duty 70"],
            "Powertrain_Application": ["ICE", "ICE"],
            "Launch_Date": ["2015-01", "2015-01"],
            "EOL_Date": [None, None],
            "Replaces_SKU": [None, None],
            "Lifecycle_Status": ["Active", "Active"],
            "Units_Sold_Raw": [20.0, 5.0],
            "Unit_Price_Raw": [500.0, 500.0],
            "Revenue_Raw": [10000.0, 2500.0],
            "Data_Correction_Flag": ["Clean", "Clean"],
        }
    )
    so_raw = pd.DataFrame(
        {
            "Date": ["2021-04", "2021-05", "2021-06"],
            "SKU_ID": ["ELA-001", "ELA-001", "BSS-001"],
            "Region": ["Europe", "Europe", "North America"],
            "Requested_Units": [50, 0, 30],
            "Carried_In_Units": [0, 10, 0],
            "Shipped_Units": [20, 5, 18],
            "Backordered_Units": [10, 2, 4],
            "Lost_Units": [20, 3, 8],
            "Fill_Rate_Pct": [40.0, 50.0, 60.0],
            "Stockout_Days": [12, 10, 8],
            "Reason": ["Semiconductor allocation", "Semiconductor allocation", "Logistics delay"],
        }
    )

    validated = validate_stockout_records(so_raw)
    assert validated["Is_Balance_Valid"].all()

    unc, analysis, logs = estimate_unconstrained_demand(
        train_clean, so_raw, sm, processed_dir=tmp_path
    )
    assert len(unc) == 3
    r1 = unc[(unc["Date"] == "2021-04") & (unc["SKU_ID"] == "ELA-001")].iloc[0]
    r2 = unc[(unc["Date"] == "2021-05") & (unc["SKU_ID"] == "ELA-001")].iloc[0]
    r3 = unc[(unc["Date"] == "2021-06") & (unc["SKU_ID"] == "BSS-001")].iloc[0]
    assert r1["Unconstrained_Demand"] == 50.0
    # Carried-in only month must not treat backorder shipment as new demand
    assert r2["Unconstrained_Demand"] == 0.0
    # Stockout row missing from train recovered via Requested_Units
    assert r3["Unconstrained_Demand"] == 30.0
    assert len(analysis) == 3
    assert len(logs) >= 2


def test_anomaly_detection_runs(tmp_path) -> None:
    df = pd.DataFrame(
        {
            "Record_ID": [f"R{i}" for i in range(30)],
            "Date": [f"2023-{m:02d}" if m <= 12 else (f"2024-{m-12:02d}" if m <= 24 else f"2025-{m-24:02d}") for m in range(1, 31)],
            "SKU_ID": ["BSS-001"] * 30,
            "Region": ["Europe"] * 30,
            "Product_Family": ["Brake & Safety Systems"] * 30,
            "Sales_Channel": ["Direct OEM"] * 30,
            "Customer_Name": ["Apex Tier One"] * 15 + ["Solaris Automotive"] * 15,
            "Units_Sold": [20.0] * 15 + [0.0] * 10 + [200.0] + [20.0] * 4,
            "Unconstrained_Demand": [20.0] * 15 + [0.0] * 10 + [200.0] + [20.0] * 4,
        }
    )
    ev = pd.DataFrame(
        {
            "Event_ID": ["EV-1"],
            "Start_Date": ["2024-01"],
            "End_Date": ["2024-02"],
            "Start_Month": ["2024-01"],
            "End_Month": ["2024-02"],
            "Scope_Type": ["Global"],
            "Scope_Value": ["All"],
            "Event_Type": ["Disruption"],
            "Description": ["Test event"],
        }
    )
    reg = detect_anomalies(df, ev, [], [], processed_dir=tmp_path, reports_dir=tmp_path)
    cats = set(reg["issue_category"])
    assert "Account Change: Customer Switch" in cats
    assert any("Disruption" in c for c in cats)
