# MKS Demand Intelligence Control Tower — Architecture & Methodology

## 1. System Architecture

```
data/raw/*.csv (immutable ERP, master, macro, events, stockouts, test)
   │
   ├── src/data_loader.py         ──► initial_data_profile.json / .md / .csv
   ├── src/data_cleaning.py       ──► cleaned_train, cleaned_test, cleaned_macro, cleaned_sku_master,
   │                                  data_quality_report.csv, unresolved_data_issues.csv
   ├── src/stockout_correction.py ──► unconstrained_demand.csv, stockout_analysis.csv
   ├── src/anomaly_detection.py   ──► anomaly_register.csv, anomaly_summary.csv
   ├── src/eda_analysis.py        ──► outputs/figures/*.png, macro_lead_lag_stability.csv,
   │                                  customer_ordering_cycles.csv
   ├── src/feature_engineering.py ──► DemandPanel (N×T causal matrix), 132 leak-free features
   ├── src/model_training.py      ──► 19m rolling-origin backtesting across 10 models,
   │   + src/evaluation.py            model_comparison_report.csv, models/*.joblib
   ├── src/forecasting.py         ──► final_submission.csv (58,219 rows), forecast_intervals.csv,
   │   + src/validation.py            family_forecast.csv, regional_forecast.csv, sku_forecast.csv
   └── dashboard/app.py           ──► Interactive Dark-Navy Enterprise Control Tower (7 tabs)
```

## 2. Data Cleaning & Business Rules Applied

1. **Record Deduplication:** Sorted by parsed `Load_Timestamp` and retained latest load per `Record_ID`.
2. **Authoritative Date & Typo Recovery:** Parsed mixed date formats (`YYYY-MM`, `MON-YYYY`, `YYYY/MM`, `YYYY-MM-DD`, `MM-YYYY`, `MM/YYYY`). Reconciled `246` `Year/Month` mismatches against authoritative `Date`, and resolved `30` `2062-MM` rows verified independently by `Year == 2026` and `Load_Timestamp` year `2026`.
3. **Canonical Reference Standardization:** Standardized `SKU_ID` variants to `XXX-NNN`, normalized all 29 region aliases into 6 canonical regions, normalized 17 channel variants into 4 channels, resolved 220 customer name variants onto 12 canonical OEM/tier-1 accounts, and corrected `PMP-004`'s `Business_Unit` contradiction (`Power & Drive Systems` -> `Advanced Manufacturing`) in `cleaned_sku_master.csv`.
4. **Missing Region & Target Handling:** Recovered missing `Region` deterministically via MEA-exclusive accounts and single missing SKU-month slots; preserved the `9` genuinely ambiguous rows and the `382` unmigrated `2023-03..2023-05` Latin America ERP migration rows (`EV-033`) in `unresolved_data_issues.csv` without fabricating missing values.
5. **Negative Quantities & Revenue Reconciliation:** Verified `491` negative `Units_Sold` rows as sign-entry errors against `inventory_stockouts.csv` and single-row grain uniqueness. Repaired `100x` cents-vs-USD unit prices, H2-2021 India 10-unit pack invoicing (`Price /= 10`, `Units *= 10`), `10x/100x` unit scale errors, and `10x` revenue scale errors while preserving genuine demand spikes and minor invoice variances (`<=10%`).

## 3. Stockout Correction & Unconstrained Demand

- Audited accounting balance `Requested_Units + Carried_In_Units == Shipped_Units + Backordered_Units + Lost_Units` across all `5,830` rows in `inventory_stockouts.csv`.
- Replaced constrained shipments with `Requested_Units` when positive, set `Unconstrained_Demand = 0` on backorder-only shipment months (`Requested_Units == 0`, `Carried_In_Units > 0`) to prevent double-counting prior demand, and recovered missing train rows evidenced by stockouts.
- Addressed incomplete stockout reporting during the `2021-03..2022-09` semiconductor shortage (`EV-019`) by applying a capped monthly fill-rate adjustment to unrecorded `Electrical Assemblies` drops below 85% of SKU-Region non-shortage baseline.

## 4. Feature Engineering & Leakage Prevention

- All lag (`1, 2, 3, 4, 6, 12, 18, 24`), rolling (`3, 6, 12, 24`), EWM, same-calendar-month (`seasonal_same_month_avg`), ordering-cycle (`ADI`, `CV2`, `months_since_last_order`, `cycle_due_flag`, `expected_sba_level`), and predecessor `Replaces_SKU` features are computed inside `extract_step_features(panel, work_demand_mat, t_idx)` strictly slicing `work_demand_mat[:, :t_idx]`.
- Verified automatically via `tests/test_feature_engineering.py::test_zero_target_leakage`.

## 5. Forecasting Architecture & Lifecycle Enforcement

- **Baselines & Intermittent Models:** `Seasonal_Naive`, `Moving_Average`, `Historical_Seasonal_Avg`, `Croston`, `SBA`.
- **ML & Hybrid Models:** Recursive `LightGBM`, recursive `XGBoost`, horizon-invariant `LightGBM_LongHorizon` (immune to short-lag recursive drift over 19 months), two-stage cycle-preserving `Hurdle_Cycle_LGBM`, and `Regime_Horizon_Ensemble`.
- **Cold-Start & EOL Constraints:** Enforces `0` before `Launch_Date` and after `EOL_Date`, and transfers predecessor (`Replaces_SKU`) regional demand history with empirical transition ramp weights for `PMP-020`, `PTC-029`, and `THM-012`.
- **Calibrated Uncertainty & Hierarchy:** Combines LightGBM quantile models (`P10`/`P90`) with out-of-sample backtest residual quantiles by horizon bucket and SBC intermittency regime, preserving bottom-up exact additivity across SKU, Family, Region, and Total demand.
