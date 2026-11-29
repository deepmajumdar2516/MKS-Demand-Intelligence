# Data Dictionary — Processed & Forecast Outputs

## Processed Datasets (`data/processed/`)

| File | Description |
|---|---|
| `cleaned_train.csv` | Deduplicated, standardized historical sales (`244,566` rows) with authoritative `Date`, reconciled quantities/prices/revenues, and `Data_Correction_Flag`. |
| `cleaned_test.csv` | Standardized test schedule (`58,219` rows, original row order preserved) enriched with `sku_master` lifecycle and product attributes. |
| `cleaned_macro_indicators.csv` | Deduplicated (`113` unique monthly rows `2019-01..2028-05`), scale-corrected, and interpolated 8 macroeconomic indicators. |
| `cleaned_sku_master.csv` | Standardized `601` SKU records with `Business_Unit` contradiction repaired (`PMP-004`) and effective `Launch_Date` aligned for `BSS-018`. |
| `unconstrained_demand.csv` | Historical monthly `(Date, SKU_ID, Region)` demand panel combining cleaned shipments, stockout `Requested_Units`, missing train row recoveries, and capped `EV-019` semiconductor allocation uplift. |
| `stockout_analysis.csv` | Validated accounting reconciliation of all `5,830` stockout records with lost-sales revenue estimates. |
| `data_quality_report.csv` | Before-versus-after metrics across cleaning dimensions. |
| `anomaly_register.csv` | Complete audit trail separating data errors fixed from genuine demand spikes, early buying, customer switches, ordering-cycle changes, structural breaks, and calendar events. |
| `unresolved_data_issues.csv` | Preserved unresolved anomalies (LatAm Mar–May 2023 ERP migration missing records and 9 ambiguous missing-region records). |

## Forecast Outputs (`outputs/forecasts/`)

| File | Description |
|---|---|
| `final_submission.csv` | Hackathon deliverable (`58,219` rows, exact columns `Date,SKU_ID,Region,Units_Sold_Forecast`, exact `test.csv` order, non-negative integers). |
| `forecast_intervals.csv` | Full `58,219`-row forecast enriched with `P10_Forecast`, `P50_Forecast`, `P90_Forecast`, expected/P90 revenue, intermittency class, and lifecycle flags. |
| `forecast_summary.csv` | Monthly aggregate forecast (`2026-11..2028-05`) with `P10/P50/P90` totals and revenue. |
| `family_forecast.csv` | Hierarchically coherent monthly forecast by `Product_Family`. |
| `regional_forecast.csv` | Hierarchically coherent monthly forecast by `Region`. |
| `sku_forecast.csv` | 19-month SKU-level totals, P10/P90 ranges, and expected revenue. |
| `submission_validation_report.json` | Automated validation checks confirming schema, row count, alignment, non-negativity, integer types, horizon, and Launch/EOL rules. |
