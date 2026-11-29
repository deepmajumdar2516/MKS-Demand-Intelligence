# MKS Demand Intelligence Control Tower

End-to-end unconstrained demand forecasting, anomaly auditing, stockout recovery, and interactive planning control tower for **Celeris Automobili Industrial** (MKS AI/ML Hackathon — Phase 2).

DashBoard link - https://mks-demand-intelligence.streamlit.app/

---

## 1. Business Problem & Scope

- **Organization:** Celeris Automobili Industrial (tier-1 supplier of automotive & industrial components).
- **Scale:** 601 master SKUs across 7 Product Families, 5 Business Units, 6 Global Regions, 4 Sales Channels, and 12 OEM / Tier-1 Customers.
- **Historical Window:** January 2019 – October 2026 (`248,248` raw ERP rows).
- **Forecast Horizon:** November 2026 – May 2028 (19 months, `58,219` rows in `test.csv`).
- **Objective:** Predict **unconstrained monthly customer demand** (`Units_Sold_Forecast`) rather than supply-constrained shipments, honoring all ERP data-cleaning, lifecycle, ordering-cycle, macro, and calendar event rules.

---

## 2. Solution Architecture

```
MKS_Demand_Intelligence/
├── data/
│   ├── raw/                  # Immutable original CSV inputs (7 files)
│   └── processed/            # Cleaned tables, unconstrained_demand.csv, anomaly_register.csv, data_quality_report.csv
├── docs/
│   ├── ARCHITECTURE_AND_METHODOLOGY.md
│   └── DATA_DICTIONARY.md
├── notebooks/
│   └── 01_demand_intelligence_eda_and_modeling.ipynb
├── src/
│   ├── data_loader.py        # Schema verification, raw loading, initial profiling
│   ├── data_cleaning.py      # Deduplication, date parsing, label standardization, price/revenue reconciliation
│   ├── stockout_correction.py# Accounting audit, Requested_Units recovery, EV-019 incomplete coverage adjustment
│   ├── anomaly_detection.py  # Error audit + outlier/spike, customer switch, cycle change & structural break register
│   ├── eda_analysis.py       # Quantitative EDA, macro lead/lag stability, EV transition & charts
│   ├── feature_engineering.py# Vectorized N×T DemandPanel, 132 leak-free features, Replaces_SKU transfer
│   ├── model_training.py     # 10-model 19-month rolling-origin backtest + final LightGBM/XGBoost/Hurdle/Quantile fit
│   ├── evaluation.py         # MAE, RMSE, WAPE, Bias by overall, family, region, horizon, intermittency
│   ├── forecasting.py        # Recursive 19m forecast, calibrated P10/P50/P90, hierarchy checks, What-If simulator
│   └── validation.py         # Strict programmatic submission validator
├── models/                   # Persisted .joblib artifacts & model_metadata.json
├── outputs/
│   ├── forecasts/            # final_submission.csv, forecast_intervals.csv, summary & hierarchy CSVs
│   ├── reports/              # Model comparison, backtest slices, feature importances, completion report
│   └── figures/              # High-resolution EDA & evaluation PNGs
├── dashboard/
│   └── app.py                # Dark-navy Streamlit Control Tower (5 mandatory + 7 optional expert views)
├── tests/                    # Automated pytest suite (19 tests)
└── main.py                   # Reproducible one-command pipeline CLI (--stage all|profile|clean|eda|features|train|forecast|validate)
```

---

## 3. Data Cleaning, Anomaly Detection & Stockout Methodology

### Key Data Remediation Findings (`data/processed/data_quality_report.csv`)
| Issue | Before | After | Resolution |
|---|---:|---:|---|
| Duplicate `Record_ID` rows | 3,682 | 0 | Retained latest `Load_Timestamp` (`248,248 → 244,566` rows) |
| `Date` vs `Year/Month` mismatches | 246 | 0 | Overwrote `Year/Month` from authoritative `Date` |
| `2062-MM` date typos | 30 | 0 | Verified `Year=2026` & `Load_Timestamp` year `2026`; corrected `2062 → 2026` |
| `SKU_ID` / `Region` label variants | 3,683 / 5,912 | 0 / 0 | Normalized to `XXX-NNN`, 6 canonical regions, 4 channels, 12 customers |
| Missing `Region` | 952 | 9 | Recovered deterministically via MEA accounts & missing SKU-month slots; 9 ambiguous flagged |
| Missing `Units_Sold` | 3,362 | 382 | Recovered `2,545` via `round(Revenue/Price)`, `400` zero-orders, `217` `'-'`; preserved `382` LatAm Mar–May 2023 ERP migration (`EV-033`) as `NaN` |
| Negative `Units_Sold` | 497 (491 dedup) | 0 | Verified as sign-entry errors vs `inventory_stockouts.csv`; converted to positive magnitude |
| Price/Unit/Revenue scale errors | 1,703 | 312 | Fixed `100x` cents prices (`614`), H2-2021 India 10-pack invoicing (`385`), `10x/100x` unit errors (`369`), `10x` revenue (`425`); preserved `312` minor invoice variances |
| Macro duplicates / scale / nulls | 1 dup / 2 scale / 5 null | 0 | Averaged duplicate `2022-06`, scaled 2019 `Auto_Production_YoY_Pct` (`×100`) & `2023-05` PMI (`4.79 → 47.9`), interpolated 5 gaps |
| Master data contradiction | 1 (`PMP-004`) | 0 | Corrected `PMP-004` `Business_Unit` to `Advanced Manufacturing`; aligned `BSS-018` effective `Launch_Date` (`2025-02`) |

### Stockout Correction (`src/stockout_correction.py`)
- Verified `Requested_Units + Carried_In_Units == Shipped_Units + Backordered_Units + Lost_Units` across all `5,830` stockout rows (`0` accounting mismatches).
- Used `Requested_Units` for verified shortages (`4,960` positive-demand rows + `825` zero-request rows), set `Unconstrained_Demand = 0` on `45` backorder-only shipment months (`Requested=0, Carried_In>0`), recovered missing train rows evidenced by stockouts, and applied a capped monthly fill-rate adjustment to `842` depressed unrecorded `Electrical Assemblies` rows during `EV-019` (`2021-03..2022-09`).
- Total unconstrained demand recovered: **11,825,554 units** vs **11,723,514 cleaned shipped units** (**+102,040 uplift**).

### Anomaly Register (`data/processed/anomaly_register.csv`)
Separates cleaning errors from genuine business phenomena: `397` reconciled demand spikes (including `2022-11` forward buying ahead of `EV-030`/`EV-031` 9% price hike), `109` structural demand breaks, `103` real-event spikes, `30` ordering-cycle shifts, and `23` customer account switches.

---

## 4. Feature Engineering (`src/feature_engineering.py`)

Constructs a dense `3,093 × 113` `(SKU-Region × Month)` causal `DemandPanel` generating **132 strictly leak-free features** (verified via automated perturbation testing in `tests/test_feature_engineering.py`):
- **Calendar:** Year, Month, Quarter, cyclical `sin/cos`, `time_idx`, January/Q4 indicators.
- **Lags & Rolling (strictly `<= t - 1`):** Lags `1, 2, 3, 4, 6, 12, 18, 24`; rolling means/stds/medians (`3, 6, 12, 24`); EWM (`3, 6`); same-calendar-month average (`seasonal_same_month_avg`); YoY & 3-vs-12 trend ratios.
- **Ordering-Cycle & Intermittency:** `months_since_last_order`, `last_nonzero_demand`, `nonzero_roll_mean_6/12`, `est_order_interval` (`ADI`), `cycle_phase_ratio`, `cycle_due_flag`, `cv2_hist`, Syntetos-Boylan `intermittency_code`, and causal `expected_sba_level`.
- **Business & Lifecycle:** Standardized categoricals, `sku_age_months`, `months_until_eol`, `customer_switched_6m`, `sku_ref_price`, `price_yoy_pct`, and `Replaces_SKU` predecessor lags (`pred_lag_1/2/3/12`, `pred_roll_mean_3/12`, `pred_expected_ramp`).
- **Macro & Events:** All 8 economic indicators at lags `0, 1, 2, 3, 6` + 3-month deltas, `EV_Adoption_Index × Powertrain` interactions, and scoped calendar event flags (`Price Change`, `Announcement`, `Holiday`, `Disruption`, `Supply Constraint`, `Customer Event`, `Logistics`, `Market Entry`, `EV-052` permanent capacity expansion).

---

## 5. Modeling, Rolling-Origin Backtesting & Results

Evaluated **10 models** across **two chronological 19-month recursive rolling-origin folds** (`Fold 1: 2023-10..2025-04`, `Fold 2: 2025-04..2026-10`; `113,953` out-of-sample predictions total):

| Model | MAE | RMSE | WAPE (%) | Bias (%) | Notes |
|---|---:|---:|---:|---:|---|
| **`Hurdle_Cycle_LGBM`** | **14.39** | 26.26 | **30.47%** | **-1.66%** | **Selected production model**: two-stage `LGBMClassifier` + conditional `LGBMRegressor` preserving exact ordering cycles across 19 recursive steps |
| `Regime_Horizon_Ensemble` | 14.40 | **26.12** | 30.50% | -4.15% | Horizon-weighted Smooth/Erratic + Hurdle/Seasonal sparse blend |
| `LightGBM_LongHorizon` | 16.13 | 29.99 | 34.16% | -7.29% | Horizon-invariant LightGBM (drops short lags prone to recursive drift) |
| `Historical_Seasonal_Avg` | 16.56 | 29.84 | 35.07% | -6.48% | Baseline: same-calendar-month historical mean |
| `Seasonal_Naive` | 18.11 | 33.03 | 38.36% | -2.35% | Baseline: 12-month lag |
| `LightGBM` (standard) | 18.18 | 33.56 | 38.51% | -4.37% | Global recursive LightGBM (corrupted cycle zero-state on intermittent SKUs) |
| `XGBoost` (standard) | 18.33 | 34.38 | 38.82% | -6.95% | Global recursive XGBoost |
| `SBA` | 24.03 | 41.30 | 50.89% | -12.74% | Syntetos-Boylan Approximation |
| `Croston` | 24.08 | 41.05 | 51.01% | -3.05% | Classical Croston intermittent estimator |
| `Moving_Average` | 24.31 | 41.45 | 51.48% | -1.64% | Baseline: 6-month recursive moving average |

**Why `Hurdle_Cycle_LGBM` wins across every regime and horizon:**
Standard recursive regressors emit small non-zero fractions during off-cycle months, corrupting `months_since_last_order` and `est_order_interval` after step 2 (`61.5%` WAPE on `Intermittent` series). `Hurdle_Cycle_LGBM` gates off-cycle months cleanly to `0` (`29.27%` WAPE on `Intermittent`, `34.34%` on `Lumpy`, `30.57%` on `Smooth`), outperforming baselines across every bucket (`1–3m: 26.45%`, `4–6m: 28.91%`, `7–12m: 30.95%`, `13–19m: 32.27%`).

---

## 6. Installation & Execution

### Setup
```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

### Run Full Pipeline
```powershell
.\.venv\Scripts\python.exe main.py --stage all
```
Individual stages supported: `profile`, `clean`, `eda`, `features`, `train`, `forecast`, `validate`.

### Run Automated Tests
```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
```

### Launch Streamlit Control Tower
```powershell
.\.venv\Scripts\streamlit.exe run dashboard/app.py
```

### Deploy on Streamlit Community Cloud
1. Push repository to GitHub (`deepmajumdar2516/MKS-Demand-Intelligence`, branch `main`).
2. In [Streamlit Community Cloud](https://share.streamlit.io/), click **Create app** and configure:
   - **Repository:** `deepmajumdar2516/MKS-Demand-Intelligence`
   - **Branch:** `main`
   - **Main file path:** `dashboard/app.py`
3. Streamlit Cloud automatically installs `requirements.txt` and applies `.streamlit/config.toml`. All precomputed forecasts, diagnostics, and trained `models/*.joblib` artifacts load relative to the repository root via `pathlib.Path`.

---

## 7. Final Submission & Validation

- **Primary Deliverable:** `outputs/forecasts/final_submission.csv`
- **Rows:** `58,219` (100% aligned with `data/raw/test.csv` order and keys)
- **Columns:** `Date, SKU_ID, Region, Units_Sold_Forecast`
- **Total 19-Month Forecast:** `2,856,534` units (`min=0`, `max=599`, `0` nulls, `0` pre-launch violations, `0` post-EOL violations, exact hierarchical additivity across SKU, Family, Region, and Total).

---

## 8. Limitations & Assumptions

1. **Incomplete Stockout Coverage:** Unrecorded shortages outside `Electrical Assemblies` during `EV-019` cannot be directly observed from `inventory_stockouts.csv` and are modeled conservatively without aggressive unverified uplifts.
2. **LatAm ERP Migration Gap (`2023-03..2023-05`):** The `382` unmigrated records with missing `Units_Sold` and `Revenue_USD` are preserved as `NaN` rather than fabricated, reducing direct target supervision in those three regional months.
3. **Macro Forecast Conditioning:** Future predictions (`2026-11..2028-05`) treat `macro_indicators.csv` future trajectories as known consensus inputs; planners should use the Control Tower's **What-If Scenario Simulator** to stress-test PMI, Auto Production, and EV Adoption shocks.
4. **Cold-Start Successors:** `PMP-020`, `PTC-029`, and `THM-012` rely on predecessor (`Replaces_SKU`) demand continuity and the empirical 3-month transition ramp observed across the 6 historical replacements.
