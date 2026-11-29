# Initial Data Profiling Report (Stage 1)

## 1. File Inventory & Dimensions
| Dataset | File | Rows | Columns | Exact Dup Rows | Missing Cells | Size (KB) |
|---|---|---:|---:|---:|---:|---:|
| train | train.csv | 248,248 | 15 | 2,946 | 6,945 | 47690.1 |
| test | test.csv | 58,219 | 10 | 0 | 0 | 8417.4 |
| sku_master | sku_master.csv | 601 | 10 | 0 | 1,184 | 74.5 |
| macro_indicators | macro_indicators.csv | 114 | 11 | 0 | 5 | 6.6 |
| events_calendar | events_calendar.csv | 68 | 7 | 0 | 1 | 6.3 |
| inventory_stockouts | inventory_stockouts.csv | 5,830 | 11 | 0 | 0 | 409.9 |
| sample_submission | sample_submission.csv | 5 | 4 | 0 | 0 | 0.2 |

## 2. Key Quality Findings in `train.csv`
- Duplicate `Record_ID` rows: **3,682**
- Raw `(Date, SKU_ID, Region)` duplicates: **3,687**
- Normalized `(Period, SKU_ID, Region)` duplicates: **3,688**
- Date patterns: `{'YYYY-MM': 238281, 'MON-YYYY': 3348, 'YYYY/MM': 1703, 'YYYY-MM-DD': 1672, 'OTHER:01-2022': 30, 'OTHER:05/2025': 30, 'OTHER:04-2023': 28, 'OTHER:10-2023': 28, 'OTHER:01-2024': 26, 'OTHER:06-2021': 25, 'OTHER:08-2023': 25, 'OTHER:02-2025': 25, 'OTHER:08/2025': 25, 'OTHER:10/2022': 24, 'OTHER:01/2023': 24, 'OTHER:11/2023': 24, 'OTHER:08-2024': 24, 'OTHER:07/2025': 24, 'OTHER:01/2026': 24, 'OTHER:05/2026': 24, 'OTHER:11-2022': 23, 'OTHER:12/2023': 23, 'OTHER:01/2024': 23, 'OTHER:03-2024': 23, 'OTHER:06/2025': 23, 'OTHER:09-2025': 23, 'OTHER:12/2025': 23, 'OTHER:01-2026': 23, 'OTHER:04-2026': 23, 'OTHER:06-2020': 22, 'OTHER:11-2023': 22, 'OTHER:07/2026': 22, 'OTHER:08-2026': 22, 'OTHER:09/2026': 22, 'OTHER:12/2022': 21, 'OTHER:05/2023': 21, 'OTHER:05-2023': 21, 'OTHER:08/2023': 21, 'OTHER:02/2024': 21, 'OTHER:09/2024': 21, 'OTHER:10-2024': 21, 'OTHER:11/2025': 21, 'OTHER:12-2025': 21, 'OTHER:06-2026': 21, 'OTHER:10-2026': 21, 'OTHER:04/2020': 20, 'OTHER:12/2020': 20, 'OTHER:03/2021': 20, 'OTHER:04/2022': 20, 'OTHER:01-2023': 20, 'OTHER:07-2023': 20, 'OTHER:04-2024': 20, 'OTHER:10/2024': 20, 'OTHER:04-2025': 20, 'OTHER:02-2026': 20, 'OTHER:06/2026': 20, 'OTHER:07-2019': 19, 'OTHER:09-2020': 19, 'OTHER:03-2022': 19, 'OTHER:06-2022': 19, 'OTHER:07/2022': 19, 'OTHER:07-2022': 19, 'OTHER:09-2022': 19, 'OTHER:03-2023': 19, 'OTHER:05/2024': 19, 'OTHER:11/2024': 19, 'OTHER:11-2024': 19, 'OTHER:01-2025': 19, 'OTHER:01/2025': 19, 'OTHER:05-2025': 19, 'OTHER:08-2025': 19, 'OTHER:10/2025': 19, 'OTHER:10-2025': 19, 'OTHER:04/2026': 19, 'OTHER:10/2026': 19, 'OTHER:12-2019': 18, 'OTHER:01/2020': 18, 'OTHER:02/2020': 18, 'OTHER:08-2020': 18, 'OTHER:09/2020': 18, 'OTHER:05-2021': 18, 'OTHER:09-2021': 18, 'OTHER:10-2021': 18, 'OTHER:05-2022': 18, 'OTHER:03/2023': 18, 'OTHER:06/2023': 18, 'OTHER:07/2023': 18, 'OTHER:09-2023': 18, 'OTHER:12-2023': 18, 'OTHER:02/2025': 18, 'OTHER:03/2025': 18, 'OTHER:03/2026': 18, 'OTHER:09-2019': 17, 'OTHER:12/2019': 17, 'OTHER:02/2021': 17, 'OTHER:04/2021': 17, 'OTHER:12-2021': 17, 'OTHER:04-2022': 17, 'OTHER:12-2022': 17, 'OTHER:10/2023': 17, 'OTHER:03/2024': 17, 'OTHER:06/2024': 17, 'OTHER:06-2024': 17, 'OTHER:07/2024': 17, 'OTHER:08/2024': 17, 'OTHER:09-2024': 17, 'OTHER:03-2025': 17, 'OTHER:07-2025': 17, 'OTHER:09/2025': 17, 'OTHER:05-2026': 17, 'OTHER:09-2026': 17, 'OTHER:04-2019': 16, 'OTHER:08/2019': 16, 'OTHER:05/2020': 16, 'OTHER:05-2020': 16, 'OTHER:06/2020': 16, 'OTHER:08/2020': 16, 'OTHER:11/2020': 16, 'OTHER:07/2021': 16, 'OTHER:03/2022': 16, 'OTHER:08/2022': 16, 'OTHER:11/2022': 16, 'OTHER:02-2023': 16, 'OTHER:04/2023': 16, 'OTHER:06-2025': 16, 'OTHER:03-2026': 16, 'OTHER:10/2019': 15, 'OTHER:07-2020': 15, 'OTHER:12-2020': 15, 'OTHER:11-2021': 15, 'OTHER:02-2022': 15, 'OTHER:06/2022': 15, 'OTHER:09/2022': 15, 'OTHER:10-2022': 15, 'OTHER:02/2023': 15, 'OTHER:05-2024': 15, 'OTHER:04/2025': 15, 'OTHER:06/2019': 14, 'OTHER:09/2019': 14, 'OTHER:10-2019': 14, 'OTHER:03-2020': 14, 'OTHER:10/2020': 14, 'OTHER:05/2021': 14, 'OTHER:08/2021': 14, 'OTHER:09/2021': 14, 'OTHER:01/2022': 14, 'OTHER:06-2023': 14, 'OTHER:04/2024': 14, 'OTHER:07-2024': 14, 'OTHER:11-2025': 14, 'OTHER:02/2026': 14, 'OTHER:08/2026': 14, 'OTHER:01/2019': 13, 'OTHER:03/2019': 13, 'OTHER:05/2019': 13, 'OTHER:07/2019': 13, 'OTHER:11-2019': 13, 'OTHER:01-2020': 13, 'OTHER:02-2020': 13, 'OTHER:07/2020': 13, 'OTHER:10-2020': 13, 'OTHER:01/2021': 13, 'OTHER:04-2021': 13, 'OTHER:06/2021': 13, 'OTHER:10/2021': 13, 'OTHER:05/2022': 13, 'OTHER:08-2022': 13, 'OTHER:09/2023': 13, 'OTHER:02-2024': 13, 'OTHER:08-2019': 12, 'OTHER:11/2019': 12, 'OTHER:11-2020': 12, 'OTHER:02-2021': 12, 'OTHER:12/2021': 12, 'OTHER:12/2024': 12, 'OTHER:07-2026': 12, 'OTHER:02/2019': 11, 'OTHER:04/2019': 11, 'OTHER:05-2019': 11, 'OTHER:04-2020': 11, 'OTHER:03-2021': 11, 'OTHER:07-2021': 11, 'OTHER:02/2022': 11, 'OTHER:12-2024': 11, 'OTHER:03/2020': 10, 'OTHER:01-2021': 10, 'OTHER:11/2021': 10, 'OTHER:01-2019': 9, 'OTHER:06-2019': 8, 'OTHER:02-2019': 7, 'OTHER:03-2019': 7, 'OTHER:08-2021': 7}` (unparseable: 0)
- `Year` mismatch vs `Date`: **30** | `Month` mismatch vs `Date`: **246**
- Non-numeric strings -> Units: 262, Price: 0, Revenue: 0
- `Units_Sold == 0`: **35,805** | `Units_Sold < 0`: **497** | Fractional: **0**
- `Unit_Price_USD <= 0`: **36,777** | `Revenue_USD < 0`: **497**
- Revenue reconciliation (`|Revenue - Units * Price| > 0.05`): **1,703** (>5% rel diff: **1,513**)

## 3. Macro, Stockouts & Cross-Table Relationships
- `macro_indicators.csv`: 114 rows, range `2019-01` -> `2028-05`, duplicate dates: 1
- `inventory_stockouts.csv`: 5,830 rows, range `2019-01` -> `2026-10`, balance mismatches: 0, keys in train: 5,693 / 5,830
- `sku_master.csv`: 601 rows (601 unique SKUs); test cold-start SKUs not in train: 3
- `test.csv`: 58,219 rows (`2026-11` -> `2028-05`, 19 months), new `(SKU, Region)` pairs not in train: 10
- Lifecycle violations in train: before launch=16 (pos units=15), after EOL=0 (pos units=0)
- Lifecycle violations in test: before launch=0, after EOL=156