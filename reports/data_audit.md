## Data Audit Findings & Handling Plan

- **Target Class Imbalance:** `application_train` has 307,511 rows: 282,686 non-defaults (`TARGET = 0`, 91.93%) and 24,825 defaults (`TARGET = 1`, 8.07%).
  - **Plan:** Use stratified train/validation splits, evaluate with ROC-AUC and PR-AUC (never raw accuracy), and handle imbalance via class weights (`scale_pos_weight` / `is_unbalance`) or probability calibration.
- **Primary Key & Referential Integrity:** `SK_ID_CURR` is 100% unique in `application_train` (307,511 total / 307,511 unique), and `bureau` has 0 orphan `SK_ID_CURR` keys missing from train/test.
  - **Plan:** Safe to aggregate secondary tables to one row per `SK_ID_CURR` and left-join onto the application tables, guarded by row-count assertions.
- **Employment Placeholder (`365243`) & `ORGANIZATION_TYPE = 'XNA'`:** Exactly 55,374 rows (~18.0%) have `DAYS_EMPLOYED = 365243`, matching the exact 55,374 rows where `ORGANIZATION_TYPE = 'XNA'` (primarily pensioners/unemployed applicants).
  - **Plan:** Create a binary indicator flag (`DAYS_EMPLOYED_FLAG`) for `365243`, replace `365243` with `NaN` so it does not skew numeric statistics, and retain `'XNA'` as a valid category.
- **Rare `CODE_GENDER` Value:** `CODE_GENDER` has 202,448 `F`, 105,059 `M`, and only 4 `XNA` rows.
  - **Plan:** Treat `XNA` as missing (`NaN`) or keep as a rare category depending on the model; avoid drawing segment conclusions from 4 rows.
- **Heavy Missing Values (55%–70%):** Highest missingness is concentrated in building/housing attributes (`COMMONAREA_*` at 69.9%, `NONLIVINGAPARTMENTS_*` at 69.4%, `LIVINGAPARTMENTS_*` and `FONDKAPREMONT_MODE` at 68.4%, `FLOORSMIN_*` at 67.8%, `YEARS_BUILD_*` at 66.5%, `LANDAREA_*` at 59.4%, `BASEMENTAREA_*` at 58.5%, `NONLIVINGAREA_MODE` at 55.2%), `OWN_CAR_AGE` (66.0%, missing mostly for non-car owners), and `EXT_SOURCE_1` (56.4%).
  - **Plan:** Do not blindly drop high-missing columns—missingness itself carries signal (e.g., `OWN_CAR_AGE` or `EXT_SOURCE_1`). Rely on LightGBM's native missing-value handling and add explicit missingness flags where informative.
- **Relative Time Columns:** Per the data dictionary, `DAYS_BIRTH`, `DAYS_EMPLOYED`, `DAYS_REGISTRATION`, and `DAYS_ID_PUBLISH` are stored as negative day counts relative to the application date.
  - **Plan:** Convert `DAYS_BIRTH` into positive age in years (`-DAYS_BIRTH / 365`) for EDA and reporting.