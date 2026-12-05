# Model Report: Home Credit Default Risk

## 1. Setup
- **Task:** predict loan default (`TARGET = 1`, 8.07% of 307,511 labelled applications).
- **Features:** 156 candidate features in CV comparison—130 from the application table (including engineered ratios and external-score aggregates such as `EXT_MEAN`, `CREDIT_TERM`) and 26 from the SQL feature layer built over the six behavioural tables (bureau, bureau balance, previous applications, instalments, credit card, POS cash). The final production model uses **155 features** after excluding `CODE_GENDER` based on the CV sensitivity check (Section 6).
- **Evaluation design:** a stratified 80/20 split. The 20% hold-out (61,503 rows, 8.07% default rate) was kept untouched during CV and scored once for the final feature spec. All model comparisons and the decision to drop `CODE_GENDER` were made using 5-fold stratified cross-validation on the remaining 80% with fixed seed `42`.
- **Metrics:** ROC-AUC (and Gini = 2·AUC − 1), PR-AUC, KS, and the Brier score for calibration. Raw accuracy is not used: a model that approves everyone is 91.9% "accurate".
- **LightGBM:** unweighted, learning rate 0.05, 31 leaves, early stopping on each validation fold, `372` trees in the final model. Class weights were deliberately not used because they distort predicted probabilities, which the Step 6 expected-loss layer relies on.

## 2. Results
| Model | CV ROC-AUC (mean ± sd) | Gini | PR-AUC | KS |
|---|---|---|---|---|
| Logistic regression (all features) | 0.7625 ± 0.0032 | 0.525 | 0.249 | 0.391 |
| LightGBM (application features only) | 0.7666 ± 0.0033 | 0.533 | 0.254 | 0.397 |
| LightGBM (+ SQL features) | 0.7769 ± 0.0029 | 0.554 | 0.268 | 0.415 |
| LightGBM (+ SQL, excl. `CODE_GENDER`) | 0.7760 ± 0.0039 | — | 0.267 | — |
| **Final model, hold-out (excl. `CODE_GENDER`)** | **0.7749** (95% CI `[0.7683, 0.7813]`) | **0.550** | **0.262** | **0.416** |
A Kaggle late submission of the same specification refit on all labelled rows scored 0.7758 (private) and 0.7787 (public).

Gini, PR-AUC, and KS for the CV models are computed on pooled out-of-fold predictions. The final hold-out ROC-AUC (0.7749) agrees with the CV result (0.7760 ± 0.0039) within ~0.001, well inside fold-to-fold variation, showing no sign of overfitting to the development data. A PR-AUC of 0.262 compares against a random-ranking baseline of 0.081, about 3.2× lift.

## 3. Does the SQL feature layer add value?
Adding the 26 SQL features to the same LightGBM model raised CV ROC-AUC from 0.7666 to 0.7769 (+0.0103), PR-AUC from 0.254 to 0.268 (+5% relative), and KS from 0.397 to 0.415. The gain was positive in **all 5 folds** (per-fold gains: `+0.0112, +0.0096, +0.0089, +0.0106, +0.0112`; mean `+0.0103 ± 0.0009`). It is real, but modest: most of the predictive signal is already in the application table, chiefly the external credit scores. Six of the 20 most important SHAP features in the final model come from the SQL layer (`cc_util_avg`, `inst_late_share`, `pos_n`, `bureau_debt_sum`, `prev_refused_share`, `bureau_avg_days_credit`).

Like-for-like, LightGBM beats logistic regression on all features by +0.0143 ROC-AUC (0.7768 vs 0.7625), so the model class and the SQL feature layer each contributed to the gain over the baseline.

## 4. What drives the model (SHAP)
![SHAP summary](../figures/shap_summary.png)

| # | Feature | Mean \|SHAP\| | Origin | Consistent with EDA? |
|---|---|---|---|---|
| 1 | `EXT_MEAN` | 0.3996 | engineered (mean of external scores) | Yes: external scores were the strongest EDA signal |
| 2 | `CREDIT_TERM` | 0.1337 | engineered (annuity / credit) | New |
| 3 | `AMT_GOODS_PRICE` | 0.0951 | original | New |
| 4 | `NAME_EDUCATION_TYPE` | 0.0821 | original | Yes: education finding |
| 5 | `cc_util_avg` | 0.0820 | SQL layer | Yes: #4 numeric feature in EDA |
| 6 | `ORGANIZATION_TYPE` | 0.0813 | original | Yes: #2 categorical in EDA |
| 7 | `inst_late_share` | 0.0799 | SQL layer | Yes: late-payment finding |
| 8 | `AMT_ANNUITY` | 0.0771 | original | New |
| 9 | `EXT_SOURCE_1` | 0.0767 | original | Yes: external scores finding |
| 10 | `OCCUPATION_TYPE` | 0.0765 | original | Yes: #1 categorical in EDA |

- **Agreement:** higher external scores lower risk, while higher credit-card utilisation (`cc_util_avg`), a higher share of late instalments (`inst_late_share`), and prior refusals (`prev_refused_share`) raise risk—matching the EDA.
- **Disagreement:** `AGE` ranked highly in the univariate EDA but does not appear in the SHAP top 20 (while `DAYS_EMPLOYED` enters at #15). Age's marginal association with default is largely carried by other variables once they enter the model, supporting age as a monitoring variable rather than an underwriting lever.
- **Caveat:** SHAP colours for categorical features (`NAME_EDUCATION_TYPE`, `ORGANIZATION_TYPE`, `OCCUPATION_TYPE`) reflect arbitrary category codes rather than a numeric order, so only the horizontal spread is interpretable.

## 5. Calibration
![Calibration](../figures/calibration.png)

Predicted probabilities track observed default rates closely across deciles (from about 1% up to ~29%), with minor under-prediction of roughly 0.5 percentage points around the 10–15% range and slight over-prediction at the top decile. The hold-out Brier score is **0.0669**, against 0.0742 for always predicting the base rate—a skill improvement of about 10%. Because probabilities are well calibrated out of the box, they can feed Step 6 expected-loss calculations directly without post-hoc recalibration.

## 6. Performance across groups and sensitive features
| Group | n | Actual default % | Predicted % | AUC |
|---|---|---|---|---|
| Female | 40,529 | 6.99 | 7.28 | 0.773 |
| Male | 20,973 | 10.17 | 9.34 | 0.769 |
| Age 20–30 | 9,034 | 11.39 | 11.41 | 0.753 |
| Age 30–40 | 16,361 | 9.68 | 9.34 | 0.771 |
| Age 40–50 | 15,320 | 7.52 | 7.60 | 0.780 |
| Age 50–60 | 13,633 | 6.15 | 6.19 | 0.760 |
| Age 60–70 | 7,154 | 5.07 | 4.81 | 0.755 |

(4 applicants with `CODE_GENDER = XNA` excluded.)

- Across age bands, calibration stays within roughly 0.3 percentage points and AUC holds steady across middle-aged borrowers while dipping slightly at the extremes (0.753–0.755).
- Removing `CODE_GENDER` narrowed the predicted-risk gap between women and men while keeping ranking quality almost unchanged (AUC 0.773 vs 0.769), but group calibration worsened slightly: men are now under-predicted by about 0.8 pp (9.34% predicted vs 10.17% actual, compared with ~0.3 pp before), and women are over-predicted by about 0.3 pp (7.28% predicted vs 6.99% actual, compared with ~0.04 pp before).
- This is a performance-parity check, **not proof of fairness**. Group-level calibration says nothing about whether it is appropriate to use a feature.
- In the initial all-features model, `CODE_GENDER` ranked #5 in SHAP importance. Removing `CODE_GENDER` changed 5-fold CV ROC-AUC from `0.7769 ± 0.0029` to **`0.7760 ± 0.0039`** (a cost of only **0.0009 ROC-AUC**; PR-AUC `0.2675` to `0.2672`). Removing gender and age features together (`CODE_GENDER`, `AGE`, `DAYS_BIRTH`, `EMPLOYED_AGE`) gave **`0.7742 ± 0.0034`** (PR-AUC `0.2637`).
- **Decision:** Because the CV cost was negligible (well below 0.003 AUC), **the final model excludes `CODE_GENDER`** and was re-scored once on the hold-out set. Dropping gender does not eliminate proxy variables (such as `OCCUPATION_TYPE` or `ORGANIZATION_TYPE`), which were not tested for indirect leakage.

## 7. Limitations
- **No time dimension.** All dates are relative to the application date, so a time-based (out-of-time) split was impossible. A random stratified split can be optimistic compared with deployment under population drift.
- **Selection bias.** Only approved applicants have repayment outcomes. Performance on applicants who would have been rejected is unknown (the reject-inference problem), and some EDA patterns, such as the inverted-U in credit-to-income ratio, may reflect approval screening.
- **Untuned hyperparameters.** The model uses sensible defaults rather than a leaderboard tuning or ensembling attempt; competition-winning solutions scored higher.
- **Anonymised features.** The external scores (`EXT_SOURCE_1/2/3`) are opaque, so the strongest drivers cannot be audited for data quality or bias.
- **One lender, one period.** The only external check is a Kaggle late submission (private ROC-AUC 0.7758, public 0.7787), which agrees with the hold-out. It does not test out-of-time or out-of-lender generalisation.
- **Early stopping on validation folds** makes CV slightly optimistic. The untouched hold-out provides the clean estimate, and it agrees.
- **Fairness scope.** Model-stage auditing covered performance parity across gender and age; cutoff-level approval and equal-opportunity gaps at `PD < 0.14` are audited in `reports/business_layer.md`, though indirect proxy effects remain untested.

## 8. Next steps
Cost-based approval threshold and risk bands (expected loss), a Power BI dashboard built on aggregated tables, an interactive Streamlit scoring app with SHAP explanations, and a late Kaggle submission as external validation.