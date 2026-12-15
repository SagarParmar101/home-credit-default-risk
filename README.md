# Credit Default Risk: from raw relational data to a lending decision

> **Live demo:** https://home-credit-risk-sagar.streamlit.app/ (policy simulator, risk bands, applicant scorer with explanations). Run locally: `streamlit run app/streamlit_app.py`

End-to-end analytics and ML project on the real, anonymised **Home Credit Default Risk** dataset (307k loan applications, 8 relational tables, 50M+ rows). Covers DuckDB SQL feature engineering, statistical EDA, a calibrated and explainable LightGBM model, and a sensitive-feature audit.

**Headline results**
- Hold-out **ROC-AUC 0.775** (Gini 0.55, KS 0.42, PR-AUC 0.26 vs 0.08 baseline), consistent with 5-fold CV (`0.776 ± 0.004`).
- The **SQL feature layer** built from six behavioural tables improved CV ROC-AUC by **+0.0103** (positive in all 5 folds) and PR-AUC by **+5% relative** over application data alone.
- **Sensitive-feature decision:** Dropped `CODE_GENDER` from the final model after CV showed a negligible cost (`-0.0009` ROC-AUC).
- **Well calibrated** (Brier 0.067), producing probabilities ready for expected-loss decisions, explained with SHAP and audited across gender and age groups.
- **Independently validated:** a Kaggle late submission (same spec refit on all labelled rows) scored **private ROC-AUC 0.7758 / public 0.7787**, consistent with the hold-out (0.7749) and CV (0.7760).

## Business question
A lender wants to approve more creditworthy applicants without raising defaults. Which applicants are risky, why, and where should the approval line sit?

## Data
Kaggle competition: *Home Credit Default Risk* (application tables plus bureau, bureau balance, previous applications, instalments, POS cash, and credit card histories). **The data is not included in this repo**; download it from Kaggle under the competition rules.

## Approach
1. **Audit** (`notebooks/01_data_audit.ipynb`): primary keys, orphans, placeholder values (`DAYS_EMPLOYED = 365243`), missingness, and data dictionary review.
2. **Feature layer** (`src/01_build_features.py`): DuckDB SQL aggregating 6 history tables to one row per applicant, with row-count assertions to prevent join explosions.
3. **Statistical EDA** (`notebooks/02_eda_stats.ipynb`): segment default rates with Wilson 95% confidence intervals and effect sizes (Cramér's V, Mann-Whitney) instead of raw p-values.
4. **Modelling** (`notebooks/03_modelling.ipynb`): logistic regression baseline, LightGBM with and without SQL features, sensitive-feature ablation (`CODE_GENDER`), hold-out evaluation, calibration, SHAP, and group performance-parity checks.
5. **Business layer** (`notebooks/04_business_layer.ipynb`): expected-profit approval cutoff, margin/LGD sensitivity grid, five monotonic risk bands, cutoff fairness audit, and aggregated CSV exports (`reports/dashboard_data/`) for Power BI and Streamlit.

## Key findings
- External credit scores are the strongest separators: default falls roughly four- to five-fold from the lowest to the highest score quintile.
- Repayment history matters: applicants who paid 30%+ of past instalments late default at ~13.4% against ~6.8% for never-late borrowers.
- Applicants with no bureau history default more often (10.1% vs 7.7%).
- Age shows a strong marginal pattern in EDA, but drops out of the SHAP top 20 once credit and behavioural variables enter the model.

![SHAP summary](figures/shap_summary.png)

## Results
| Model | ROC-AUC | PR-AUC | KS |
|---|---|---|---|
| Logistic regression (all features) | 0.7625 ± 0.0032 | 0.249 | 0.391 |
| LightGBM (application only) | 0.7666 ± 0.0033 | 0.254 | 0.397 |
| LightGBM (+ SQL features) | 0.7769 ± 0.0029 | 0.268 | 0.415 |
| LightGBM (+ SQL, excl. `CODE_GENDER`) | 0.7760 ± 0.0039 | 0.267 | — |
| **Final model, hold-out (excl. `CODE_GENDER`)** | **0.7749** (95% CI 0.7683–0.7813) | **0.262** | **0.416** |
| Kaggle late submission (refit on all labelled data) | 0.7758 private / 0.7787 public | — | — |

Full hold-out metrics, calibration, fairness tables, and limitations: [`reports/model_report.md`](reports/model_report.md).

## Business layer
- **Approval policy (illustrative 10% margin, 60% LGD):** Optimal PD cutoff of **`0.14`** approves **84.1%** of applicants, cutting approved default rate from **8.07% to 5.04%** (**47.5%** of defaults avoided, **13.1%** of good customers rejected) for a **+0.89%** profit gain as a share of credit requested vs. approving everyone.
- **Risk banding & assumption-free trade-off:** Five monotonic bands separate default risk nearly **15×** (Band A `<3%`: **1.70%** observed default vs. Band E `15%+`: **25.17%**). Without profit assumptions, approving the safest **90%** avoids **35.3%** of defaults while rejecting only **7.8%** of good customers.
- **Cutoff fairness (`PD < 0.14`):** Approval-rate ratio (lowest/highest) is **0.920** across gender (good customers approved: 88.8% F vs. 83.2% M) and **0.757** across age bands (76.0% for 20–30 vs. 95.8% for 60–70), highlighting the need for governance review and thin-file alternatives.

![Approval threshold trade-off](figures/threshold_tradeoff.png)

Full policy analysis, sensitivity grid, risk bands, and limitations: [`reports/business_layer.md`](reports/business_layer.md).

## Power BI dashboard
Three-page interactive dashboard built on aggregated outputs (no applicant-level data). File: `powerbi/credit_risk_dashboard.pbix`.

![Dashboard walkthrough](figures/powerbi_demo.gif)

| Portfolio overview | Policy simulator |
|---|---|
| ![Overview](figures/powerbi_1_overview.png) | ![Policy simulator](figures/powerbi_3_policy.png) |

## Repo structure
```text
├── app/         streamlit_app.py, requirements.txt
├── notebooks/   01_data_audit, 02_eda_stats, 03_modelling, 04_business_layer
├── src/         00_to_parquet.py, 01_build_features.py, 02_make_submission.py, 03_make_reference_profile.py, prep.py
├── reports/     data_audit.md, eda_findings.md, model_report.md, business_layer.md, dashboard_data/
├── figures/     charts used in the reports
├── powerbi/     credit_risk_dashboard.pbix, credit_theme.json
├── models/      trained model (joblib) and reference_profile.json
└── data/        raw and processed data (git-ignored)
```

## Reproduce
```text
git clone https://github.com/SagarParmar101/home-credit-default-risk.git && cd home-credit-default-risk
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
kaggle competitions download -c home-credit-default-risk -p data/raw
python src/00_to_parquet.py
python src/01_build_features.py
```

Then run the notebooks in order (with the working directory set to `notebooks/`). Python 3.10+.

## Limitations
No time-based split (dates are relative), approved-applicants-only labels, untuned hyperparameters, anonymised features, illustrative profit/LGD assumptions, and a single lender. Cutoff fairness was audited across gender and age (see [`reports/business_layer.md`](reports/business_layer.md)), though proxy effects remain untested.

## Tech stack
Python, DuckDB, pandas, scikit-learn, LightGBM, SHAP, statsmodels, matplotlib, Streamlit, Power BI