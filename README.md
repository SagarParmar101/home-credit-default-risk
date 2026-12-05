# Credit Default Risk: from raw relational data to a lending decision

End-to-end analytics and ML project on the real, anonymised **Home Credit Default Risk** dataset (307k loan applications, 8 relational tables, 50M+ rows). Covers DuckDB SQL feature engineering, statistical EDA, a calibrated and explainable LightGBM model, and a sensitive-feature audit.

**Headline results**
- Hold-out **ROC-AUC 0.775** (Gini 0.55, KS 0.42, PR-AUC 0.26 vs 0.08 baseline), consistent with 5-fold CV (`0.776 ± 0.004`).
- The **SQL feature layer** built from six behavioural tables improved CV ROC-AUC by **+0.0103** (positive in all 5 folds) and PR-AUC by **+5% relative** over application data alone.
- **Sensitive-feature decision:** Dropped `CODE_GENDER` from the final model after CV showed a negligible cost (`-0.0009` ROC-AUC).
- **Well calibrated** (Brier 0.067), producing probabilities ready for expected-loss decisions, explained with SHAP and audited across gender and age groups.

## Business question
A lender wants to approve more creditworthy applicants without raising defaults. Which applicants are risky, why, and where should the approval line sit?

## Data
Kaggle competition: *Home Credit Default Risk* (application tables plus bureau, bureau balance, previous applications, instalments, POS cash, and credit card histories). **The data is not included in this repo**; download it from Kaggle under the competition rules.

## Approach
1. **Audit** (`notebooks/01_data_audit.ipynb`): primary keys, orphans, placeholder values (`DAYS_EMPLOYED = 365243`), missingness, and data dictionary review.
2. **Feature layer** (`src/01_build_features.py`): DuckDB SQL aggregating 6 history tables to one row per applicant, with row-count assertions to prevent join explosions.
3. **Statistical EDA** (`notebooks/02_eda_stats.ipynb`): segment default rates with Wilson 95% confidence intervals and effect sizes (Cramér's V, Mann-Whitney) instead of raw p-values.
4. **Modelling** (`notebooks/03_modelling.ipynb`): logistic regression baseline, LightGBM with and without SQL features, sensitive-feature ablation (`CODE_GENDER`), hold-out evaluation, calibration, SHAP, and group performance-parity checks.

## Key findings
- External credit scores are the strongest separators: default falls roughly four- to five-fold from the lowest to the highest score quintile.
- Repayment history matters: applicants who paid 30%+ of past instalments late default at ~13.4% against ~6.8% for never-late borrowers.
- Applicants with no bureau history default more often (10.1% vs 7.7%).
- Age shows a strong marginal pattern in EDA, but drops out of the SHAP top 20 once credit and behavioural variables enter the model.

![SHAP summary](figures/shap_summary.png)

## Results
| Model | ROC-AUC (CV / Hold-out) | PR-AUC | KS |
|---|---|---|---|
| Logistic regression (all features) | 0.7625 ± 0.0032 | 0.249 | 0.391 |
| LightGBM (application only) | 0.7666 ± 0.0033 | 0.254 | 0.397 |
| LightGBM (+ SQL features) | 0.7769 ± 0.0029 | 0.268 | 0.415 |
| LightGBM (+ SQL, excl. `CODE_GENDER`) | 0.7760 ± 0.0039 | 0.267 | — |
| **Final model, hold-out (excl. `CODE_GENDER`)** | **0.7749** (95% CI 0.7683–0.7813) | **0.262** | **0.416** |

Full hold-out metrics, calibration, fairness tables, and limitations: [`reports/model_report.md`](reports/model_report.md).

## Business layer
_Add after Step 6: the approval threshold, approval vs default trade-off, and risk bands, with the assumptions stated._

## Repo structure
```text
├── notebooks/   01_data_audit, 02_eda_stats, 03_modelling
├── src/         00_to_parquet.py, 01_build_features.py, prep.py
├── reports/     data_audit.md, eda_findings.md, model_report.md
├── figures/     charts used in the reports
├── models/      trained model (joblib)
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
No time-based split (dates are relative), approved-applicants-only labels, untuned hyperparameters, anonymised features, and a single lender. See [`reports/model_report.md`](reports/model_report.md).

## Tech stack
Python, DuckDB, pandas, scikit-learn, LightGBM, SHAP, statsmodels, matplotlib.