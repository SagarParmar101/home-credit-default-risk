# Statistical EDA Findings (Home Credit Default Risk)

Analysis based on 307,511 labeled training applications (8.07% overall default rate) across 153 application and engineered behavioral features.

## Top 5 Business Findings

1. **External credit scores are the strongest single risk separators.**
   - `EXT_SOURCE_3` (|MW - 0.5| = 0.1794, 80.2% coverage), `EXT_SOURCE_1` (0.1657, 43.6% coverage), and `EXT_SOURCE_2` (0.1561, 99.8% coverage) rank #1–#3 across all numerical features.
   - Moving from the lowest score quintile (Q1) to the highest (Q5) cuts default rates roughly four- to five-fold—from ~14.5%–16.4% down to ~3.2%–3.6% (`figures/default_by_ext_sources.png`).
   - *Implication:* External bureau scores—plus missingness indicators where scores are unavailable—should anchor baseline risk banding and model features.

2. **Engineered repayment and application history rank high among numeric features.**
   - Credit card utilization (`cc_util_avg`, 0.1287, covering 28.0% of applicants with credit card history) and average bureau credit age (`bureau_avg_days_credit`, 0.1030, covering 85.7% of applicants) rank #4 and #5 among numeric features. Because univariate rankings cannot prove incremental lift over the main application table, Step 5 directly tests the SQL layer's added value via a with/without model comparison.
   - Applicants who paid 30%+ of prior installments late default at ~13.4% vs. ~6.8% for never-late borrowers (`figures/default_by_inst_late.png`).
   - Applicants with 50%+ prior applications refused default at ~16.0% vs. ~7.1% for zero refusals (`figures/default_by_prev_refused.png`).
   - Thin-file applicants with no bureau record (`has_bureau = 0`, n = 44,020) default at 10.12% (95% CI: 9.85%–10.41%) compared to 7.73% (95% CI: 7.63%–7.83%) for those with bureau history.

3. **Default risk declines steadily with applicant age and employment stability.**
   - `AGE` (0.0830) and `DAYS_EMPLOYED` (0.0824) show clear monotonic risk separation.
   - Borrowers aged 20–30 default at 11.46% (95% CI: 11.17%–11.75%), more than double the 4.92% rate (95% CI: 4.70%–5.15%) among borrowers aged 60–70 (`figures/default_by_age.png`). Pensioners (n = 55,362) mirror this lower risk at 5.39% (95% CI: 5.20%–5.58%).
   - *Implication:* Age should be treated as a portfolio monitoring and fairness variable rather than a direct underwriting lever. Risk controls and credit limits should rely on behavioral signals instead (late installment history, prior refusals, and credit utilization).

4. **Credit-to-income ratio has a non-linear (inverted-U) relationship with default.**
   - Overall default risk rises from ~7.0% (`<=1.5x` income) to a peak of ~9.0% at mid-range borrowing (`3–4.5x` income), then drops back down to ~7.3% (`6–10x`) and ~6.8% (`10x+`) (`figures/default_by_credit_income.png`).
   - *Hypothesis & Check:* One hypothesis is that larger loans relative to income are approved mainly for pre-screened, lower-risk borrowers. Splitting by `NAME_CONTRACT_TYPE` confirms the inverted-U holds within `Cash loans` (rising from 7.35% at `<=1.5x` to 9.11% at `3–4.5x`, then falling to 6.84% at `10x+`), while `Revolving loans` trend downward across bands (5.73% at `<=1.5x` to 1.76% at `6–10x`), ruling out a contract-type mix artifact. Tree-based models (LightGBM) handle this non-linearity naturally, while linear baselines require binning or interaction terms.

5. **Education level separates risk meaningfully, while tiny income subgroups must not be over-interpreted.**
   - Higher-education borrowers (n = 74,863) default at 5.36% (95% CI: 5.20%–5.52%), compared to 8.94% (8.82%–9.06%) for secondary education (n = 218,391) and 10.93% (9.98%–11.96%) for lower secondary (n = 3,816).
   - Extreme rates in tiny segments—such as `Maternity leave` (n = 5, 40.0%, CI: 11.76%–76.93%) and `Businessman` (n = 10, 0.0%, CI: 0.00%–27.75%)—reflect tiny sample sizes rather than reliable underwriting rules.

## Effect Size vs. Statistical Significance

With 307,511 training rows, almost every feature achieves p < 0.001, making raw p-values useless for feature prioritization:

- **Strong practical effects:** External scores (`EXT_SOURCE_1/2/3`: 0.156–0.179), credit card utilization (`cc_util_avg`: 0.129), bureau credit history length (`bureau_avg_days_credit`: 0.103), age (`0.083`), employment length (`0.082`), and prior late/refused history (`inst_late_share`: 0.064, `prev_refused_share`: 0.060).
- **Statistically significant but tiny effects:** Most single categorical variables have weak association (Cramer's V < 0.08), especially `NAME_CONTRACT_TYPE` (0.0309), `NAME_HOUSING_TYPE` (0.0370), `NAME_FAMILY_STATUS` (0.0405), `HOUSETYPE_MODE` (0.0407), and `WALLSMATERIAL_MODE` (0.0441). These may contribute modest lift inside tree ensembles through interactions, but carry little standalone decision power. Note that Cramér's V is biased upward for high-cardinality columns, which partly explains why `OCCUPATION_TYPE` and `ORGANIZATION_TYPE` lead the categorical ranking despite modest effect sizes.