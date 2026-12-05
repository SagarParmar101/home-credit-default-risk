# Business Layer: Approval Policy, Risk Bands & Cutoff Fairness

Evaluated on the untouched 20% hold-out set (**61,503** applications; observed default rate **8.07%**, average predicted PD **7.98%**) scored by the final LightGBM model (excluding `CODE_GENDER`).

---

## 1. Decision Rule

For each unit of credit granted, a borrower who repays generates a net profit of $\text{Margin}$, while a borrower who defaults loses $\text{LGD}$ (Loss Given Default). Expected profit per unit of credit is:

$$E[\text{Profit}] = (1 - p)\cdot\text{Margin} - p\cdot\text{LGD}$$

Approving a loan has positive expected profit ($E[\text{Profit}] > 0$) whenever the predicted probability of default $p$ is below the break-even threshold:

$$p < \frac{\text{Margin}}{\text{Margin} + \text{LGD}}$$

---

## 2. Illustrative Economic Assumptions & Sensitivity

These economics are **illustrative assumptions, not Home Credit's real financials**, used to translate predicted probabilities into a concrete lending policy:

- **Net profit margin on repaid loans (`MARGIN`):** `10%` of `AMT_CREDIT`
- **Loss Given Default (`LGD`):** `60%` of `AMT_CREDIT`
- **Exposure:** `AMT_CREDIT` (in dataset currency units)
- **Implied break-even PD:** $\frac{0.10}{0.10 + 0.60} = 0.143$ (`14.3%`)

Because real margins and recovery rates vary by product and lender, the grid below tests 12 margin/LGD combinations against an approve-all baseline:

| Margin | LGD | Break-even PD | Best Threshold | Approval Rate (%) | Gain vs. Approve-All (% of credit) |
|---|---|---|---|---|---|
| 5% | 40% | 0.111 | 0.10 | 75.3 | +0.84% |
| 5% | 60% | 0.077 | 0.07 | 63.8 | +1.77% |
| 5% | 80% | 0.059 | 0.05 | 51.2 | +2.87% |
| 10% | 40% | 0.200 | 0.20 | 91.1 | +0.35% |
| **10% (Base)** | **60% (Base)** | **0.143** | **0.14** | **84.1** | **+0.89%** |
| 10% | 80% | 0.111 | 0.10 | 75.3 | +1.68% |
| 15% | 40% | 0.273 | 0.29 | 96.2 | +0.18% |
| 15% | 60% | 0.200 | 0.20 | 91.1 | +0.53% |
| 15% | 80% | 0.158 | 0.15 | 85.7 | +1.04% |
| 20% | 40% | 0.333 | 0.34 | 97.6 | +0.11% |
| 20% | 60% | 0.250 | 0.27 | 95.4 | +0.33% |
| 20% | 80% | 0.200 | 0.20 | 91.1 | +0.71% |

Across all 12 scenarios, the empirical profit-maximising threshold closely tracks the theoretical break-even PD (reflecting good calibration), and model screening improves profit most sharply when margins are thin or LGD is high.

---

## 3. Policy Results & Approval Trade-Off

![Approval threshold trade-off](../figures/threshold_tradeoff.png)

Under base-case assumptions (`MARGIN = 10%`, `LGD = 60%`):

- **Optimal PD cutoff:** **`0.14`** (matching the theoretical `0.143` break-even PD)
- **Approval rate:** **`84.1%`** of applicants
- **Default rate among approved loans:** **`5.04%`** (down from `8.07%` when approving all)
- **Defaults avoided vs. good customers rejected:** rejects **`47.49%`** of all defaults while turning away **`13.10%`** of good customers
- **Economic lift:** **`+0.89%`** of total credit requested compared to approving everyone

### Assumption-Free Approval Trade-Off

For business stakeholders who prefer operating on volume targets without profit assumptions:

| Target Approval (%) | PD Threshold | Default Rate Among Approved (%) | Defaults Avoided (%) | Good Customers Rejected (%) | Profit / Approved Credit (%) |
|---|---|---|---|---|---|
| 100% | 1.01 | 8.07 | 0.00 | 0.00 | 4.73 |
| 95% | 0.26 | 6.63 | 22.03 | 3.51 | 5.58 |
| 90% | 0.19 | 5.81 | 35.27 | 7.78 | 6.08 |
| 85% | 0.15 | 5.14 | 45.92 | 12.29 | 6.47 |
| 80% | 0.12 | 4.61 | 54.34 | 16.99 | 6.80 |
| 70% | 0.08 | 3.78 | 67.25 | 26.73 | 7.36 |

Approving the safest **90%** of applicants avoids **35.3%** of defaults while turning away only **7.8%** of good customers; tightening to **85%** avoids **45.9%** of defaults at a cost of **12.3%** of good customers rejected.
The best cutoff on the hold-out grid (0.14) coincides with the analytic break-even PD (0.143), so the policy does not depend on hold-out tuning: applying the analytic rule directly gives essentially the same cutoff.

---

## 4. Portfolio Risk Bands

Five risk bands group applicants cleanly with at least `10%` of the portfolio in every tier, strict monotonicity across observed default rates, and close agreement between predicted PD and observed default:

| Risk Band | Applicants (n) | Portfolio Share (%) | Avg Predicted PD (%) | Observed Default (%) | 95% Wilson CI (%) |
|---|---|---|---|---|---|
| A (<3%) | 19,101 | 31.06 | 1.91 | 1.70 | 1.52 – 1.89 |
| B (3–6%) | 16,671 | 27.11 | 4.32 | 4.41 | 4.11 – 4.74 |
| C (6–10%) | 10,538 | 17.13 | 7.74 | 8.21 | 7.70 – 8.75 |
| D (10–15%) | 6,373 | 10.36 | 12.18 | 12.87 | 12.07 – 13.71 |
| E (15%+) | 8,820 | 14.34 | 25.34 | 25.17 | 24.28 – 26.09 |

Risk separates nearly **15×** from Band A (`1.70%` default) to Band E (`25.17%` default). Under the `0.14` base-case cutoff, Bands A–C and most of Band D are approved, while Band E (`14.3%` of applicants) is declined.

---

## 5. Fairness Audit at the Recommended Cutoff (`PD < 0.14`)

Even though `CODE_GENDER` was excluded from the model, applying a single PD cutoff produces different approval rates across demographic groups because underlying credit and behavioural risk distributions differ (`4` `XNA` rows excluded).

### By Gender

| Gender | n | Approval Rate (%) | Good Customers Approved (%) | Defaulters Rejected (%) | Default Rate Among Approved (%) |
|---|---|---|---|---|---|
| Female | 40,529 | 86.50 | 88.76 | 43.52 | 4.56 |
| Male | 20,973 | 79.54 | 83.19 | 52.77 | 6.04 |

- **Approval-rate ratio (lowest / highest):** **`0.920`** (`79.54% / 86.50%`)
- **Equal-opportunity gap:** Creditworthy women are approved at `88.76%` vs. `83.19%` for creditworthy men (a `5.57` pp gap). Men have a higher average predicted PD (`9.3%` vs. `7.3%`), in line with their higher observed default rate (`10.2%` vs. `7.0%`); which specific features drive the remaining gap was not analysed.

### By Age Band

| Age Band | n | Approval Rate (%) | Good Customers Approved (%) | Defaulters Rejected (%) | Default Rate Among Approved (%) |
|---|---|---|---|---|---|
| 20–30 | 9,034 | 71.83 | 75.97 | 60.35 | 6.29 |
| 30–40 | 16,361 | 79.45 | 82.89 | 52.62 | 5.77 |
| 40–50 | 15,320 | 85.72 | 88.26 | 45.49 | 4.78 |
| 50–60 | 13,633 | 90.43 | 92.16 | 35.92 | 4.36 |
| 60–70 | 7,154 | 94.93 | 95.82 | 21.76 | 4.18 |

- **Approval-rate ratio (lowest / highest):** **`0.757`** (`71.83% / 94.93%`)
- **Equal-opportunity gap:** Creditworthy applicants aged 20–30 are approved at `75.97%` compared with `95.82%` for ages 60–70 (a `19.85` pp spread). Applicants aged 20–30 have the highest share without a bureau record (`19.5%`, vs. `12.8%–15.4%` in older bands) and the highest average predicted PD (`11.4%`, falling steadily to `4.8%` for ages 60–70), matching their higher observed default rate (`11.4%` vs. `5.1%`).
- **Note on thresholds:** The common `0.80` ("four-fifths") ratio is an informal screening heuristic, not a legal compliance test. While gender (`0.920`) sits above `0.80`, the age ratio (`0.757`) falls below it and would warrant formal governance review, risk-based pricing/limit-sizing alternatives, or thin-file underwriting paths before real-world deployment.

---

## 6. Limitations

- **Approved-applicants-only labels (reject inference):** Repayment outcomes are observed only for historically approved loans, not applicants who were previously declined.
- **Counterfactual rejections are untested:** Simulating rejections on historical data assumes rejecting an applicant has zero downstream effects (no cross-sell loss, re-application behaviour, or market response).
- **Simplified credit economics:** The profit formula excludes risk-based interest-rate pricing, recovery timing, collection costs, operating overhead, and cost of capital.
- **Unspecified currency:** `AMT_CREDIT` is reported in anonymised dataset currency units rather than a named currency.
- **Assumption sensitivity:** Absolute profit and optimal cutoff depend directly on `MARGIN` and `LGD`—as the sensitivity grid shows, shifting assumptions moves the optimal approval rate anywhere from `51%` to `98%`.