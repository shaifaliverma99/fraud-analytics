# Cost-aware card-fraud detection with leakage-aware evaluation, drift monitoring and an evasion test

*Draft. Author's own framing of audience and success criteria should replace the bracketed items.*

## 1. Problem and audience
[Audience: a fraud-operations team deciding how many alerts to review per day.] Alternatives they would otherwise use: a fixed alert budget on a
simple model, or no model. The question is not "which classifier is best" but "how much fraud amount can a given review budget stop, and how much
should we trust that estimate?" Success is defined in advance as net savings (fraud amount stopped minus review cost x alerts) on a later time period
than the one used for training and threshold choice. The review cost (10 per alert) is an **assumption**, not data.

## 2. Data and its limits
ULB credit-card data via OpenML (id 1597): 284,807 transactions over 48 hours, 492 frauds (0.173%). Features are `Time`, `Amount` and 28 anonymised PCA
components. Limits: no merchant, channel or customer IDs, so segment-level analysis is not possible; PCA features are not interpretable; only 48 hours, so
drift cannot be separated from time-of-day effects; 1,081 exact duplicate rows (19 frauds).

## 3. Evaluation design
Time-ordered split: train 0-28 h (333 frauds), validation 28-36 h (44), test 36-48 h (115). Thresholds are chosen on validation only. Metrics: PR-AUC,
recall at 0.5% and 1% alert budgets, amount-weighted recall, net savings. PR-AUC has 95% bootstrap CIs. XGBoost and Isolation Forest use 5 seeds.
A random-split control quantifies how optimistic non-temporal evaluation is.

## 4. Results
**Baselines (test).** Logistic regression PR-AUC 0.734 [0.64, 0.82]; XGBoost 0.793 (seed 0: 0.789 [0.71, 0.86]); Isolation Forest 0.035; XGBoost under a random
split 0.849. Recall at a 0.5% alert budget is about 0.84 for both supervised models. Supervised models clearly beat the unsupervised baseline. XGBoost vs
logistic regression, and temporal vs random split, differ by about the CI width with only 115 test frauds: **suggestive, not established**.

**Review-cost sensitivity.** For costs up to about 25 both models retain most of the 16,413 total test fraud amount (net savings about 9-11k) and are nearly
interchangeable. At cost 50 and above the validation-tuned threshold collapses to a handful of alerts (only 44 validation frauds); this is threshold
instability, not model quality, and logistic regression turns negative at cost 100. A fixed alert budget is the more robust policy at high review cost.

**Duplicates.** Dropping exact duplicates changes XGBoost PR-AUC from 0.793 to 0.792; duplicates do not explain the results.

**Evasion.** Threat model: a fraudster shrinks Amount (x0.5 to x0.02) on test frauds. Recall at 0.5% alerts stays about 0.83-0.84 for the baseline, so the model is not
evaded, because detection relies on V1..V28 rather than Amount; a model without Amount performs the same. Adversarial training (scaled copies of training frauds)
shows a gain of about 0.03 that is within noise. This is a weak single-feature attack; it does **not** show general robustness.

**Drift.** Against the training window, from about 24 h onward 8-11 features exceed PSI 0.25 (V1 largest, PSI about 1.5) and out-of-sample per-block PR-AUC is
0.72-0.82. The overnight 0-6 h block also shows PSI 1.36, so part of this is plausibly a daily cycle. KS tests flag nearly every feature at these sample sizes and
are not informative here. A drift alert should trigger investigation, not be read as proven degradation.

## 5. Failure analysis and threats to validity
- Test set of 115 frauds: all model comparisons have wide uncertainty.
- Threshold selection on 44 validation frauds is unstable at high review cost.
- Review cost is assumed; conclusions about savings are conditional on it.
- Two daily cycles only: drift versus seasonality is unresolved.
- Anonymised features: no explanation of why transactions are flagged, no segment or fairness analysis.
- Evasion test limited to Amount; realistic attacks (merchant, device, velocity) are untestable with this data.
- Not examined: calibration, label delay (fraud is often confirmed days later), and hyperparameter tuning beyond one fixed configuration.

## 6. Conclusion
On this dataset a supervised model with a time-ordered evaluation stops most fraud amount at a small review budget, and a simple logistic regression is
statistically close to XGBoost. The more defensible contributions are the evaluation design, the cost-sensitivity and threshold-instability finding, and the explicit limits,
not a claim that XGBoost is better. Next steps: label-delay simulation, calibration, a fixed-budget policy comparison, and a longer-horizon dataset.

## Reproduce
See README. All numbers come from `results/*.csv`.
