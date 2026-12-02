# Cost-aware card-fraud detection with leakage-aware evaluation, drift monitoring and an evasion test

*Draft. Author's own framing of audience and success criteria should replace the bracketed items.*

## 1. Problem and audience
[Audience: a fraud-operations team deciding how many alerts to review per day.] Alternatives they would otherwise use: a fixed alert budget on a
simple model, or no model. The question is not "which classifier is best" but "how much fraud amount can a given review budget stop, and how much
should we trust that estimate?" Success is defined in advance as net savings (fraud amount stopped minus review cost x alerts) on a later time period
than the one used for training and threshold choice. The review cost (10 per alert) is an **assumption**, not data.

## 2. Related work
*Statements below are based on the papers' abstracts and bibliographic records; verify against the full texts before citing specific findings.*

- **Realistic evaluation and drift.** Dal Pozzolo et al. [1] formalise card-fraud detection under operating conditions that include class imbalance, concept drift and
  verification latency, and propose training separate classifiers on feedback and on delayed supervised samples, then aggregating them. They use a proprietary dataset of
  more than 75 million transactions. This project borrows the concern (time-ordered evaluation, drift checks) but not the method: it uses a public 48-hour dataset and
  does not model delayed labels, so it cannot reproduce or test the claims of [1].
- **Cost-sensitive evaluation.** Bahnsen et al. [2] argue that the cost of a missed fraud differs by transaction and build this into a cost-based decision-tree algorithm.
  This motivates the amount-weighted recall and net-savings metrics used here. This project does not implement example-dependent cost-sensitive training; costs enter only
  at threshold selection and evaluation.
- **Imbalance and probability calibration.** Dal Pozzolo et al. [3] show that undersampling shifts a classifier's posterior probabilities, hurting calibration while leaving
  ranking largely intact. This project uses class weighting (`scale_pos_weight`) rather than undersampling and does not evaluate calibration (listed as future work); the
  relevance of [3] to that choice is an inference, not something tested here.
- **Dataset citation.** [3] is sometimes cited for the ULB data, but this could not be confirmed from the sources checked; use the citation requested on the dataset's own
  OpenML/ULB page.

### References
1. A. Dal Pozzolo, G. Boracchi, O. Caelen, C. Alippi, G. Bontempi, "Credit Card Fraud Detection: A Realistic Modeling and a Novel Learning Strategy," *IEEE Trans. Neural Netw. Learn. Syst.*, vol. 29, no. 8, pp. 3784-3797, 2018. DOI 10.1109/TNNLS.2017.2736643.
2. A. C. Bahnsen, D. Aouada, B. Ottersten, "Example-Dependent Cost-Sensitive Decision Trees," *Expert Systems with Applications*, vol. 42, no. 19, pp. 6609-6619, 2015.
3. A. Dal Pozzolo, O. Caelen, R. A. Johnson, G. Bontempi, "Calibrating Probability with Undersampling for Unbalanced Classification," *IEEE Symposium Series on Computational Intelligence (SSCI)*, 2015.

### Indicative comparison with the base paper [1] (not a like-for-like benchmark)
[1] does not report accuracy; it uses Pk (precision among the top-k daily alerts; k = 100 in its worked example), CPk (card precision) and AUC (Table III of the accepted manuscript).
Its best method (AW) reports Pk 0.77, CPk 0.37, AUC 0.94 on its 2014-2015 data and Pk 0.75, CPk 0.35, AUC 0.94 on its 2013 data. Part of the 2013 data was released publicly and is likely the
ULB dataset used here, but [1] does not state that this exact file was evaluated.

| Metric | [1] best method (Table III) | This project, XGBoost, test period |
|---|---|---|
| ROC-AUC | 0.94 | about 0.98 |
| Alert precision | Pk 0.75-0.77 (top-100 daily alerts) | 0.92 at the validation-tuned threshold (~90 alerts); 0.21 at the top-0.5% budget (~460 alerts) |
| Precision at top-100 alerts | Pk 0.75-0.77 (daily windows) | P@100 0.86 XGBoost / 0.81 LogReg (one 12 h window; P@200 0.46, capped at 0.575 by 115 frauds) |
| PR-AUC | not reported | 0.79 |

This table is indicative only. The data differ (a proprietary multi-year stream vs 48 hours of public data), Pk is measured at a fixed k per day whereas precision here depends on the alert count,
[1] averages over daily windows and reports card-level precision (this data has no card IDs), and the test set here has 115 frauds. The defensible reading is that AUC and alert precision are in a
similar range to [1], or somewhat higher, which given the differences above and 115 test frauds is within what noise and dataset differences could explain, a sanity check and not evidence that this project matches or beats it.

## 3. Data and its limits
ULB credit-card data via OpenML (id 1597): 284,807 transactions over 48 hours, 492 frauds (0.173%). Features are `Time`, `Amount` and 28 anonymised PCA
components. Limits: no merchant, channel or customer IDs, so segment-level analysis is not possible; PCA features are not interpretable; only 48 hours, so
drift cannot be separated from time-of-day effects; 1,081 exact duplicate rows (19 frauds).

## 4. Evaluation design
Time-ordered split: train 0-28 h (333 frauds), validation 28-36 h (44), test 36-48 h (115). Thresholds are chosen on validation only. Metrics: PR-AUC,
recall at 0.5% and 1% alert budgets, amount-weighted recall, net savings. PR-AUC has 95% bootstrap CIs. XGBoost and Isolation Forest use 5 seeds.
A random-split control quantifies how optimistic non-temporal evaluation is.

## 5. Results
**Baselines (test).** Logistic regression PR-AUC 0.734 [0.64, 0.82]; XGBoost 0.793 (seed 0: 0.789 [0.71, 0.86]); Isolation Forest 0.035; XGBoost under a random
split 0.849. Recall at a 0.5% alert budget is about 0.84 for both supervised models. Supervised models clearly beat the unsupervised baseline. A paired bootstrap on the same test
transactions puts XGBoost's PR-AUC advantage over logistic regression at 0.055 (95% CI 0.004 to 0.115): detectable but small, with ROC-AUC and recall at 0.5% not
distinguishable. Temporal vs random split differs by about the CI width: **suggestive, not established**.

**Review-cost sensitivity.** For costs up to about 25 both models retain most of the 16,413 total test fraud amount (net savings about 9-11k) and are nearly
interchangeable. At cost 50 and above the validation-tuned threshold collapses to a handful of alerts (only 44 validation frauds); this is threshold
instability, not model quality, and logistic regression turns negative at cost 100. A rolling-window test on four folds shows the tuned threshold swings widely and can reach zero alerts at high cost, while a fixed 0.5% budget ignores cost and loses money at high cost: neither is a fix, and the threshold must track the review cost.

**Duplicates.** Dropping exact duplicates changes XGBoost PR-AUC from 0.793 to 0.792; duplicates do not explain the results.

**Evasion.** Threat model: a fraudster shrinks Amount (x0.5 to x0.02) on test frauds. Recall at 0.5% alerts stays about 0.83-0.84 for the baseline, so the model is not
evaded, because detection relies on V1..V28 rather than Amount; a model without Amount performs the same. Adversarial training (scaled copies of training frauds)
shows a gain of about 0.03 that is within noise. This is a weak single-feature attack; it does **not** show general robustness.

**Drift.** Against the training window, from about 24 h onward 8-11 features exceed PSI 0.25 (V1 largest, PSI about 1.5) and out-of-sample per-block PR-AUC is
0.72-0.82. The overnight 0-6 h block also shows PSI 1.36, so part of this is plausibly a daily cycle. KS tests flag nearly every feature at these sample sizes and
are not informative here. A drift alert should trigger investigation, not be read as proven degradation.

**Precision, F1 and confusion matrix (test, 92,576 transactions, 115 frauds; XGBoost is the 5-seed mean).** Accuracy is uninformative (0.996-1.000 in every row; predicting "no fraud" gives 0.9988).
| Model | Operating point | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|
| LogReg | threshold tuned on validation (cost 10) | 74 | 8 | 41 | 92,453 | 0.90 | 0.64 | 0.75 |
| XGBoost | threshold tuned on validation (cost 10) | 83 | 7 | 32 | 92,454 | 0.92 | 0.72 | 0.81 |
| LogReg | top 0.5% alert budget | 97 | 366 | 18 | 92,095 | 0.21 | 0.84 | 0.34 |
| XGBoost | top 0.5% alert budget | 96 | 367 | 19 | 92,094 | 0.21 | 0.84 | 0.33 |

The two operating points trade precision for recall: the cost-tuned threshold raises about 90 mostly correct alerts but misses 28-36% of frauds; the 0.5% budget catches about 84% of frauds with 4 in 5 alerts false.
The F1 gap between XGBoost and logistic regression at the tuned threshold rests on 115 test frauds and a threshold chosen on 44 validation frauds: suggestive only.

**Tuning, calibration and label delay.** A 25-config random search selected on validation PR-AUC gave test PR-AUC 0.799 vs 0.793 for the default configuration: no established gain (CI width about 0.15; selection on 44 frauds).
Class weighting inflates probabilities (mean predicted 0.0020 vs prevalence 0.0012); Platt scaling on validation lowers Brier from 0.00052 to 0.00040 without changing ranking, whereas isotonic regression reduced PR-AUC through ties.
With labels delayed relative to the test window, PR-AUC is stable up to a 12 h delay (0.789) and falls to 0.740 at 24 h. This simulation only shortens the training window and does not implement the feedback/delayed split of [1].

## 6. Failure analysis and threats to validity
- Test set of 115 frauds: all model comparisons have wide uncertainty.
- Threshold selection on 44 validation frauds is unstable at high review cost.
- Review cost is assumed; conclusions about savings are conditional on it.
- Two daily cycles only: drift versus seasonality is unresolved.
- Anonymised features: no explanation of why transactions are flagged, no segment or fairness analysis.
- Evasion test limited to Amount; realistic attacks (merchant, device, velocity) are untestable with this data.
- Tuning, calibration and label delay were examined only in limited form (see Results); calibration and tuning rest on 44 validation frauds, and the label-delay simulation is simplified and short relative to real verification delays.

## 7. Conclusion
On this dataset a supervised model with a time-ordered evaluation stops most fraud amount at a small review budget, and a simple logistic regression is
statistically close to XGBoost. The more defensible contributions are the evaluation design, the cost-sensitivity and threshold-instability finding, and the explicit limits,
not a claim that XGBoost is better. Next steps: label-delay simulation, calibration, a fixed-budget policy comparison, and a longer-horizon dataset.

## Reproduce
See README. All numbers come from `results/*.csv`.
