# Cost-aware payment-fraud detection and monitoring (work in progress)

Goal: a data-scientist portfolio project on card-payment fraud: leakage-aware evaluation, business-cost metrics,
drift monitoring and an adversarial (evasion) test, delivered with an analyst-style dashboard.

## Data
ULB credit-card fraud data via OpenML (id 1597): 284,807 transactions over 48 h, 492 frauds (0.173%).
Features: `Time`, `Amount`, anonymised PCA components `V1..V28`, label `Class`.
Limits: no merchant/channel/customer IDs (analyst segmentation is limited), PCA features are not interpretable,
only 48 h of history (limited drift), 1,081 exact duplicate rows (19 frauds). Raw data is gitignored; download link in `scripts/`.

## Evaluation design
- Time-ordered split: train 0-28 h (333 frauds), validation 28-36 h (44), test 36-48 h (115).
- Threshold chosen on validation only. Metrics: PR-AUC, recall at 0.5% / 1% alert budget, amount-weighted recall,
  net savings = fraud amount stopped - review cost x alerts. Review cost (10) is an ASSUMPTION, not data.
- 95% bootstrap CIs on PR-AUC.

## Baseline results (test period; XGBoost/IsolationForest averaged over 5 seeds)
| Model | PR-AUC | Recall @0.5% alerts | Amount-weighted recall @0.5% |
|---|---|---|---|
| Logistic regression | 0.734 [0.64, 0.82] | 0.84 | 0.79 |
| XGBoost | 0.793 (seed 0: 0.789 [0.71, 0.86]) | 0.84 | 0.79 |
| Isolation Forest (unsupervised) | 0.035 [0.03, 0.05] | 0.18 | 0.23 |
| XGBoost, random split (control) | 0.849 | 0.88 | 0.76 |

Reading: supervised models are far better than the unsupervised anomaly baseline. XGBoost vs logistic regression
and temporal vs random split differ by amounts comparable to the CI width (115 test frauds), so those differences are
suggestive, not established.

## Review-cost sensitivity and duplicate ablation (`scripts/cost_and_dedup.py`)
Threshold re-tuned on validation for each review cost, evaluated on test (total test fraud amount = 16,413).
| Review cost | LogReg net savings (alerts) | XGBoost net savings (alerts, 5-seed mean) |
|---|---|---|
| 5 | 11,041 (99) | 11,193 (96) |
| 10 | 10,247 (82) | 10,275 (90) |
| 25 | 9,017 (82) | 8,925 (90) |
| 50 | 1,210 (54) | 1,466 (10) |
| 100 | -397 (4) | 395 (1) |

Reading: up to cost ~25 both models save most of the fraud amount, and the choice of model matters little. At cost >= 50 the
validation-chosen threshold collapses to a handful of alerts (only 44 validation frauds, so the net-savings curve is noisy);
those rows reflect threshold instability, not model quality. A fixed alert budget is a more robust policy at high review cost.
Dropping exact duplicates barely changes results (PR-AUC 0.793 -> 0.792), so duplicates are not driving the numbers.

## Evasion test (`scripts/evasion.py`)
Threat model: a fraudster shrinks transaction Amount (x0.5 ... x0.02) on test frauds. Amount is the only feature an attacker plausibly
controls; V1..V28 are anonymised PCA outputs, so attacking them would be unrealistic here. XGBoost, 5-seed mean, recall @0.5% alert budget:
| Variant | x1.0 | x0.25 | x0.02 |
|---|---|---|---|
| Baseline | 0.837 | 0.840 | 0.835 |
| No Amount feature | 0.831 | 0.831 | 0.831 |
| Adversarial training (scaled copies of train frauds) | 0.826 | 0.838 | 0.864 |

Reading: shrinking Amount does NOT evade the model, because detection relies on the V features, not Amount. The no-Amount variant is as good as
baseline, so Amount contributes little. Adversarial-training differences (about 0.03) are within seed/sample noise (115 test frauds), so no benefit is
established. Limitation: this is a weak, single-feature attack; a realistic evasion study needs raw features (merchant, device, velocity), which this dataset lacks.

## Planned
Drift monitoring across time blocks, dashboard, short write-up.

## Reproduce
    pip install -r requirements.txt
    curl -L -o data/raw/creditcard.arff https://www.openml.org/data/v1/download/1673544/creditcard.arff
    python scripts/prepare_data.py
    python scripts/baselines.py
    python scripts/cost_and_dedup.py
    python scripts/evasion.py
