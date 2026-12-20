# Cost-aware payment-fraud detection and monitoring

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

Reading: supervised models are far better than the unsupervised anomaly baseline. A paired bootstrap on the same test
transactions puts XGBoost's PR-AUC advantage over logistic regression at 0.055 (95% CI 0.004 to 0.115): detectable but small, and not
distinguishable on ROC-AUC or recall at 0.5%. Temporal vs random split differs by about the CI width, so that gap is suggestive, not established.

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
those rows reflect threshold instability, not model quality. A fixed alert budget gives predictable workload but ignores cost and loses money at high cost (rolling-window test below), so it is not a fix.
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

## Drift monitoring (`scripts/drift.py`)
Per 6-hour block vs the training window (0-28 h): PSI (10 reference-quantile bins) and KS test per feature, plus model PR-AUC / recall @0.5% per block (3-seed XGBoost).
| Block (h) | frauds | max PSI (feature) | features PSI>0.25 | PR-AUC | recall@0.5% |
|---|---|---|---|---|---|
| 6-12 | 91 | 0.03 (V12) | 0 | in-sample | in-sample |
| 18-24 | 64 | 0.24 (V12) | 0 | in-sample | in-sample |
| 24-30* | 69 | 1.53 (V1) | 11 | 0.98 (partly in-sample) | 0.81 |
| 30-36 | 27 | 1.57 (V1) | 8 | 0.72 | 0.82 |
| 36-42 | 63 | 1.50 (V1) | 8 | 0.82 | 0.87 |
| 42-48 | 52 | 1.57 (V1) | 8 | 0.76 | 0.79 |
*training ends at 28 h, so this block straddles the boundary. Blocks 0-3 are in-sample (PR-AUC about 1.0, not meaningful).

Reading: from ~24 h on, 8-11 features exceed the common PSI>0.25 "major shift" rule of thumb, and out-of-sample PR-AUC (0.72-0.82) is below the in-sample level.
Caveats: (1) 48 h is only two daily cycles, so time-of-day effects and true drift cannot be separated (the 0-6 h block, also overnight, shows PSI 1.36 against the
training window). (2) Almost every feature has KS p<1e-3 in every block; with 10^4-10^5 rows per block KS flags tiny shifts, so PSI magnitude is the more useful signal.
(3) Per-block PR-AUC rests on 27-63 frauds and is noisy. A drift alert would be a trigger to investigate or retrain, not proof of degradation.

## Confusion matrix, precision and F1 (`scripts/confusion.py`)
Test period: 92,576 transactions, 115 frauds. XGBoost is the 5-seed mean. Two operating points: the threshold tuned on validation for net savings (review cost 10), and a fixed top-0.5% alert budget.
| Model | Operating point | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|
| LogReg | val-tuned (cost 10) | 74 | 8 | 41 | 92,453 | 0.90 | 0.64 | 0.75 |
| XGBoost | val-tuned (cost 10) | 83 | 7 | 32 | 92,454 | 0.92 | 0.72 | 0.81 |
| LogReg | top 0.5% budget | 97 | 366 | 18 | 92,095 | 0.21 | 0.84 | 0.34 |
| XGBoost | top 0.5% budget | 96 | 367 | 19 | 92,094 | 0.21 | 0.84 | 0.33 |

Reading: the two operating points trade precision for recall. The cost-tuned threshold raises few, mostly correct alerts (precision ~0.9, recall 0.64-0.72); the 0.5% budget catches ~84% of frauds but at ~21% precision.
Accuracy is 0.996-1.000 in all rows and is uninformative: predicting "no fraud" everywhere scores 0.9988. The XGBoost-vs-logistic-regression gap in F1 at the tuned threshold (0.81 vs 0.75) rests on 115 frauds
and a threshold chosen on 44 validation frauds, so treat it as suggestive.

## Addressing listed weaknesses (`scripts/weaknesses.py`)
**A. Hyperparameter tuning.** Random search, 25 configs, selected on validation PR-AUC only. Validation PR-AUC ranged 0.698-0.818 (default 0.807, best 0.818).
Test (5 seeds): default PR-AUC 0.793 / recall@0.5% 0.837; tuned 0.799 / 0.835. The +0.006 is far inside the CI width (~0.15) and was selected on 44 validation frauds, so tuning gives **no established gain**.

**B. Calibration (test, seed 0).** Test fraud prevalence is 0.00124; a constant prediction of the prevalence would give Brier ~0.00124.
| Model | Calibration | Brier | Mean predicted prob |
|---|---|---|---|
| XGBoost scale_pos_weight=20 | raw | 0.00052 | 0.00203 |
| | Platt (fit on validation) | 0.00040 | 0.00104 |
| | isotonic (fit on validation) | 0.00040 | 0.00103 |
| XGBoost unweighted | raw | 0.00045 | 0.00147 |
| | Platt | 0.00042 | 0.00104 |

Reading: class weighting inflates predicted probabilities (mean 0.0020 vs prevalence 0.0012), so raw scores are not probabilities; the cost-based threshold rule that treats them as probabilities needs
recalibration. Platt scaling fixes the mean and lowers Brier without changing ranking (PR-AUC unchanged); isotonic lowered PR-AUC (0.789 -> 0.758) through ties, so prefer Platt here. Single seed, 44 validation frauds: indicative only.

**C. Simulated label delay.** Labels usable only if older than the delay before the test window (36 h); fixed top-0.5% budget so no threshold needs labels; 5 seeds.
| Delay (h) | Training window | Train frauds | PR-AUC | Recall @0.5% |
|---|---|---|---|---|
| 0 | 0-36 h | 377 | 0.798 | 0.837 |
| 6 | 0-30 h | 350 | 0.791 | 0.840 |
| 12 | 0-24 h | 281 | 0.789 | 0.824 |
| 24 | 0-12 h | 146 | 0.740 | 0.817 |

Reading: performance is stable for delays up to ~12 h and degrades at 24 h (PR-AUC 0.74). Limitations: this only shortens the training window; it does not model the paper's feedback/delayed-sample split or alert-feedback
selection bias, and real verification delays are days, longer than this 48 h dataset can represent.

## Precision at top-k (`scripts/precision_at_k.py`)
Test period, top-k alerts by score (XGBoost 5-seed mean): P@50 1.00, P@100 0.86, P@200 0.46 (LogReg 0.96 / 0.81 / 0.46); ROC-AUC 0.979 / 0.975. With 115 test frauds P@200 cannot exceed 0.575.
The base paper [1] reports Pk 0.75-0.77 at k=100 over daily windows on proprietary data; this is not a like-for-like comparison (see `reports/writeup.md`).

## Working model (`models/`, `scripts/train_final.py`, `scripts/predict.py`)
    python scripts/train_final.py                         # trains and writes models/xgb_fraud.json + models/model_card.json
    python scripts/predict.py new_transactions.csv out.csv   # input needs columns V1..V28, Amount; adds fraud_prob and alert

XGBoost trained on 0-28 h, Platt-calibrated and alert-thresholded on 28-36 h (threshold 0.358 calibrated probability, from the ASSUMED review cost of 10), stored as JSON (no pickle).
Test window 36-48 h (one seed): 91 alerts, 83 true frauds, 8 false alarms, 32 missed (precision 0.91, recall 0.72), net savings 9,846 at cost 10.
Limits: 48 h of public PCA-anonymised data, 115 test frauds, drift seen after ~24 h, threshold depends on the assumed review cost. A research/portfolio model, not for production use; see `models/model_card.json`.

## Paper (IEEE conference format)
`paper/main.tex` (compiled `paper/main.pdf`, 7 pages, `IEEEtran`), references in `paper/refs.bib` (only papers whose bibliographic details were checked), figures generated by `scripts/make_paper_figures.py` from `results/*.csv`.
Build: `cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main`. The author block is filled in. The paper has a Disclosure section with a draft AI-assistance statement (Claude, via Claude Code) and a funding placeholder; the authors still have to confirm or edit the wording so that it states exactly what was done, and state the funding.

## Planned
Confirm the Disclosure wording and funding statement; read the cited papers and confirm the dataset citation; check the base-paper figures in the comparison table against its Table III.

## Reproduce
    pip install -r requirements.txt   # pinned to the versions the results were produced with (Python 3.12)
    curl -L -o data/raw/creditcard.arff https://www.openml.org/data/v1/download/1673544/creditcard.arff
    python scripts/prepare_data.py
    python scripts/baselines.py
    python scripts/cost_and_dedup.py
    python scripts/evasion.py
    python scripts/drift.py
    python scripts/confusion.py
    python scripts/weaknesses.py
    python scripts/precision_at_k.py
    python scripts/paired_bootstrap.py      # paired bootstrap, XGBoost vs logistic regression
    python scripts/rolling_threshold.py     # rolling-window threshold test
    python scripts/more_baselines.py        # random forest, HGB, undersampling baselines (slow: about 30+ min)
    python scripts/smote_baseline.py        # SMOTE baselines
    python scripts/feedback_delay.py        # simulated feedback + delayed-sample aggregation (base-paper strategy)
    python scripts/ensemble.py              # pre-specified ensemble, chosen on validation
    python scripts/training_length.py       # training-length sweep (rounds / trees / solver iterations)
    python scripts/build_dashboard.py   # writes dashboard/index.html (self-contained)

## Paired bootstrap and rolling-window threshold test
- `scripts/paired_bootstrap.py` -> `results/paired_bootstrap.csv`: XGBoost minus logistic regression on the same test transactions (2,000 resamples). PR-AUC difference 0.055 (95% CI 0.004 to 0.115); ROC-AUC and recall at 0.5% are not distinguishable. Treats transactions as independent; one XGBoost seed.
- `scripts/rolling_threshold.py` -> `results/rolling_threshold.csv`, `results/rolling_threshold_raw.csv`: four sliding folds (8 h validation, 8 h test). Tuned-threshold alert counts swing widely and can reach zero at high review cost; a fixed 0.5% budget loses money at high cost. Folds overlap, so they are not independent.

## Further baselines (`scripts/more_baselines.py` -> `results/more_baselines.csv`)
Same temporal split, 5 seeds. Random forest PR-AUC 0.809 (ROC-AUC 0.955) vs XGBoost 0.794; paired bootstrap difference +0.025 (95% CI 0.009 to 0.044). Histogram gradient boosting 0.763 and XGBoost with 1:10 undersampling 0.777 are not detectably different from XGBoost; logistic regression with undersampling is much worse (0.600, sd 0.13). Models were not selected on validation. SMOTE and a second dataset were not run.

## SMOTE baseline (`scripts/smote_baseline.py` -> `results/smote_baseline.csv`)
Own minimal SMOTE (imbalanced-learn is not in the pinned environment), 10% synthetic-to-real ratio. XGBoost + SMOTE PR-AUC 0.768, logistic regression + SMOTE 0.704, both below the main XGBoost (0.794). `scripts/make_protocol_figure.py` draws `paper/figures/protocol.pdf`.

## Feedback and delayed-sample aggregation (`scripts/feedback_delay.py` -> `results/feedback_delay.csv`)
Simulation after Dal Pozzolo et al. (2018) on the public data: 6 h rounds from 18 h, delayed classifier W (labels older than 6 h), feedback classifier F (labelled top-100 alerts of earlier rounds, simulated), aggregate AW. Result: AW Pk 0.452 / PR-AUC 0.772 vs W 0.450 / 0.776 vs no-delay upper bound 0.453 / 0.787; F alone 0.410 / 0.714. No gain from aggregation in this setting. Feedback is simulated; delay and horizon are short; Pk at k=100 has per-round ceilings of 0.27 to 0.69; card precision is not computable.

## Ensemble check (`scripts/ensemble.py` -> `results/ensemble.csv`)
Rank-average of XGBoost + random forest + logistic regression, fixed in advance and selected on validation: test PR-AUC 0.807 vs 0.789 for XGBoost (seed 0). Single seed, no significance test. Validation ranks logistic regression first and test ranks the random forest first, so single-model rankings are unstable.

## Training-length sweep (`scripts/training_length.py` -> `results/training_length.csv`)
Boosting rounds, trees and solver iterations up to 1,000 (seed 0), chosen on validation, never on test. XGBoost test PR-AUC 0.784 (100 rounds), 0.789 (300), 0.795 (600), 0.796 (1,000); histogram boosting 0.766 to 0.790 and still rising; random forest flat at about 0.812; logistic regression converged by 100 iterations. No meaningful gain from training longer.

## Reviewer-requested checks (`scripts/review_fixes.py` -> `results/review_fixes.csv`)
Tuned logistic regression (C chosen on validation), two simple rule baselines, a 5-seed and 1-hour-block paired bootstrap of the XGBoost vs logistic-regression PR-AUC difference, a count of exact duplicates between train and test, and a failure analysis of frauds missed at the validation-tuned threshold. Run: `python scripts/review_fixes.py`. Re-run from a fresh clone (pinned versions): the results file matched byte for byte.
