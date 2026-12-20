# Pre-registration: IEEE-CIS replication (written 2026-12-20, before any IEEE-CIS result was seen)

Purpose: the ULB results were explored repeatedly on one test window, and the expected-value (EV) rule was added after seeing the
threshold results. This file fixes the IEEE-CIS questions, metrics and decision rules in advance so the second dataset is a real test.
Disclosure: the hypotheses below come from the ULB results, which the authors have seen. The IEEE-CIS data have not been opened by
the person or tool that wrote this file. Only a toy file reshaped from ULB was used to check that the code runs (never reported).

## Fixed protocol (see `scripts/ieeecis_pipeline.py`, sha256 recorded in `results/ieeecis/FINAL.lock` when the final stage runs)
- Data: Kaggle IEEE-CIS `train_transaction.csv` only (no identity table). Check the competition rules permit this use and cite the dataset as the rules require.
- Windows by fraction of the TransactionDT span: train <0.60, validation 0.60-0.80, test >=0.80. Rolling folds: (a, a+0.15, a+0.30) for a = .40, .50, .60, .70.
- Features: TransactionAmt, C*, D*, V*, dist1, dist2. No card/address/e-mail/categorical columns. TransactionDT is never a feature.
- Models: logistic regression and XGBoost (3 seeds + their average score). XGBoost class weight = round(sqrt(neg/pos)) from training only.
- Stage `dev` (train/validation, folds 1-2) may be used to debug and to set nothing that touches the test window. Stage `final` is run once.
- Anything changed after the final stage is run must be listed under "Deviations" below, with the reason.

## Hypotheses and decision rules
- **H1 (primary).** At review cost c = q50 (median training-fraud amount), the expected-value rule recovers more of the achievable savings than the validation-tuned score threshold. Statistic: `ev_minus_tuned` for model `xgb_ens`, cost label `q50`, window `main_test`, in points of the ceiling. Supported if the 95% day-block bootstrap interval lies above 0. Contradicted if it lies below 0. Otherwise inconclusive.
- **H2.** Across the two final rolling folds, the tuned threshold's alert counts vary more (max/min ratio) than the EV rule's at c = q50 and c = q75 for `xgb_ens`. Descriptive, no test.
- **H3.** The XGBoost-minus-logistic-regression PR-AUC difference (`pr_auc` row in `final_ci.csv`): no direction predicted. Report the interval whichever way it falls.
- **H4.** Platt scaling lowers the Brier score and leaves PR-AUC unchanged (`brier_platt` < `brier_raw`, `pr_auc_platt` = `pr_auc` up to ties). Descriptive.
- **H5.** A random stratified split gives a higher XGBoost PR-AUC than the time-ordered split (`random_control` vs `main_test`). Descriptive, one seed.

## Reporting rules
- Report every hypothesis above whatever the outcome, in the paper, including a contradicted or inconclusive H1.
- Report both absolute-cost and quantile-cost rows. Do not select the cost that looks best.
- If H1 is not supported, change the paper's EV claim from "exploratory evidence" to "not replicated".
- Do not use the test window to choose features, thresholds, calibrators, class weights or hyperparameters.

## Deviations (fill in if anything changes after the final stage)
(none yet)
