# Running the IEEE-CIS replication

Status: code written and smoke-tested on a toy file reshaped from ULB (checks that it runs, not that it is right on real data). **No IEEE-CIS result exists yet.** Read `PREREG_IEEECIS.md` first.

## 1. Get the data (needs your own Kaggle account)
1. Create a Kaggle account, open the competition page "IEEE-CIS Fraud Detection", and accept the competition rules (required for download). Read the rules on permitted use and on how to cite.
2. `pip install kaggle`, put your API token in `~/.kaggle/kaggle.json` (never commit it or paste it into a chat), then:
   `kaggle competitions download -c ieee-fraud-detection -f train_transaction.csv.zip -p data/raw/ieeecis && unzip data/raw/ieeecis/train_transaction.csv.zip -d data/raw/ieeecis`
   (`data/raw/` is git-ignored.) Expected: about 590,540 rows, about 3.5% fraud, TransactionDT spanning about 182 days. If the file differs, the script's schema check will stop with a message; do not edit the script to make it run.

## 2. Run (same Python environment as the ULB work, `requirements.txt`)
```
python scripts/ieeecis_pipeline.py --data data/raw/ieeecis/train_transaction.csv --stage dev   --out results/ieeecis
# look at dev_*.csv; fix bugs only. Do not tune on the test window.
python scripts/ieeecis_pipeline.py --data data/raw/ieeecis/train_transaction.csv --stage final --out results/ieeecis --boot 1000 --seeds 5
```
The final stage writes `results/ieeecis/FINAL.lock` and refuses to run again without `--force` (which is logged). Defaults use 3 seeds and 300 bootstrap resamples. XGBoost threads are capped at 8.
Memory: roughly 3-6 GB for the numeric columns. Expect minutes to tens of minutes per stage.

## 3. Outputs (`results/ieeecis/{dev,final}_*.csv`)
- `*_metrics.csv`: PR-AUC with day-block interval, ROC-AUC, recall at 1% and 5% alert budgets, Brier score raw and Platt, mean predicted probability, per window and model.
- `*_cost.csv`: per window, model and review cost (absolute and fraud-amount quantiles): share of frauds above the cost, ceiling, alerts and % of the ceiling for the tuned threshold and for the expected-value rule.
- `*_ci.csv`: expected-value-minus-tuned difference with day-block bootstrap interval, and the XGBoost-minus-logistic-regression PR-AUC difference.

## 4. After running
Fill the table in `PREREG_IEEECIS.md` ("Deviations"), then add a second-dataset section to the paper reporting H1-H5 as pre-specified. Do not report toy-file numbers.

## Known limitations of this setup
- Numeric columns only; card, address and e-mail fields are excluded on purpose (ULB parity). `--include-ids` adds card1-3, card5, addr1-2 and can introduce card-level leakage through repeated cards.
- Time-ordered splits by fraction of the span, with an adjacent-day boundary; transactions from the same card can appear on both sides because card IDs are not used for splitting.
- IEEE-CIS amounts are on a different scale, hence the quantile-based costs; absolute costs are still reported.
- The `dev` main-window row evaluates on validation using a calibrator and threshold also fitted on validation, so it is optimistic. It is a debugging aid only.
