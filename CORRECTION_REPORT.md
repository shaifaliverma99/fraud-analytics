# Correction report, reviewer evaluation and submission checklist

Project: `shaifali/fraud-analytics` (card-fraud evaluation paper). Date of this round: 2026-12-20.
Original project backed up (unchanged) at `/tmp/claude-0/s/628912256920/scratchpad/backup_orig/fraud-analytics` (scratch area: copy it somewhere durable if you want to keep it).
Paper backups in `paper/`: `main.tex.prev4/5/6`, `main.pdf.prev2/3`, `refs.bib.prev`.

## 1. Issue list and status

| # | Class | Issue | Status |
|---|---|---|---|
| 1 | Critical | AI-use and funding statements are placeholders | OPEN. Authors chose to write these themselves |
| 2 | Critical | One dataset, one 48 h window, test window reused in every analysis; no untouched final test | OPEN. Needs a second time-stamped dataset (e.g. IEEE-CIS) or a later window. Not available here |
| 3 | Critical | Venue, template, page limit, declarations not chosen. Paper is now 8 pages | OPEN. Needs the venue |
| 4 | Critical | No formal similarity (iThenticate/Turnitin) report | OPEN. Needs the venue tool |
| 5 | Critical | Literature gap rests on few sources | PARTIAL. Added Sang 2026 and Uddin 2026 from abstracts. A third closest paper (preprints.org 202612.1494) could not be fetched (bot block). A systematic 2018-2026 search is still needed |
| 6 | Major | Explanation of high-cost threshold collapse was a guess ("frauds too small") | DONE. New analysis shows the guess was only partly right (see 2). Paper text corrected |
| 7 | Major | Was `Time` a model input? | DONE. Code check: features are V1-V28 + Amount. Paper now says so |
| 8 | Major | Table III/IV differences did not match the means | DONE. Not errors: Table III differences use seed-0 scores, Table IV uses a 5-seed averaged score vector (verified in `scripts/more_baselines.py`, `scripts/review_fixes.py`). Captions fixed |
| 9 | Major | Raw-data authenticity | DONE. CSV rebuilt from the repaired ARFF has SHA-256 `1700322b...6313026`, identical to the other copy; 284,807 rows, 492 frauds, 1,081 duplicate rows |
| 10 | Major | Feedback-aggregation (RQ5) has no CIs and is underpowered | OPEN. Paper wording already says inconclusive. Not re-run |
| 11 | Major | 13 of 14 references not checked against the claims they support | PARTIAL. Existence confirmed for [1], [5], [9] and the handbook [4] (details of the preliminary online version unchecked); others checked only by the earlier Crossref pass |
| 12 | Major | Two diverged copies of the project (`/workspace/fraud-analytics` and `/workspace/shaifali/fraud-analytics`) with different git history and README | OPEN. Decide which is canonical. All edits this round are in the `shaifali/` copy only |
| 13 | Minor | RQ4 bundles drift, label delay, evasion; evasion covers one feature | OPEN |
| 14 | Minor | RQ order does not lead with thresholds | OPEN |
| 15 | Minor | DOCX manuscript | NOT PRODUCED. No faithful IEEE LaTeX-to-DOCX path here; use the venue's Word template if it requires DOCX |
| 16 | Optional | Block-bootstrap intervals for the new expected-value rule; hardware and runtime; second dataset | OPEN |

## 2. Experiment run this round (the only new one)

Script: `scripts/cost_scale.py` and `scripts/cost_scale_ev.py`. Outputs (new files, existing results untouched): `results/cost_scale_*.csv`.
Run in a scratch copy of the project with the CSV rebuilt from the repaired ARFF. Same models and seeds (logistic regression, XGBoost seeds 0-2), same folds as `scripts/rolling_threshold.py`. Seeds are 3, not 5.

Findings (XGBoost, % of the ceiling sum(max(A - c, 0)) over test frauds):
- Main split, c = 50: 34% of test frauds exceed the cost but hold 85% of the fraud amount. The validation-tuned threshold recovers 16.6% of the ceiling; the expected-value rule (alert when Platt-calibrated p * Amount > c) recovers 69.7%.
- Main split, all c from 1 to 250: expected-value rule 68.7-78.9%; tuned threshold 4.7-71.9%.
- Rolling folds, c = 10: alerts 38-82 (expected-value) against 71-515 (tuned).
- Logistic regression benefits less (rolling mean 14% of the ceiling at c = 250).

Status: exploratory, no confidence intervals, test windows reused, costs assumed, 44 validation frauds for calibration. Stated in the paper.
Corrected earlier claim: the earlier draft text "partly because many frauds are small relative to the review cost" was not supported as the main cause and has been replaced.

Not re-run: every other experiment (earlier audit reports byte-identical reproduction of all 21 result CSVs).

## 3. Reproduction

```
python3 -m venv venv && . venv/bin/activate && pip install -r requirements.txt   # Python 3.12.3, pins in requirements.txt
# data: OpenML id 1597 -> data/raw/creditcard.arff ; the file must be 150.8 MB (an 82 MB copy is truncated)
python scripts/prepare_data.py            # arff -> csv; expect (284807, 31); SHA-256 1700322b...6313026
python scripts/<each script>.py           # existing run order in README.md; results/*.csv
python scripts/cost_scale.py              # new, several minutes
python scripts/cost_scale_ev.py           # new, several minutes
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```
Hardware and run times are not yet stated in the paper (the slowest existing script took about 40 minutes on a loaded 224-core machine).

## 4. Four-reviewer evaluation of the revised manuscript (my own, not independent)

- Reviewer 1, originality: contribution is an evaluation study on one old benchmark. Residual novelty is the threshold-fragility analysis and the amount-blind-threshold explanation. Both rest on one dataset. Concurrent work (Sang 2026, Uddin 2026, and an unread December 2026 preprint) overlaps the protocol themes. Risk: reject at a main technical track.
- Reviewer 2, methodology: sound and now better explained. The expected-value rule was added post hoc and calibrated on 44 frauds; it must be confirmed. Net-savings assumes a caught fraud saves its whole amount.
- Reviewer 3, experiments: honest limits, but 115 test frauds, one dataset, no untouched test set, 3-seed new analysis, no CIs on the new result, RQ5 underpowered.
- Reviewer 4, format and writing: clear and calibrated writing; placeholders remain, venue and template unchosen, no DOCX, similarity check not run.

## 5. Score (my assessment)

| Category | Marks | Max |
|---|---:|---:|
| Originality and novelty | 11 | 20 |
| Research methodology | 10 | 15 |
| Dataset and experimental design | 8 | 15 |
| Experimental result validity | 14 | 20 |
| Literature and references | 5 | 10 |
| Reproducibility | 8 | 10 |
| IEEE formatting and writing | 6 | 10 |
| **Total** | **62** | **100** |

**Decision: MAJOR CORRECTIONS STILL REQUIRED.**

## 6. Must resolve before submission
1. Replace the AI-use and funding placeholders (authors).
2. Second dataset or untouched later window; confirm the expected-value rule there.
3. Choose the venue; apply its template, page limit and declarations (paper is 8 pages now).
4. Run the venue's similarity check.
5. Systematic literature search 2018-2026; read the closest papers in full; verify that references support the claims made about them.
6. Decide the canonical project copy and reconcile the two.
7. Add run times and hardware; decide on RQ4 scope.

## 7. Update (2026-12-20, second pass)
- New: `scripts/cost_scale_ci.py` -> `results/cost_scale_ci.csv`. 1-hour block bootstrap (12 test blocks, B = 1000, XGBoost 3-seed ensemble, threshold and Platt calibrator fixed from validation). Expected-value rule minus tuned threshold, in points of the ceiling: c = 10: 3.3 (95% CI 0.4 to 9.2); c = 50: 53.6 (43.3 to 60.8); c = 100: 64.7 (50.9 to 79.6). Only 12 blocks and post-hoc rule choice: still exploratory.
- Paper: interval reported in Results; limitation 9 updated; RQ2 now asks why the threshold fails; evasion described as brief in RQ4.
- Backups: `paper/main.tex.prev7`, `paper/main.pdf.prev4`.
- Issue 13/14 in section 1: partly addressed (RQ wording); RQ numbering and the evasion section are unchanged.

## 8. IEEE-CIS second-dataset preparation (2026-12-20, third pass)
- New files: `scripts/ieeecis_pipeline.py`, `scripts/ieeecis_make_toy.py` (smoke test only), `PREREG_IEEECIS.md`, `README_IEEECIS.md`.
- Smoke-tested on a toy file reshaped from ULB (scratch only): dev and final stages run in about 20 s each, ID-like columns are excluded, the final-stage lock refuses a second run, a wrong CSV fails the schema check. One bug found and fixed (XGBoost `n_jobs=-1` oversubscribed a 224-core machine; now capped at 8).
- **No IEEE-CIS result exists.** Data must be downloaded by the authors from Kaggle (account and competition rules). Toy numbers must never be reported.
- Closes issue 2 (second dataset) only once the final stage has been run and reported as pre-specified.

## 9. Reference verification (2026-12-20, fourth pass)
Checked all 16 entries in `paper/refs.bib`.
- 11 entries with a DOI match Crossref on title, year, volume and pages (script: Crossref REST API, brace-aware BibTeX parser). One apparent flag, Gama 2014 "Art. 44" vs Crossref "1-37", is not an error: it is article 44 of 37 pages.
- Elkan 2001: pages 973--977 match the official IJCAI proceedings page; some listings give 973--978, so confirm against the printed first page before submission.
- Nguyen 2022 (PMLR 151, pp. 10067--10077), Le Borgne et al. handbook (authors, year, publisher, "preliminary version"), Uddin 2026 (arXiv:2604.14231) confirmed by web search or the arXiv abstract page.
- Entry key `lebichot2020domain` carries year 2019, which is correct (Crossref 2019); only the key name is old.
- STILL NOT VERIFIED: whether each cited paper supports the specific claim made about it. Only Dal Pozzolo 2018 was read against its claims; Sang 2026 and Uddin 2026 were read at abstract level only. This is the remaining open part of issue 11.
