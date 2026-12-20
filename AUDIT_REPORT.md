# Audit of the card-fraud paper (fraud-analytics)

Date: 2026-12-19. Scope: `paper/main.tex` / `main.pdf`, `paper/refs.bib`, `scripts/`, `results/`, `models/`.
The EEG seizure project is a separate pass and is NOT covered here. Target venue: not specified, so the standard IEEE
conference template (`IEEEtran`, US Letter, two columns) was used as the preliminary reference.

## What was actually done (and what was not)
| Check | How | Status |
|---|---|---|
| Full pipeline re-run from the complete raw data | all 17 scripts in a scratch copy, pinned versions except scipy 1.15.3 vs 1.15.2 | DONE: all 21 result CSVs + 2 model files byte-identical to committed |
| Paper numbers vs CSVs and raw data | every table and in-text number | DONE: 2 errors found and fixed (0.794 -> 0.793; "about 230" -> "about 190 to 330") |
| Dataset facts | recomputed from the raw file: rows, frauds, split sizes, duplicates, prevalence | DONE |
| Raw data file | `data/raw/creditcard.arff` was truncated (82 MB of 150.8 MB) | FIXED; old file kept as `.truncated` |
| Bibliography details | Crossref for 9 DOIs; web lookup for 3 more; base paper read | DONE for 13 of 14 entries; `leborgne2022handbook` not checked |
| Base-paper Table III figures | extracted the paper PDF text and compared | DONE: all match (AW P_k 0.77/0.75, CP_k 0.37/0.35, AUC 0.94/0.94, AW-W 0.16/0.21, k=100) |
| Do cited papers support the claims made about them? | only the base paper was read | NOT DONE for the other 13 references |
| Formal plagiarism / similarity report | no tool, no database access | NOT DONE (see section "Academic integrity") |
| PDF layout | rendered pages; fonts embedded (no Type 3); margins; figures | DONE for pages 1 and 5 visually, all pages by script; one defect fixed (cut-off axis label in Fig. 3) |
| Venue-specific rules (page limit, copyright form, declarations) | venue unknown | NOT DONE |
| Literature search of 2018-2026 fraud literature | not performed for this paper | NOT DONE: the paper itself says its search was not exhaustive |

## Changes made during the audit
1. `refs.bib`: `lebichot2020domain` year 2019 and pages 78-88 (Crossref); `dalpozzolo2015calibrating` pages 159-166 and DOI; `elkan2001foundations` pages 973-977. Original kept as `refs.bib.orig`.
2. `main.tex`: AI-assistance / funding Disclosure section added (draft wording; authors must confirm); 0.794 -> 0.793 (2 places); workload sentence corrected; base-paper Table III settings (delta = 7 days, 15 days of transactions) added to the comparison caption; sentence added that the base paper points to the SSCI 2015 paper for the public part of its 2013 data.
3. `scripts/make_paper_figures.py`: Fig. 3 x-label was truncated at the page edge, now "6-hour block (h); training ends at 28 h"; Fig. 2 y-axis now says "(amount units)". Figures regenerated from the committed CSVs.
4. `README.md`: page count, disclosure status, planned items.
Backups: `paper/*.prev`, `*.prev2`, `*.orig`; old figure PDFs are in the scratch area only.

## Data leakage and validity (table)
| Check | Implementation evidence | Finding | Severity | Correction |
|---|---|---|---|---|
| Time-ordered split | `src/data.py:temporal_split` (train <28 h, val 28-36 h, test >=36 h); sizes recomputed: 153,944 / 38,287 / 92,576 | no overlap by construction | none | none |
| Thresholds / calibrators fitted on validation only | `scripts/` use `best_threshold(yv, ...)`; Platt fitted on validation | correct | none | none |
| Test window reused in many analyses | every script reads the test window | acknowledged in the paper; differences may be chance | medium | already stated; a second dataset or a fresh later window would fix it |
| PCA fitted by the data providers on the whole dataset | cannot be inspected | possible optimism; stated in the paper | medium, unresolvable | stated as a limitation |
| Exact duplicates across train/test | 310 test rows have a train copy, 0 are frauds | no label leakage | low | none |
| Bootstrap treats transactions as independent | `paired_bootstrap.py` | stated; 1-hour block bootstrap gives a similar interval | low | stated |
| Rolling folds overlap | `rolling_threshold.py` | stated | low | stated |
| Only 44 validation / 115 test frauds | counts verified | wide uncertainty on all model comparisons | high for any ranking claim | the paper already refuses to rank models |

## Reviewer reports
**Reviewer 1: novelty and literature.** Strengths: no novelty claim is made; the paper says it has not searched exhaustively. Weaknesses: the contribution is an evaluation study on one old public dataset; the gap statement ("none of the sources we cite measures ...") is true only for a small cited set (14 references), so it carries little weight; no 2018-2026 fraud-detection literature on threshold stability, calibration or drift was surveyed; related work leans on one base paper. Mandatory: either run a real literature search or drop the gap claim. Rejection risk: "incremental, small scope".

**Reviewer 2: technical quality.** Strengths: simple, correct pipeline; net-savings equation is consistent with the code; models are standard and the settings are listed. Weaknesses: our own SMOTE implementation; review cost 10 is assumed; XGBoost weight 20 and other settings were not tuned jointly with the metrics; calibration and drift analyses use one seed or one window. Mandatory: state which numbers use one seed (partly done). Concern: PSI thresholds on a 48 h window conflate drift with time of day (stated).

**Reviewer 3: experimental quality.** Strengths: temporal split, validation-only tuning, bootstrap intervals, duplicates check, full re-run reproduces byte for byte. Weaknesses: one dataset, 115 test frauds, 44 validation frauds, and the test window is used throughout, so there is no untouched final test; no second dataset; no card-level evaluation (impossible with the public data). Mandatory: a second dataset or a clearly labelled "exploratory" framing. Rejection reason: results may not generalise.

**Reviewer 4: paper quality.** Strengths: clear writing, limitations stated, tables consistent with the CSVs. Weaknesses: 250-word abstract (long but within the usual 250 limit); AI-assisted prose and the disclosure wording is still a draft; author block unconfirmed; no venue chosen so the page limit and the declarations are unchecked; Table captions and Fig. 3 top-panel shading not fully explained. Mandatory: finalise disclosure, choose a venue and re-check its limits.

## Academic integrity
No formal similarity report exists. A manual read found the text to be the project's own prose with citations at the places where related work is described. That is a preliminary similarity-risk review only; it is NOT a plagiarism check and says nothing about similarity scores. Run the venue's required similarity tool (for example iThenticate through the conference) before submission. The base paper's figures are not reused; the comparison table in our paper quotes numbers from its Table III with attribution.

## Reproducibility checklist
- [x] Dataset acquisition command in README (the download was truncated in the working folder; now fixed)
- [x] Pinned dependencies (`requirements.txt`; Python 3.12.3)
- [x] Fixed seeds; scripts listed in run order
- [x] Re-run reproduced all result files byte for byte
- [x] Model stored as JSON with a model card
- [ ] Hardware / run times not stated in the paper (slowest script about 40 minutes on a heavily loaded 224-core machine)
- [ ] No automated check that the paper's numbers equal the CSVs (done by hand here)

## Unresolved issues
1. Support of 13 of 14 cited papers for the claims made about them: not verified.
2. `leborgne2022handbook` details: not verified.
3. Disclosure wording, funding statement and the author block: need the authors' confirmation.
4. Venue not chosen; page limit, copyright form and declarations unchecked.
5. No formal similarity report.
6. No second dataset; the test window was reused in every analysis.
7. Literature gap statement rests on a small cited set.

## Decision
**DECISION C: MAJOR REVISION REQUIRED.** No result was found to be wrong or fabricated: the numbers reproduce exactly and the paper states its limits honestly. The paper is not ready because the contribution is a single-dataset evaluation with 115 test frauds and no untouched test set, the literature gap is unsupported beyond 14 references, and several critical checks (cited-paper support, venue rules, similarity report, authors' confirmation of the disclosure) are still open. A high score does not override these.

## Score (100)
| Criterion | Max | Score | Evidence |
|---|---|---|---|
| Research novelty | 20 | 6 | no novelty claim; evaluation study; gap rests on 14 references |
| Technical correctness | 20 | 16 | pipeline and numbers reproduce exactly; 2 text errors fixed; assumed review cost, one-seed parts |
| Experimental validity | 20 | 12 | clean temporal split and no label leakage found; one dataset, small counts, test reused |
| Literature and references | 15 | 8 | 13 of 14 entries checked; claim support unverified; search not exhaustive |
| Reproducibility | 10 | 9 | byte-identical re-run; hardware / run time not reported |
| IEEE paper quality | 10 | 7 | clean build, embedded fonts, one figure defect fixed; venue unknown |
| Academic integrity and transparency | 5 | 3 | limits and AI use disclosed in draft; no similarity report; disclosure unconfirmed |
| **Total** | **100** | **61** | |
