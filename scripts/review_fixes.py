"""Reviewer-requested checks: train/test duplicates, tuned LR, simple rule baseline,
multi-seed + time-block paired bootstrap, and failure analysis of missed frauds. All selection on validation only."""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scripts.cost_and_dedup_models import xgb, lr
from src.data import load, temporal_split, FEATS

df = load(); tr, va, te = temporal_split(df)
out = {}
# 1. exact duplicates across splits
key = lambda d: d[FEATS].round(6).astype(str).agg("|".join, axis=1)
ktr = set(key(tr)); kte = key(te)
dup = kte.isin(ktr)
out["test_rows_with_exact_copy_in_train"] = int(dup.sum())
out["test_frauds_with_exact_copy_in_train"] = int(te.Class[dup.values].sum())
# 2. tuned LR (C chosen on validation PR-AUC)
best = None
for C in [0.001, 0.01, 0.1, 1, 10, 100]:
    m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000, class_weight="balanced")).fit(tr[FEATS], tr.Class)
    v = average_precision_score(va.Class, m.predict_proba(va[FEATS])[:, 1])
    if best is None or v > best[0]: best = (v, C, m)
s_lrt = best[2].predict_proba(te[FEATS])[:, 1]
out["tuned_lr_C"] = best[1]; out["tuned_lr_val_pr_auc"] = round(best[0], 4)
out["tuned_lr_test_pr_auc"] = round(average_precision_score(te.Class, s_lrt), 4)
# 3. simple rule: score = |V14| (single most separating feature picked on TRAIN by univariate PR-AUC), and amount rule
uni = {f: max(average_precision_score(tr.Class, tr[f]), average_precision_score(tr.Class, -tr[f])) for f in FEATS}
f0 = max(uni, key=uni.get); sign = 1 if average_precision_score(tr.Class, tr[f0]) >= average_precision_score(tr.Class, -tr[f0]) else -1
out["rule_best_single_feature"] = f0
out["rule_single_feature_test_pr_auc"] = round(average_precision_score(te.Class, sign * te[f0]), 4)
out["rule_amount_test_pr_auc"] = round(average_precision_score(te.Class, te.Amount), 4)
# 4. paired bootstrap: 5 XGB seeds averaged score vs LR; iid and 1-hour time blocks
s_lr = lr().fit(tr[FEATS], tr.Class).predict_proba(te[FEATS])[:, 1]
s_x = np.mean([xgb(s).fit(tr[FEATS], tr.Class).predict_proba(te[FEATS])[:, 1] for s in range(5)], axis=0)
y = te.Class.values; blk = (te.Time.values // 3600).astype(int); ub = np.unique(blk)
idx_by = {b: np.where(blk == b)[0] for b in ub}
rng = np.random.default_rng(0); d_iid, d_blk = [], []
for _ in range(1000):
    i = rng.integers(0, len(y), len(y))
    if y[i].sum(): d_iid.append(average_precision_score(y[i], s_x[i]) - average_precision_score(y[i], s_lr[i]))
    j = np.concatenate([idx_by[b] for b in rng.choice(ub, len(ub))])
    if y[j].sum(): d_blk.append(average_precision_score(y[j], s_x[j]) - average_precision_score(y[j], s_lr[j]))
pt = average_precision_score(y, s_x) - average_precision_score(y, s_lr)
out["xgb5_minus_lr_pr_auc"] = round(pt, 4)
out["ci_iid"] = [round(v, 4) for v in np.percentile(d_iid, [2.5, 97.5])]
out["ci_time_block_1h"] = [round(v, 4) for v in np.percentile(d_blk, [2.5, 97.5])]
# 5. failure analysis: frauds missed by validation-tuned threshold (cost 10) with the 5-seed XGB score
def ns(s, d, thr): a = s >= thr; return d.Amount.values[a & (d.Class.values == 1)].sum() - 10 * a.sum()
sv = np.mean([xgb(s).fit(tr[FEATS], tr.Class).predict_proba(va[FEATS])[:, 1] for s in range(5)], axis=0)
cand = np.unique(np.quantile(sv, np.linspace(0.9, 0.99999, 400)))
thr = max(cand, key=lambda t: ns(sv, va, t))
miss = (s_x < thr) & (y == 1); hit = (s_x >= thr) & (y == 1)
out["failure_thr"] = round(float(thr), 4); out["missed"] = int(miss.sum()); out["caught"] = int(hit.sum())
A = te.Amount.values
out["amount_median_missed"] = round(float(np.median(A[miss])), 2); out["amount_median_caught"] = round(float(np.median(A[hit])), 2)
out["amount_missed_total"] = round(float(A[miss].sum()), 2); out["amount_caught_total"] = round(float(A[hit].sum()), 2)
out["score_median_missed"] = round(float(np.median(s_x[miss])), 4)
out["missed_with_score_ge_0.1"] = int((s_x[miss] >= 0.1).sum())
out["hour_missed"] = np.histogram(te.Time.values[miss] / 3600, bins=[36, 40, 44, 48.01])[0].tolist()
# nearest training fraud distance (standardised), missed vs caught
sc = StandardScaler().fit(tr[FEATS]); F = sc.transform(tr[tr.Class == 1][FEATS]); T = sc.transform(te[FEATS])
nn = np.sqrt(((T[:, None, :] - F[None, :, :]) ** 2).sum(-1)).min(1) if len(T) * len(F) < 3e7 else None
if nn is None:
    nn = np.array([np.sqrt(((F - t) ** 2).sum(1)).min() for t in T[miss | hit]]); m_ = miss[miss | hit]
    out["nn_dist_train_fraud_missed_median"] = round(float(np.median(nn[m_])), 2); out["nn_dist_train_fraud_caught_median"] = round(float(np.median(nn[~m_])), 2)
else:
    out["nn_dist_train_fraud_missed_median"] = round(float(np.median(nn[miss])), 2); out["nn_dist_train_fraud_caught_median"] = round(float(np.median(nn[hit])), 2)
pd.Series(out).to_csv("results/review_fixes.csv", header=["value"]); print(pd.Series(out).to_string())
