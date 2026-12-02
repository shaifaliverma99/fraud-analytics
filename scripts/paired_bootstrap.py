"""Paired bootstrap: is XGBoost really better than logistic regression on the same test transactions?
Resamples test transactions with replacement (same indices for both models) and reports the metric difference."""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from scripts.cost_and_dedup_models import xgb, lr
from src.data import load, temporal_split, FEATS
from src.evaluate import recall_at_budget

B = 2000
df = load(); tr, va, te = temporal_split(df)
y, amt = te.Class.values, te.Amount.values
s_lr = lr().fit(tr[FEATS], tr.Class).predict_proba(te[FEATS])[:, 1]
s_xg = xgb(0).fit(tr[FEATS], tr.Class).predict_proba(te[FEATS])[:, 1]

METRICS = {"pr_auc": lambda y, s, a: average_precision_score(y, s),
           "roc_auc": lambda y, s, a: roc_auc_score(y, s),
           "recall_at_0p5pct": lambda y, s, a: recall_at_budget(y, s, a, 0.005)[0]}
rng = np.random.default_rng(0); n = len(y); rows = []
draws = {m: [] for m in METRICS}
for _ in range(B):
    i = rng.integers(0, n, n)
    if y[i].sum() == 0: continue
    for m, f in METRICS.items():
        draws[m].append(f(y[i], s_xg[i], amt[i]) - f(y[i], s_lr[i], amt[i]))
for m, f in METRICS.items():
    d = np.array(draws[m]); lo, hi = np.percentile(d, [2.5, 97.5])
    rows.append(dict(metric=m, xgb=f(y, s_xg, amt), logreg=f(y, s_lr, amt), diff=f(y, s_xg, amt) - f(y, s_lr, amt),
                     ci_lo=lo, ci_hi=hi, p_diff_le_0=float((d <= 0).mean()), n_boot=len(d)))
R = pd.DataFrame(rows).round(4)
print("Paired bootstrap, XGBoost (seed 0) minus logistic regression, temporal test (%d frauds)" % int(y.sum()))
print(R.to_string(index=False)); R.to_csv("results/paired_bootstrap.csv", index=False)
