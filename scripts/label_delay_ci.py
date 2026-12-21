"""Intervals and a size-matched control for the label-delay experiment (results/label_delay.csv).
Delay d: train on labels from [0, 36-d) h (the labels that would be known), score the test window (>=36 h).
Control 'recent': the same number of training hours, but the most recent ones, [d, 36) h, with no delay. Comparing 'delay d' with 'recent'
separates staleness from the smaller training set.
Scores = mean of 5 XGBoost seeds (one score vector per config). PR-AUC intervals: bootstrap of the 12 test hours as blocks, paired across configs."""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as ap
from scripts.cost_and_dedup_models import xgb
from src.data import load, temporal_split, FEATS

df = load(); tr, va, te = temporal_split(df); h = df.Time.values / 3600
yt = te.Class.values; hour = (te.Time.values // 3600).astype(int); hrs = np.unique(hour); idx = {x: np.where(hour == x)[0] for x in hrs}
def score(mask): 
    d = df[mask]; return np.mean([xgb(s).fit(d[FEATS], d.Class).predict_proba(te[FEATS])[:, 1] for s in range(5)], 0), int(d.Class.sum())
S, F = {}, {}
for d in [0, 6, 12, 24]:
    S[f"delay {d} h (train 0-{36-d} h)"], F[f"delay {d} h (train 0-{36-d} h)"] = score(h < 36 - d)
    if d: S[f"recent {36-d} h (train {d}-36 h, no delay)"], F[f"recent {36-d} h (train {d}-36 h, no delay)"] = score((h >= d) & (h < 36))
rng = np.random.default_rng(0); B = 1000; names = list(S); base = names[0]
boots = [np.concatenate([idx[x] for x in rng.choice(hrs, len(hrs))]) for _ in range(B)]
def stat(n, i): return ap(yt[i], S[n][i]) if yt[i].sum() else np.nan
pt = {n: ap(yt, S[n]) for n in names}; bs = {n: np.array([stat(n, i) for i in boots]) for n in names}
rows = []
for n in names:
    dd = bs[n] - bs[base]
    rows.append(dict(config=n, train_frauds=F[n], pr_auc=pt[n], lo=np.nanpercentile(bs[n], 2.5), hi=np.nanpercentile(bs[n], 97.5),
                     diff_vs_delay0=pt[n] - pt[base], diff_lo=np.nanpercentile(dd, 2.5), diff_hi=np.nanpercentile(dd, 97.5)))
R = pd.DataFrame(rows).round(3); pd.set_option("display.width", 250); print(R.to_string(index=False)); R.to_csv("results/label_delay_ci.csv", index=False)
