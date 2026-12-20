"""Block-bootstrap intervals for the expected-value (EV) rule vs the validation-tuned threshold (main split, XGBoost).
Scores are the average of 3 XGBoost seeds (one ensemble score vector, as in scripts/review_fixes.py). The threshold and the Platt
calibrator are fixed from validation; only the TEST window is resampled, in 1-hour blocks (keeps dependence within an hour).
Statistic: net savings as % of the ceiling sum(max(A - c, 0)) over the resampled test frauds; also the EV-minus-tuned difference."""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from scripts.cost_and_dedup_models import xgb
from src.data import load, temporal_split, FEATS
from src.evaluate import best_threshold

COSTS = [10, 50, 100]; B = 1000
df = load(); tr, va, te = temporal_split(df)
logit = lambda p: np.log(np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9)))
ms = [xgb(s).fit(tr[FEATS], tr.Class) for s in range(3)]
sv = np.mean([m.predict_proba(va[FEATS])[:, 1] for m in ms], axis=0); st = np.mean([m.predict_proba(te[FEATS])[:, 1] for m in ms], axis=0)
yv, av, yt, at = va.Class.values, va.Amount.values, te.Class.values, te.Amount.values
pt = LogisticRegression(C=1e6, max_iter=1000).fit(logit(sv).reshape(-1, 1), yv).predict_proba(logit(st).reshape(-1, 1))[:, 1]
hour = (te.Time.values // 3600).astype(int); hrs = np.unique(hour); idx = {h: np.where(hour == h)[0] for h in hrs}
rng = np.random.default_rng(0); out = []
for c in COSTS:
    thr = best_threshold(yv, sv, av, c); a_thr = st >= thr; a_ev = pt * at > c
    def pct(i, alert):
        y, a, al = yt[i], at[i], alert[i]; ceil = np.maximum(a[y == 1] - c, 0).sum()
        return 100 * (a[al & (y == 1)].sum() - c * al.sum()) / ceil if ceil > 0 else np.nan
    full = np.arange(len(yt)); pe, pth = pct(full, a_ev), pct(full, a_thr)
    d = []
    for _ in range(B):
        i = np.concatenate([idx[h] for h in rng.choice(hrs, len(hrs))]); d.append((pct(i, a_ev), pct(i, a_thr)))
    d = np.array(d); diff = d[:, 0] - d[:, 1]
    out.append(dict(review_cost=c, alerts_ev=int(a_ev.sum()), alerts_tuned=int(a_thr.sum()), ev_pct=pe, ev_lo=np.nanpercentile(d[:, 0], 2.5),
                    ev_hi=np.nanpercentile(d[:, 0], 97.5), tuned_pct=pth, tuned_lo=np.nanpercentile(d[:, 1], 2.5), tuned_hi=np.nanpercentile(d[:, 1], 97.5),
                    diff=pe - pth, diff_lo=np.nanpercentile(diff, 2.5), diff_hi=np.nanpercentile(diff, 97.5), frac_ev_better=float(np.mean(diff > 0))))
R = pd.DataFrame(out).round(2); R.to_csv("results/cost_scale_ci.csv", index=False)
pd.set_option("display.width", 220); print("test hours:", len(hrs), " B =", B); print(R.to_string(index=False))
