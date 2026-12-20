"""Cost-scaled threshold analysis (RQ2): separates 'unstable optimiser' from 'few frauds are worth reviewing'.

A fraud of amount A is only worth an alert if A > c (the review cost). The best any detector can do at cost c is
CEILING(c) = sum over test frauds of max(A - c, 0): alert exactly the frauds worth reviewing and nothing else.
For each cost c and window we report
  * share of frauds with Amount > c            (how many frauds are economically recoverable)
  * ceiling as % of the total fraud amount     (how much is recoverable at all)
  * validation-tuned net savings as % of the ceiling, and the alert count (main split and the 4 rolling folds).
No new model settings: same models, features, folds and threshold search as scripts/rolling_threshold.py."""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from scripts.cost_and_dedup_models import xgb, lr
from src.data import load, temporal_split, FEATS
from src.evaluate import best_threshold, net_savings

COSTS = [1, 5, 10, 25, 50, 100, 250]
FOLDS = [("main", 28, 36, 48.01), ("f1", 20, 28, 36), ("f2", 24, 32, 40), ("f3", 28, 36, 44), ("f4", 32, 40, 48)]
SEEDS = [0, 1, 2]
df = load(); h = df.Time / 3600
fa = df[df.Class == 1].Amount.values
print("fraud amount: n=%d total=%.0f median=%.2f mean=%.2f p75=%.2f p90=%.2f" % (
    len(fa), fa.sum(), np.median(fa), fa.mean(), np.percentile(fa, 75), np.percentile(fa, 90)))

rows = []
for name, a, b, c in FOLDS:
    tr, va, te = df[h < a], df[(h >= a) & (h < b)], df[(h >= b) & (h < c)]
    yv, av, yt, at = va.Class.values, va.Amount.values, te.Class.values, te.Amount.values
    ta = at[yt == 1]
    models = {"logreg": lr().fit(tr[FEATS], tr.Class)}
    for s in SEEDS: models[f"xgb{s}"] = xgb(s).fit(tr[FEATS], tr.Class)
    scores = {m: (mod.predict_proba(va[FEATS])[:, 1], mod.predict_proba(te[FEATS])[:, 1]) for m, mod in models.items()}
    for cost in COSTS:
        ceiling = float(np.maximum(ta - cost, 0).sum())
        base = dict(window=name, review_cost=cost, test_frauds=int(yt.sum()), val_frauds=int(yv.sum()),
                    share_frauds_gt_cost=float((ta > cost).mean()), n_frauds_gt_cost=int((ta > cost).sum()),
                    fraud_amount_total=float(ta.sum()), ceiling=ceiling, ceiling_pct_of_amount=100 * ceiling / ta.sum())
        for m, (sv, st) in scores.items():
            thr = best_threshold(yv, sv, av, cost)
            ns = net_savings(yt, st, at, thr, cost)
            rows.append({**base, "model": m.rstrip("0123456789") if m != "logreg" else m,
                         "seed": int(m[-1]) if m != "logreg" else 0,
                         "alerts": int((st >= thr).sum()), "net_tuned": ns,
                         "tuned_pct_of_ceiling": 100 * ns / ceiling if ceiling > 0 else np.nan})
    print("done", name, flush=True)

R = pd.DataFrame(rows); R.to_csv("results/cost_scale_raw.csv", index=False)
D = R.drop_duplicates(["window", "review_cost"])[["window", "review_cost", "test_frauds", "n_frauds_gt_cost",
        "share_frauds_gt_cost", "fraud_amount_total", "ceiling", "ceiling_pct_of_amount"]]
D.round(3).to_csv("results/cost_scale_ceiling.csv", index=False)
S = R.groupby(["window", "model", "review_cost"]).agg(alerts_min=("alerts", "min"), alerts_max=("alerts", "max"),
        net_tuned=("net_tuned", "mean"), tuned_pct_of_ceiling=("tuned_pct_of_ceiling", "mean")).round(1).reset_index()
S.to_csv("results/cost_scale_summary.csv", index=False)
pd.set_option("display.width", 200)
print("\nCEILING (main split test window and rolling folds)"); print(D.round(3).to_string(index=False))
print("\nTUNED vs CEILING (mean over seeds for xgb)"); print(S.to_string(index=False))
