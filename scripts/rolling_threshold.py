"""Rolling-window threshold test: tune the net-savings threshold on a validation window, apply to the next window.
Four folds slide forward in time; compares the validation-tuned threshold with an oracle (tuned on the test window)
and with a fixed top-0.5% alert budget. Test windows of neighbouring folds overlap, so folds are not independent."""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from scripts.cost_and_dedup_models import xgb, lr
from src.data import load, FEATS
from src.evaluate import best_threshold, net_savings

COSTS = [1, 5, 10, 25, 50, 100]
FOLDS = [(20, 28, 36), (24, 32, 40), (28, 36, 44), (32, 40, 48)]   # train end, val end, test end (hours)
df = load(); h = df.Time / 3600; rows = []
for (a, b, c) in FOLDS:
    tr, va, te = df[h < a], df[(h >= a) & (h < b)], df[(h >= b) & (h < c + 1e-9)]
    yv, av, yt, at = va.Class.values, va.Amount.values, te.Class.values, te.Amount.values
    for name in ["logreg", "xgb0", "xgb1", "xgb2"]:
        m = (lr() if name == "logreg" else xgb(int(name[-1]))).fit(tr[FEATS], tr.Class)
        sv, st = m.predict_proba(va[FEATS])[:, 1], m.predict_proba(te[FEATS])[:, 1]
        budget_thr = np.sort(st)[::-1][max(1, int(round(0.005 * len(st)))) - 1]
        for cost in COSTS:
            thr = best_threshold(yv, sv, av, cost); orc = best_threshold(yt, st, at, cost)
            rows.append(dict(fold=f"train<{a}h val {a}-{b}h test {b}-{c}h", model=name.rstrip("012") if name != "logreg" else name,
                             seed=0 if name == "logreg" else int(name[-1]), review_cost=cost,
                             val_frauds=int(yv.sum()), test_frauds=int(yt.sum()),
                             alerts=int((st >= thr).sum()), net_tuned=net_savings(yt, st, at, thr, cost),
                             net_oracle=net_savings(yt, st, at, orc, cost),
                             net_budget=net_savings(yt, st, at, budget_thr, cost)))
R = pd.DataFrame(rows); R.to_csv("results/rolling_threshold_raw.csv", index=False)
R["regret"] = R.net_oracle - R.net_tuned
S = R.groupby(["model", "review_cost"]).agg(alerts_min=("alerts", "min"), alerts_max=("alerts", "max"),
        net_tuned=("net_tuned", "mean"), net_oracle=("net_oracle", "mean"), net_budget=("net_budget", "mean"),
        regret=("regret", "mean"), tuned_beats_budget=("net_tuned", lambda s: 0)).drop(columns="tuned_beats_budget").round(1)
# fraction of (fold, seed) runs where the tuned threshold beat the fixed budget
W = R.assign(win=R.net_tuned > R.net_budget).groupby(["model", "review_cost"]).win.mean().round(2)
S["frac_tuned_beats_budget"] = W
print("Rolling-window threshold test (mean over 4 folds [x3 seeds for xgb])"); print(S.to_string()); S.to_csv("results/rolling_threshold.csv")
print("\nPer-fold fraud counts:"); print(R.drop_duplicates("fold")[["fold", "val_frauds", "test_frauds"]].to_string(index=False))
