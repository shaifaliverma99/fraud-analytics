"""Expected-value alert rule vs validation-tuned score threshold (RQ2 follow-up, exploratory).
Rule: alert when p_hat * Amount > c, with p_hat = Platt-calibrated score (calibrator fitted on the validation window only).
No threshold is tuned, so it has nothing to be unstable. Same models, folds and seeds as scripts/cost_scale.py.
Reported as % of the CEILING sum(max(A - c, 0)) over test frauds. Test windows are reused across analyses (see paper)."""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from scripts.cost_and_dedup_models import xgb, lr
from src.data import load, FEATS
from src.evaluate import best_threshold, net_savings

COSTS = [1, 5, 10, 25, 50, 100, 250]
FOLDS = [("main", 28, 36, 48.01), ("f1", 20, 28, 36), ("f2", 24, 32, 40), ("f3", 28, 36, 44), ("f4", 32, 40, 48)]
SEEDS = [0, 1, 2]
df = load(); h = df.Time / 3600; rows = []
logit = lambda p: np.log(np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9)))
for name, a, b, c in FOLDS:
    tr, va, te = df[h < a], df[(h >= a) & (h < b)], df[(h >= b) & (h < c)]
    yv, av, yt, at = va.Class.values, va.Amount.values, te.Class.values, te.Amount.values; ta = at[yt == 1]
    models = {"logreg": lr().fit(tr[FEATS], tr.Class)}
    for s in SEEDS: models[f"xgb{s}"] = xgb(s).fit(tr[FEATS], tr.Class)
    for m, mod in models.items():
        sv, st = mod.predict_proba(va[FEATS])[:, 1], mod.predict_proba(te[FEATS])[:, 1]
        platt = LogisticRegression(C=1e6, max_iter=1000).fit(logit(sv).reshape(-1, 1), yv)
        pt = platt.predict_proba(logit(st).reshape(-1, 1))[:, 1]
        for cost in COSTS:
            ceiling = float(np.maximum(ta - cost, 0).sum()); alert = pt * at > cost
            ns_ev = float(at[alert & (yt == 1)].sum() - cost * alert.sum())
            thr = best_threshold(yv, sv, av, cost); ns_thr = net_savings(yt, st, at, thr, cost)
            rows.append(dict(window=name, model="logreg" if m == "logreg" else "xgb", seed=0 if m == "logreg" else int(m[-1]),
                             review_cost=cost, ceiling=ceiling, alerts_ev=int(alert.sum()), net_ev=ns_ev,
                             ev_pct_ceiling=100 * ns_ev / ceiling, alerts_thr=int((st >= thr).sum()), net_thr=ns_thr,
                             thr_pct_ceiling=100 * ns_thr / ceiling))
    print("done", name, flush=True)
R = pd.DataFrame(rows); R.to_csv("results/cost_scale_ev_raw.csv", index=False)
S = R.groupby(["window", "model", "review_cost"]).agg(alerts_ev_min=("alerts_ev", "min"), alerts_ev_max=("alerts_ev", "max"),
        ev_pct=("ev_pct_ceiling", "mean"), alerts_thr_min=("alerts_thr", "min"), alerts_thr_max=("alerts_thr", "max"),
        thr_pct=("thr_pct_ceiling", "mean")).round(1).reset_index()
S.to_csv("results/cost_scale_ev_summary.csv", index=False)
# average over the 4 rolling folds
F = R[R.window != "main"].groupby(["model", "review_cost"]).agg(ev_pct=("ev_pct_ceiling", "mean"), thr_pct=("thr_pct_ceiling", "mean"),
        ev_alerts_min=("alerts_ev", "min"), ev_alerts_max=("alerts_ev", "max"),
        thr_alerts_min=("alerts_thr", "min"), thr_alerts_max=("alerts_thr", "max")).round(1).reset_index()
F.to_csv("results/cost_scale_ev_rolling_mean.csv", index=False)
pd.set_option("display.width", 200)
print("\nMAIN SPLIT"); print(S[S.window == "main"].drop(columns="window").to_string(index=False))
print("\nROLLING FOLDS (mean over 4 folds)"); print(F.to_string(index=False))
