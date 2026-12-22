"""Block-bootstrap intervals for results/cost_sensitivity.csv (net savings vs review cost, logreg vs XGBoost).
Same models and threshold rule as scripts/cost_and_dedup.py: logreg seed 0, XGBoost mean of 5 seeds; threshold re-tuned on VALIDATION for each
review cost and then FIXED. Only the TEST window is resampled, in 1-hour blocks (12 blocks, keeps within-hour dependence), B = 1000.
Each draw: net savings of logreg, net savings of XGBoost averaged over its 5 seeds (as in the table), and their paired difference.
Intervals reflect test-window sampling only; they do not include the variation of the validation-tuned threshold (44 validation frauds)."""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from src.data import load, temporal_split, FEATS
from src.evaluate import best_threshold

def xgb(seed): return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,   # as in cost_and_dedup.py
                                    scale_pos_weight=20, random_state=seed, n_jobs=8, eval_metric="aucpr")
def lr(): return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
SEEDS = range(5)
df = load(); tr, va, te = temporal_split(df)
yv, av, yt, at = va.Class.values, va.Amount.values, te.Class.values, te.Amount.values

COSTS = [1, 5, 10, 25, 50, 100, 250]; B = 1000
hour = (te.Time.values // 3600).astype(int); hrs = np.unique(hour); idx = {h: np.where(hour == h)[0] for h in hrs}
models = {"logreg": [lr().fit(tr[FEATS], tr.Class)], "xgb": [xgb(s).fit(tr[FEATS], tr.Class) for s in SEEDS]}
alerts = {}   # (model, cost) -> list of boolean alert vectors on test (one per seed)
for name, ms in models.items():
    for m in ms:
        sv, st = m.predict_proba(va[FEATS])[:, 1], m.predict_proba(te[FEATS])[:, 1]
        for c in COSTS: alerts.setdefault((name, c), []).append(st >= best_threshold(yv, sv, av, c))
def ns(i, c, A):   # mean net savings over the model's seeds on test rows i
    return float(np.mean([at[i][a[i] & (yt[i] == 1)].sum() - c * a[i].sum() for a in A]))
rng = np.random.default_rng(0); full = np.arange(len(yt))
draws = [np.concatenate([idx[h] for h in rng.choice(hrs, len(hrs))]) for _ in range(B)]
rows = []
for c in COSTS:
    pl, px = ns(full, c, alerts[("logreg", c)]), ns(full, c, alerts[("xgb", c)])
    L = np.array([ns(i, c, alerts[("logreg", c)]) for i in draws]); X = np.array([ns(i, c, alerts[("xgb", c)]) for i in draws]); D = X - L
    q = lambda v: np.percentile(v, [2.5, 97.5])
    rows.append(dict(review_cost=c, logreg=pl, lr_lo=q(L)[0], lr_hi=q(L)[1], xgb=px, xgb_lo=q(X)[0], xgb_hi=q(X)[1],
                     diff_xgb_minus_lr=px - pl, diff_lo=q(D)[0], diff_hi=q(D)[1], frac_xgb_better=float(np.mean(D > 0)),
                     alerts_lr=int(np.mean([a.sum() for a in alerts[("logreg", c)]])), alerts_xgb=float(np.mean([a.sum() for a in alerts[("xgb", c)]]))))
R = pd.DataFrame(rows).round(1); R.to_csv("results/cost_sensitivity_ci.csv", index=False)
pd.set_option("display.width", 250); print("test hours:", len(hrs), " B =", B); print(R.to_string(index=False))
