import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier
from src.data import load, temporal_split, FEATS
from src.evaluate import best_threshold, net_savings, recall_at_budget

def xgb(seed): return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                                    scale_pos_weight=20, random_state=seed, n_jobs=8, eval_metric="aucpr")
def lr(): return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
SEEDS = range(5)

df = load(); tr, va, te = temporal_split(df)
yv, av, yt, at = va.Class.values, va.Amount.values, te.Class.values, te.Amount.values

# 1) Review-cost sensitivity: threshold re-tuned on validation for each cost, evaluated on test
rows = []
for name in ["logreg", "xgb"]:
    for seed in (SEEDS if name == "xgb" else [0]):
        m = (lr() if name == "logreg" else xgb(seed)).fit(tr[FEATS], tr.Class)
        sv, st = m.predict_proba(va[FEATS])[:, 1], m.predict_proba(te[FEATS])[:, 1]
        for c in [1, 5, 10, 25, 50, 100, 250]:
            thr = best_threshold(yv, sv, av, c)
            rows.append(dict(model=name, seed=seed, review_cost=c, alerts=int((st >= thr).sum()),
                             net_savings=net_savings(yt, st, at, thr, c)))
C = pd.DataFrame(rows).groupby(["model", "review_cost"])[["alerts", "net_savings"]].mean().round(1)
print("Cost sensitivity (test; mean over seeds). Reference: total test fraud amount = %.0f, 'alert nothing' = 0" % at[yt == 1].sum())
print(C.to_string()); C.to_csv("results/cost_sensitivity.csv")

# 2) Duplicate ablation: drop exact duplicate rows (all features + Class, Time too) before the split
def run(d, label):
    a, b, t = temporal_split(d); out = []
    for seed in SEEDS:
        m = xgb(seed).fit(a[FEATS], a.Class); p = m.predict_proba(t[FEATS])[:, 1]
        out.append((average_precision_score(t.Class, p), recall_at_budget(t.Class.values, p, t.Amount.values, 0.005)[0]))
    o = np.array(out).mean(0); print(f"{label:28s} test n={len(t):6d} frauds={int(t.Class.sum()):3d}  PR-AUC={o[0]:.3f}  recall@0.5%={o[1]:.3f}")
    return dict(variant=label, test_n=len(t), test_frauds=int(t.Class.sum()), pr_auc=o[0], recall_0p5=o[1])
print("\nDuplicate ablation (XGBoost, 5 seeds):")
D = pd.DataFrame([run(df, "with duplicates"), run(df.drop_duplicates(), "exact duplicates dropped")])
D.to_csv("results/dedup_ablation.csv", index=False)
