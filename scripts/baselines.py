import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from src.data import load, temporal_split, FEATS
from src.evaluate import summarize, best_threshold

df = load(); tr, va, te = temporal_split(df)
print("split sizes/frauds  train %d/%d  val %d/%d  test %d/%d" % (len(tr), tr.Class.sum(), len(va), va.Class.sum(), len(te), te.Class.sum()))
def mk(name, seed=0):
    if name == "logreg":   return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    if name == "xgb":      return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                                                scale_pos_weight=20, random_state=seed, n_jobs=8, eval_metric="aucpr")
    if name == "iforest":  return IsolationForest(n_estimators=200, random_state=seed, n_jobs=8)
def score(m, name, X):
    return -m.score_samples(X) if name == "iforest" else m.predict_proba(X)[:, 1]

rows = []
for name in ["logreg", "xgb", "iforest"]:
    for seed in (range(5) if name != "logreg" else [0]):
        m = mk(name, seed).fit(tr[FEATS], tr.Class) if name != "iforest" else mk(name, seed).fit(tr[FEATS])
        sv, st = score(m, name, va[FEATS]), score(m, name, te[FEATS])
        thr = best_threshold(va.Class.values, sv, va.Amount.values)          # threshold chosen on VALIDATION only
        rows.append(dict(model=name, seed=seed, split="temporal", **summarize(te.Class.values, st, te.Amount.values, thr)))
# optimistic-evaluation control: random stratified split of the same data, same sizes
Xtr_all = pd.concat([tr, va, te]); y = Xtr_all.Class
rtr, rte = train_test_split(Xtr_all, test_size=len(te)/len(Xtr_all), stratify=y, random_state=0)
for seed in range(5):
    m = mk("xgb", seed).fit(rtr[FEATS], rtr.Class); st = m.predict_proba(rte[FEATS])[:, 1]
    rows.append(dict(model="xgb", seed=seed, split="random", **summarize(rte.Class.values, st, rte.Amount.values, np.quantile(st, 0.995))))
R = pd.DataFrame(rows); R.to_csv("results/baselines_raw.csv", index=False)
S = R.groupby(["split", "model"])[["pr_auc", "roc_auc", "recall_at_0p5pct", "amt_recall_at_0p5pct", "recall_at_1pct", "net_savings"]].agg(["mean"]).round(3)
S.columns = [c[0] for c in S.columns]; print(S.to_string())
print("\nPR-AUC 95% bootstrap CI (seed 0), temporal test:")
print(R[(R.split == "temporal") & (R.seed == 0)][["model", "pr_auc", "pr_lo", "pr_hi"]].round(3).to_string(index=False))
