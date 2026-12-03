"""Training-length sweep ('more epochs'): boosting rounds for XGBoost and histogram gradient boosting, trees for the
random forest, solver iterations for logistic regression. One fit per model (seed 0) evaluated at several lengths;
the length is chosen on VALIDATION PR-AUC, test is reported alongside but never used to choose."""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score as ap
from xgboost import XGBClassifier
from src.data import load, temporal_split, FEATS

df = load(); tr, va, te = temporal_split(df)
Xtr, ytr, Xva, yva, Xte, yte = tr[FEATS].values, tr.Class.values, va[FEATS].values, va.Class.values, te[FEATS].values, te.Class.values
rows = []
def add(model, length, pv, pt): print(model, length, flush=True); rows.append(dict(model=model, length=length, val_pr_auc=ap(yva, pv), test_pr_auc=ap(yte, pt)))

G = [100, 300, 600, 1000]; print("start", flush=True)
m = XGBClassifier(n_estimators=max(G), max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=20, random_state=0, n_jobs=8, eval_metric="aucpr").fit(Xtr, ytr)
for n in G: add("xgboost (rounds)", n, m.predict_proba(Xva, iteration_range=(0, n))[:, 1], m.predict_proba(Xte, iteration_range=(0, n))[:, 1])

hg = HistGradientBoostingClassifier(max_iter=max(G), learning_rate=0.05, max_depth=4, class_weight="balanced", early_stopping=False, random_state=0).fit(Xtr, ytr)
sv = {}; st = {}
for i, (a, b) in enumerate(zip(hg.staged_predict_proba(Xva), hg.staged_predict_proba(Xte)), 1):
    if i in G: sv[i], st[i] = a[:, 1], b[:, 1]
for n in G: add("hist grad. boosting (rounds)", n, sv[n], st[n])

rf = RandomForestClassifier(n_estimators=100, min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=8, random_state=0, warm_start=True)
for n in [100, 300, 600, 1000]:
    rf.set_params(n_estimators=n); rf.fit(Xtr, ytr); add("random forest (trees)", n, rf.predict_proba(Xva)[:, 1], rf.predict_proba(Xte)[:, 1])

sc = StandardScaler().fit(Xtr)
for n in [5, 20, 100, 1000]:
    l = LogisticRegression(max_iter=n, class_weight="balanced").fit(sc.transform(Xtr), ytr)
    add(f"logreg (solver iters; converged={l.n_iter_[0] < n})", n, l.predict_proba(sc.transform(Xva))[:, 1], l.predict_proba(sc.transform(Xte))[:, 1])
R = pd.DataFrame(rows).round(4); print(R.to_string(index=False))
R.to_csv("results/training_length.csv", index=False)
