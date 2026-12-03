"""Pre-specified ensemble check. Candidates are fixed in advance (no search): rank-average of XGBoost + random forest,
and of XGBoost + random forest + logistic regression. The ensemble is chosen on VALIDATION PR-AUC only; test is read once.
Single seed (0); test has 115 frauds, so differences below about 0.05 PR-AUC are not distinguishable."""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from scripts.cost_and_dedup_models import xgb, lr
from src.data import load, temporal_split, FEATS
from src.evaluate import recall_at_budget

df = load(); tr, va, te = temporal_split(df)
rk = lambda s: rankdata(s) / len(s)
rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=8, random_state=0).fit(tr[FEATS], tr.Class)
models = {"xgboost": xgb(0).fit(tr[FEATS], tr.Class), "random forest": rf, "logreg": lr().fit(tr[FEATS], tr.Class)}
sc = {part: {n: m.predict_proba(d[FEATS])[:, 1] for n, m in models.items()} for part, d in (("val", va), ("test", te))}
for part in sc:
    sc[part]["xgb+rf (rank avg)"] = (rk(sc[part]["xgboost"]) + rk(sc[part]["random forest"])) / 2
    sc[part]["xgb+rf+logreg (rank avg)"] = (rk(sc[part]["xgboost"]) + rk(sc[part]["random forest"]) + rk(sc[part]["logreg"])) / 3
rows = []
for n in sc["val"]:
    yv, yt = va.Class.values, te.Class.values
    rows.append(dict(model=n, val_pr_auc=average_precision_score(yv, sc["val"][n]), test_pr_auc=average_precision_score(yt, sc["test"][n]),
                     test_roc_auc=roc_auc_score(yt, sc["test"][n]), test_recall_0p5=recall_at_budget(yt, sc["test"][n], te.Amount.values, 0.005)[0]))
R = pd.DataFrame(rows).round(4); best = R.loc[R.val_pr_auc.idxmax(), "model"]
print(R.to_string(index=False)); print("Selected on validation:", best); R.to_csv("results/ensemble.csv", index=False)
