import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier
from src.data import load, temporal_split, FEATS
df = load(); tr, va, te = temporal_split(df); y = te.Class.values
pk = lambda p, k: y[np.argsort(-p)[:k]].mean()
rows = []
for name in ["logreg", "xgb"]:
    for s in (range(5) if name == "xgb" else [0]):
        m = (make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")) if name == "logreg" else
             XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=20, random_state=s, n_jobs=8)).fit(tr[FEATS], tr.Class)
        p = m.predict_proba(te[FEATS])[:, 1]
        rows.append(dict(model=name, seed=s, P_at_50=pk(p, 50), P_at_100=pk(p, 100), P_at_200=pk(p, 200), roc_auc=roc_auc_score(y, p)))
R = pd.DataFrame(rows).groupby("model").mean().drop(columns="seed").round(3); print(R.to_string()); R.to_csv("results/precision_at_k.csv")
print("test frauds:", int(y.sum()), "-> max possible P@200 =", round(y.sum() / 200, 3))
