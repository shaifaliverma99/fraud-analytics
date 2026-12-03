"""SMOTE baseline (own minimal implementation; imbalanced-learn is not in the pinned environment).
Synthetic frauds are interpolated between a training fraud and one of its 5 nearest fraud neighbours (standardised
features) until frauds are 10% of the non-frauds. Logistic regression and XGBoost (no class weight) are trained on the
resampled training set; test is untouched. 5 seeds; paired bootstrap of PR-AUC difference vs main XGBoost seed 0."""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier
from scripts.cost_and_dedup_models import xgb
from src.data import load, temporal_split, FEATS
from src.evaluate import recall_at_budget

df = load(); tr, va, te = temporal_split(df)
y, amt = te.Class.values, te.Amount.values; Xtr, ytr, Xte = tr[FEATS].values, tr.Class.values, te[FEATS].values

def smote(seed, ratio=0.10, k=5):
    rng = np.random.default_rng(seed); sc = StandardScaler().fit(Xtr); Z = sc.transform(Xtr)
    P = Z[ytr == 1]; n_new = int(ratio * (ytr == 0).sum()) - len(P)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(P); nb = nn.kneighbors(P, return_distance=False)[:, 1:]
    a = rng.integers(0, len(P), n_new); b = nb[a, rng.integers(0, k, n_new)]; lam = rng.random((n_new, 1))
    S = sc.inverse_transform(P[a] + lam * (P[b] - P[a]))
    return np.vstack([Xtr, S]), np.concatenate([ytr, np.ones(n_new, dtype=ytr.dtype)])

def score(name, seed):
    X, yy = smote(seed)
    m = (make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)) if name == "logreg + SMOTE" else
         XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                       random_state=seed, n_jobs=8, eval_metric="aucpr"))
    return m.fit(X, yy).predict_proba(Xte)[:, 1]

base = xgb(0).fit(Xtr, ytr).predict_proba(Xte)[:, 1]; rows = []
rng = np.random.default_rng(0); n = len(y); idxs = [rng.integers(0, n, n) for _ in range(500)]; idxs = [i for i in idxs if y[i].sum() > 0]
for name in ["xgboost + SMOTE", "logreg + SMOTE"]:
    S = [score(name, s) for s in range(5)]
    d = [average_precision_score(y[i], S[0][i]) - average_precision_score(y[i], base[i]) for i in idxs]
    rows.append(dict(model=name, pr_auc=np.mean([average_precision_score(y, s) for s in S]),
                     pr_auc_sd=np.std([average_precision_score(y, s) for s in S]),
                     roc_auc=np.mean([roc_auc_score(y, s) for s in S]),
                     recall_0p5=np.mean([recall_at_budget(y, s, amt, 0.005)[0] for s in S]),
                     diff_vs_xgb_seed0=average_precision_score(y, S[0]) - average_precision_score(y, base),
                     diff_ci_lo=np.percentile(d, 2.5), diff_ci_hi=np.percentile(d, 97.5)))
R = pd.DataFrame(rows).round(4); print(R.to_string(index=False)); R.to_csv("results/smote_baseline.csv", index=False)
