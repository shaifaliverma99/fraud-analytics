"""Extra baselines on the same temporal split: random forest, histogram gradient boosting, and random undersampling
(1:10) with logistic regression / XGBoost. Reports PR-AUC, ROC-AUC, recall@0.5% (mean over seeds) and a paired
bootstrap of the PR-AUC difference against the main XGBoost (seed 0)."""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier
from scripts.cost_and_dedup_models import xgb
from src.data import load, temporal_split, FEATS
from src.evaluate import recall_at_budget

df = load(); tr, va, te = temporal_split(df)
y, amt = te.Class.values, te.Amount.values; Xtr, ytr, Xte = tr[FEATS].values, tr.Class.values, te[FEATS].values
SEEDS = range(5)

def undersample(seed, ratio=10):
    rng = np.random.default_rng(seed); pos = np.where(ytr == 1)[0]; neg = np.where(ytr == 0)[0]
    idx = np.concatenate([pos, rng.choice(neg, size=ratio * len(pos), replace=False)]); return Xtr[idx], ytr[idx]

def fit_score(name, seed):
    if name == "random forest":
        m = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=8, random_state=seed).fit(Xtr, ytr)
    elif name == "hist grad. boosting":
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_depth=4, class_weight="balanced", random_state=seed).fit(Xtr, ytr)
    elif name == "logreg + undersampling":
        X, yy = undersample(seed); m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X, yy)
    elif name == "xgboost + undersampling":
        X, yy = undersample(seed)
        m = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=seed, n_jobs=8, eval_metric="aucpr").fit(X, yy)
    elif name == "xgboost (main)":
        m = xgb(seed).fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]

NAMES = ["xgboost (main)", "random forest", "hist grad. boosting", "xgboost + undersampling", "logreg + undersampling"]
scores, rows = {}, []
for n in NAMES:
    S = [fit_score(n, s) for s in SEEDS]; scores[n] = S[0]
    rows.append(dict(model=n, pr_auc=np.mean([average_precision_score(y, s) for s in S]),
                     pr_auc_sd=np.std([average_precision_score(y, s) for s in S]),
                     roc_auc=np.mean([roc_auc_score(y, s) for s in S]),
                     recall_0p5=np.mean([recall_at_budget(y, s, amt, 0.005)[0] for s in S])))
R = pd.DataFrame(rows)
rng = np.random.default_rng(0); n = len(y); B = 500; d = {k: [] for k in NAMES[1:]}
for _ in range(B):
    i = rng.integers(0, n, n)
    if y[i].sum() == 0: continue
    b = average_precision_score(y[i], scores[NAMES[0]][i])
    for k in NAMES[1:]: d[k].append(average_precision_score(y[i], scores[k][i]) - b)
R["diff_vs_xgb_seed0"] = [np.nan] + [average_precision_score(y, scores[k]) - average_precision_score(y, scores[NAMES[0]]) for k in NAMES[1:]]
R["diff_ci_lo"] = [np.nan] + [np.percentile(d[k], 2.5) for k in NAMES[1:]]
R["diff_ci_hi"] = [np.nan] + [np.percentile(d[k], 97.5) for k in NAMES[1:]]
R = R.round(4); print(R.to_string(index=False)); R.to_csv("results/more_baselines.csv", index=False)
