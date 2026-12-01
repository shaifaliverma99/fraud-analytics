import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier
from src.data import load, temporal_split, FEATS

def psi(ref, cur, bins=10):
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1))); edges[0], edges[-1] = -np.inf, np.inf
    a = np.histogram(ref, edges)[0] / len(ref); b = np.histogram(cur, edges)[0] / len(cur)
    a, b = np.clip(a, 1e-4, None), np.clip(b, 1e-4, None); return float(np.sum((b - a) * np.log(b / a)))

df = load(); df["block"] = (df.Time // (6 * 3600)).astype(int)   # 8 six-hour blocks
tr, va, te = temporal_split(df); ref = tr
rows = []
for b, g in df.groupby("block"):
    r = dict(block=b, hours=f"{6*b}-{6*b+6}", n=len(g), frauds=int(g.Class.sum()), fraud_rate=g.Class.mean())
    ps = [psi(ref[f], g[f]) for f in FEATS]; ks = [ks_2samp(ref[f], g[f]).pvalue for f in FEATS]
    r.update(max_psi=max(ps), worst_feat=FEATS[int(np.argmax(ps))], n_psi_gt_0p25=int(np.sum(np.array(ps) > 0.25)),
             n_ks_p_lt_1e3=int(np.sum(np.array(ks) < 1e-3)))
    rows.append(r)
D = pd.DataFrame(rows)
# model performance per block (trained on train period; blocks overlapping training are in-sample, flagged)
Ms = [XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=20,
                    random_state=s, n_jobs=8, eval_metric="aucpr").fit(tr[FEATS], tr.Class) for s in range(3)]
pr, rc = [], []
for b, g in df.groupby("block"):
    p = np.mean([m.predict_proba(g[FEATS])[:, 1] for m in Ms], 0)
    pr.append(average_precision_score(g.Class, p) if g.Class.sum() else np.nan)
    k = max(1, int(.005 * len(g))); rc.append(g.Class.values[np.argsort(-p)[:k]].sum() / max(1, g.Class.sum()))
D["pr_auc"], D["recall_0p5"] = pr, rc; D["in_training"] = D.block < 28 // 6 + (1 if False else 0)
D["in_training"] = (D.block * 6 + 6) <= 28
print(D.round(3).to_string(index=False)); D.to_csv("results/drift.csv", index=False)
