import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier
from src.data import load, temporal_split, FEATS
from src.evaluate import recall_at_budget

def xgb(seed): return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                                    scale_pos_weight=20, random_state=seed, n_jobs=8, eval_metric="aucpr")
df = load(); tr, va, te = temporal_split(df)
FACTORS = [1.0, 0.5, 0.25, 0.1, 0.02]   # fraudster scales fraud Amount by this; only Amount is attacker-controllable (V1..V28 are PCA outputs)
def attack(d, f):
    d = d.copy(); d.loc[d.Class == 1, "Amount"] *= f; return d

def augment(d, factors=(0.5, 0.25, 0.1, 0.02)):   # adversarial training: add scaled copies of TRAIN frauds only
    fr = d[d.Class == 1]; return pd.concat([d] + [attack(fr, f) for f in factors])

variants = {"baseline (all feats)": (FEATS, lambda d: d),
            "no Amount feature": ([c for c in FEATS if c != "Amount"], lambda d: d),
            "adversarial training": (FEATS, augment)}
rows = []
for name, (feats, prep) in variants.items():
    for seed in range(5):
        m = xgb(seed).fit(prep(tr)[feats], prep(tr).Class)
        for f in FACTORS:
            t = attack(te, f); p = m.predict_proba(t[feats])[:, 1]
            rc, ra = recall_at_budget(t.Class.values, p, t.Amount.values, 0.005)
            rows.append(dict(variant=name, seed=seed, factor=f, pr_auc=average_precision_score(t.Class, p), recall=rc, amt_recall=ra))
R = pd.DataFrame(rows); R.to_csv("results/evasion_raw.csv", index=False)
S = R.groupby(["variant", "factor"])[["pr_auc", "recall", "amt_recall"]].mean().round(3)
print(S.to_string()); S.to_csv("results/evasion.csv")
