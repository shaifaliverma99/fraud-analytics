import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier
from src.data import load, temporal_split, FEATS
from src.evaluate import best_threshold

def xgb(s): return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                                 scale_pos_weight=20, random_state=s, n_jobs=8, eval_metric="aucpr")
def lr(): return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
df = load(); tr, va, te = temporal_split(df); yv, av, yt = va.Class.values, va.Amount.values, te.Class.values

def cm(y, alert):
    tp = int((alert & (y == 1)).sum()); fp = int((alert & (y == 0)).sum()); fn = int((~alert & (y == 1)).sum()); tn = int((~alert & (y == 0)).sum())
    p = tp / max(1, tp + fp); r = tp / max(1, tp + fn)
    return dict(TP=tp, FP=fp, FN=fn, TN=tn, precision=p, recall=r, F1=2 * p * r / max(1e-9, p + r), accuracy=(tp + tn) / len(y))

rows = []
for name in ["logreg", "xgb"]:
    for seed in (range(5) if name == "xgb" else [0]):
        m = (lr() if name == "logreg" else xgb(seed)).fit(tr[FEATS], tr.Class)
        sv, st = m.predict_proba(va[FEATS])[:, 1], m.predict_proba(te[FEATS])[:, 1]
        thr = best_threshold(yv, sv, av)                       # validation-chosen (review cost 10)
        k = int(round(0.005 * len(yt)))
        for op, alert in [("val-tuned threshold (cost 10)", st >= thr), ("top 0.5% budget", st >= np.sort(st)[::-1][k - 1])]:
            rows.append(dict(model=name, operating_point=op, seed=seed, **cm(yt, alert)))
R = pd.DataFrame(rows); S = R.groupby(["model", "operating_point"])[["TP", "FP", "FN", "TN", "precision", "recall", "F1", "accuracy"]].mean()
S.loc[:, ["TP", "FP", "FN", "TN"]] = S[["TP", "FP", "FN", "TN"]].round(1)
print(S.round(3).to_string()); S.round(4).to_csv("results/confusion.csv")
print("\nTest set: %d transactions, %d frauds. 'Predict nothing' accuracy = %.4f" % (len(yt), yt.sum(), 1 - yt.mean()))
