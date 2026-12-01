"""Addresses three listed weaknesses: (A) hyperparameter tuning, (B) calibration, (C) delayed labels."""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from src.data import load, temporal_split, FEATS
from src.evaluate import recall_at_budget

def xgb(seed=0, **kw):
    p = dict(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=20)
    p.update(kw); return XGBClassifier(random_state=seed, n_jobs=8, eval_metric="aucpr", **p)
df = load(); tr, va, te = temporal_split(df); yt, at = te.Class.values, te.Amount.values
def ev(p, y=yt, a=at): return average_precision_score(y, p), recall_at_budget(y, p, a, 0.005)[0]

# ---------- A. tuning: random search, selection on VALIDATION PR-AUC only; test touched once per final config
rng = np.random.default_rng(0); space = lambda: dict(n_estimators=int(rng.choice([100, 200, 300, 500])), max_depth=int(rng.choice([2, 3, 4, 6, 8])),
    learning_rate=float(rng.choice([0.02, 0.05, 0.1])), subsample=float(rng.choice([0.6, 0.8, 1.0])), colsample_bytree=float(rng.choice([0.5, 0.8, 1.0])),
    scale_pos_weight=float(rng.choice([1, 5, 20, 100])), min_child_weight=float(rng.choice([1, 5, 10])))
cfgs = [space() for _ in range(25)]
vs = [average_precision_score(va.Class, xgb(0, **c).fit(tr[FEATS], tr.Class).predict_proba(va[FEATS])[:, 1]) for c in cfgs]
best = cfgs[int(np.argmax(vs))]; print("A. best config (val PR-AUC %.3f; default config val PR-AUC %.3f):" % (max(vs),
      average_precision_score(va.Class, xgb(0).fit(tr[FEATS], tr.Class).predict_proba(va[FEATS])[:, 1])), best)
print("   val PR-AUC spread over 25 configs: min %.3f median %.3f max %.3f" % (min(vs), np.median(vs), max(vs)))
A = []
for lab, c in [("default", {}), ("tuned", best)]:
    r = np.array([ev(xgb(s, **c).fit(tr[FEATS], tr.Class).predict_proba(te[FEATS])[:, 1]) for s in range(5)]).mean(0)
    A.append(dict(config=lab, test_pr_auc=r[0], test_recall_0p5=r[1])); 
A = pd.DataFrame(A); print(A.round(3).to_string(index=False)); A.to_csv("results/tuning.csv", index=False)

# ---------- B. calibration: Brier + mean predicted prob vs prevalence; recalibrators fit on VALIDATION
B = []
def calib_rows(lab, pv, pt):
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(pv, va.Class)
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    pl = LogisticRegression().fit(lg(pv), va.Class)
    for nm, q in [("raw", pt), ("isotonic", iso.predict(pt)), ("Platt", pl.predict_proba(lg(pt))[:, 1])]:
        B.append(dict(model=lab, calibration=nm, brier=brier_score_loss(yt, q), mean_pred=q.mean(), prevalence=yt.mean(), pr_auc=average_precision_score(yt, q)))
for lab, kw in [("xgb spw=20 (default)", {}), ("xgb spw=1 (unweighted)", dict(scale_pos_weight=1))]:
    m = xgb(0, **kw).fit(tr[FEATS], tr.Class); calib_rows(lab, m.predict_proba(va[FEATS])[:, 1], m.predict_proba(te[FEATS])[:, 1])
Bd = pd.DataFrame(B); print("\nB. calibration (test; seed 0)"); print(Bd.round(5).to_string(index=False)); Bd.to_csv("results/calibration.csv", index=False)

# ---------- C. delayed labels: labels only usable if older than `delay` hours before the test window starts (36 h). Fixed top-0.5% budget (no threshold needs labels)
C = []
for delay in [0, 6, 12, 24]:
    d = df[df.Time / 3600 < 36 - delay]; r = []
    for s in range(5):
        r.append(ev(xgb(s).fit(d[FEATS], d.Class).predict_proba(te[FEATS])[:, 1]))
    r = np.array(r).mean(0); C.append(dict(label_delay_h=delay, train_hours=36 - delay, train_frauds=int(d.Class.sum()), test_pr_auc=r[0], test_recall_0p5=r[1]))
C = pd.DataFrame(C); print("\nC. label delay (train on labels older than delay before test start)"); print(C.round(3).to_string(index=False)); C.to_csv("results/label_delay.csv", index=False)
