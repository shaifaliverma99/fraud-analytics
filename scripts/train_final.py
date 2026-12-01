"""Train the deployable model. Train 0-28 h; Platt calibration + alert threshold fit on validation 28-36 h; test 36-48 h used only to report."""
import sys, json; sys.path.insert(0, ".")
import numpy as np
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from src.data import load, temporal_split, FEATS
from src.evaluate import best_threshold, net_savings
from sklearn.metrics import average_precision_score
REVIEW_COST = 10.0
df = load(); tr, va, te = temporal_split(df)
m = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=20,
                  random_state=0, n_jobs=8, eval_metric="aucpr").fit(tr[FEATS], tr.Class)
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
raw = lambda d: m.predict_proba(d[FEATS])[:, 1]
cal = LogisticRegression().fit(lg(raw(va)), va.Class)
prob = lambda d: cal.predict_proba(lg(raw(d)))[:, 1]
thr = best_threshold(va.Class.values, prob(va), va.Amount.values, REVIEW_COST)
m.save_model("models/xgb_fraud.json")
pt = prob(te); yt, at = te.Class.values, te.Amount.values; a = pt >= thr
tp = int((a & (yt == 1)).sum()); fp = int((a & (yt == 0)).sum())
card = dict(features=FEATS, platt_coef=float(cal.coef_[0, 0]), platt_intercept=float(cal.intercept_[0]), alert_threshold_prob=float(thr),
            review_cost_assumption=REVIEW_COST, trained_on="Time < 28 h", calibrated_and_thresholded_on="28-36 h",
            test_report=dict(window="36-48 h", frauds=int(yt.sum()), alerts=int(a.sum()), TP=tp, FP=fp, FN=int(yt.sum()) - tp,
                             precision=round(tp / max(1, tp + fp), 3), recall=round(tp / yt.sum(), 3),
                             pr_auc=round(average_precision_score(yt, pt), 3), net_savings=round(net_savings(yt, pt, at, thr, REVIEW_COST), 1)),
            limitations="Trained on 48 h of public, PCA-anonymised data; 115 test frauds; threshold depends on an ASSUMED review cost; drift observed after ~24 h; not validated on any other data. Research/portfolio model, not for production use.")
json.dump(card, open("models/model_card.json", "w"), indent=2); print(json.dumps(card["test_report"], indent=2)); print("threshold", thr)
