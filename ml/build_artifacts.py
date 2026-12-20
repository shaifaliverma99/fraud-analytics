"""Builds app/artifacts/*.json from the committed model and the ULB data. Run once: python ml/build_artifacts.py
Verifies that models/xgb_fraud.json reproduces the test report stored in models/model_card.json (fails loudly otherwise).
Train 0-28 h | validation 28-36 h (calibration, thresholds) | test 36-48 h (reporting only; nothing is chosen on it)."""
import json, sys
from pathlib import Path
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve, precision_recall_curve
from app.config import Settings
from app.model_service import ModelService
from src.data import load, temporal_split

S = Settings(); A = S.artifacts_dir; A.mkdir(parents=True, exist_ok=True)
df = load(); tr, va, te = temporal_split(df)
svc = ModelService(S.model_path, S.card_path, A); F = svc.features
_, pv, _, _ = svc.score(va); _, pt, _, at = svc.score(te)
yt = te.Class.values; thr = svc.thr_high

# 1. verify against the model card
tp = int((at & (yt == 1)).sum()); fp = int((at & (yt == 0)).sum()); fn = int(yt.sum()) - tp; tn = int(len(yt) - tp - fp - fn)
card = svc.card["test_report"]
assert (tp, fp, fn) == (card["TP"], card["FP"], card["FN"]), f"model does not reproduce model_card: got {(tp, fp, fn)} vs {(card['TP'], card['FP'], card['FN'])}"
assert abs(average_precision_score(yt, pt) - card["pr_auc"]) < 0.001
print("verified against model_card:", dict(TP=tp, FP=fp, FN=fn, TN=tn))

# 2. thresholds: High = cost-tuned alert threshold (card). Medium = top-0.5% alert budget on the VALIDATION window.
medium = float(np.quantile(pv, 1 - 0.005)); json.dump(dict(high=thr, medium=min(medium, thr), medium_rule="top 0.5% of validation window by calibrated probability",
                                                            high_rule="cost-tuned on validation (assumed review cost 10)"), open(A / "thresholds.json", "w"), indent=2)
# 3. training ranges for out-of-distribution warnings
json.dump({f: [float(tr[f].quantile(0.001)), float(tr[f].quantile(0.999))] for f in F}, open(A / "ranges.json", "w"), indent=1)

# 4. test-window metrics for the dashboard
def thin(x, y, n=300):
    """Keep n points evenly spaced ALONG THE CURVE (arc length), not along the array: almost all thresholds sit in the low-precision
    region, so index-based thinning drops the part of the curve that matters."""
    x, y = np.asarray(x, float), np.asarray(y, float); d = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    i = np.unique(np.r_[0, np.searchsorted(d, np.linspace(0, d[-1], n)).clip(0, len(x) - 1), len(x) - 1]); return [[float(x[k]), float(y[k])] for k in i]
fpr, tpr, _ = roc_curve(yt, pt); pr, rc, _ = precision_recall_curve(yt, pt)
prec, rec = tp / max(1, tp + fp), tp / max(1, tp + fn); spec = tn / (tn + fp)
metrics = dict(window="36-48 h (test, reporting only)", n=int(len(yt)), frauds=int(yt.sum()), threshold=thr,
               confusion=dict(TP=tp, FP=fp, FN=fn, TN=tn), precision=prec, recall=rec, f1=2 * prec * rec / (prec + rec), specificity=spec,
               balanced_accuracy=(rec + spec) / 2, fpr=fp / (fp + tn), fnr=fn / (fn + tp), roc_auc=float(roc_auc_score(yt, pt)),
               pr_auc=float(average_precision_score(yt, pt)), accuracy=(tp + tn) / len(yt), accuracy_no_fraud_baseline=1 - yt.mean(),
               roc_curve=thin(fpr, tpr), pr_curve=thin(rc[::-1], pr[::-1]), prevalence=float(yt.mean()),
               caveats=svc.card["limitations"])
pc = np.array(metrics["pr_curve"]); area = float(np.sum(np.diff(pc[:, 0]) * pc[1:, 1]))   # step-wise, same rule as average precision
assert abs(area - metrics["pr_auc"]) < 0.02, f"thinned PR curve area {area:.3f} vs PR-AUC {metrics['pr_auc']:.3f}"
print("thinned PR curve area %.3f vs average precision %.3f; points: roc %d pr %d" % (area, metrics["pr_auc"], len(metrics["roc_curve"]), len(metrics["pr_curve"])))
json.dump(metrics, open(A / "metrics.json", "w"), indent=1)

# 5. global importance: mean |TreeSHAP| on the test window (explanation only; not used to select anything)
C = svc.contributions(te.reset_index(drop=True)); imp = np.abs(C[:, :-1]).mean(0); impf = np.abs(C[yt == 1, :-1]).mean(0)
order = np.argsort(-imp); json.dump([dict(feature=F[j], mean_abs_shap=float(imp[j]), mean_abs_shap_frauds=float(impf[j])) for j in order],
                                    open(A / "importance.json", "w"), indent=1)

# 6. model comparison from the committed experiment results (no retraining here)
b = pd.read_csv("results/baselines_raw.csv"); b = b[b.split == "temporal"].groupby("model").agg(pr_auc=("pr_auc", "mean"), roc_auc=("roc_auc", "mean"), recall_at_0p5pct=("recall_at_0p5pct", "mean")).reset_index()
names = {"logreg": "Logistic regression", "xgb": "XGBoost (deployed)", "iforest": "Isolation Forest"}
comp = [dict(model=names.get(r.model, r.model), pr_auc=r.pr_auc, roc_auc=r.roc_auc, recall_at_0p5pct=r.recall_at_0p5pct) for r in b.itertuples()]
m = pd.read_csv("results/more_baselines.csv"); comp += [dict(model=r.model, pr_auc=r.pr_auc, roc_auc=r.roc_auc, recall_at_0p5pct=r.recall_0p5) for r in m.itertuples() if r.model != "xgboost (main)"]
json.dump(dict(rows=comp, note="Test window 36-48 h; XGBoost, Isolation Forest, and the extra baselines are 5-seed means (see paper, Tables I and III)."), open(A / "comparison.json", "w"), indent=1)
print("artifacts:", sorted(p.name for p in A.iterdir()), "| medium thr %.4f high thr %.4f" % (min(medium, thr), thr))
