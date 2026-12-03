"""Feedback/delayed-sample aggregation on the public ULB data (after Dal Pozzolo et al., 2018), with SIMULATED feedback.
Time is cut into 6 h rounds. In round r (start s):
  W  : XGBoost trained on all labels older than delta=6 h (delayed samples)
  F  : classifier trained on feedback = labelled top-100 alerts of earlier rounds (investigated transactions)
  AW : average of the posterior probabilities of F and W (base-paper style); AWr: average of rank-normalised scores
  Full: XGBoost trained on every label before s (no delay; upper bound, not realisable)
The alerts that become next round's feedback come from the AW pipeline. Round 1 has no feedback, so AW = W there.
The ULB data has no card IDs: card precision CPk is not computable, and 'feedback' is a simulation, not real investigator labels.
Metrics per round on all transactions of that round: P_k (k=100) and PR-AUC; mean over rounds and 5 seeds."""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier
from scripts.cost_and_dedup_models import xgb
from src.data import load, FEATS

DELTA, K, STARTS, LEN = 6, 100, [18, 24, 30, 36, 42], 6
df = load(); h = (df.Time / 3600).values; X = df[FEATS].values; y = df.Class.values

def small_xgb(seed): return XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1, random_state=seed, n_jobs=8, eval_metric="aucpr")
def pk(yy, s, k=K): return float(yy[np.argsort(-s)[:k]].mean())
def rk(s): return rankdata(s) / len(s)

rows = []
for seed in range(5):
    fb_idx = np.array([], dtype=int)
    for r, s0 in enumerate(STARTS):
        cur = np.where((h >= s0) & (h < s0 + LEN))[0]; delayed = np.where(h < s0 - DELTA)[0]; full = np.where(h < s0)[0]
        W = xgb(seed).fit(X[delayed], y[delayed]); sw = W.predict_proba(X[cur])[:, 1]
        sf = None
        if len(fb_idx) and y[fb_idx].min() == 0 and y[fb_idx].max() == 1:
            sf = small_xgb(seed).fit(X[fb_idx], y[fb_idx]).predict_proba(X[cur])[:, 1]
        saw = sw if sf is None else (sw + sf) / 2; sawr = rk(sw) if sf is None else (rk(sw) + rk(sf)) / 2
        sfull = xgb(seed).fit(X[full], y[full]).predict_proba(X[cur])[:, 1]
        yc = y[cur]
        for name, sc in [("W (delayed only)", sw), ("F (feedback only)", sf), ("AW (prob. average)", saw), ("AW (rank average)", sawr), ("Full (no delay, upper bound)", sfull)]:
            if sc is None: continue
            rows.append(dict(seed=seed, round=r + 1, start_h=s0, method=name, frauds=int(yc.sum()), Pk=pk(yc, sc),
                             pr_auc=average_precision_score(yc, sc), n_feedback=len(fb_idx)))
        top = cur[np.argsort(-saw)[:K]]; fb_idx = np.concatenate([fb_idx, top])   # investigated alerts get labels
R = pd.DataFrame(rows); R.to_csv("results/feedback_delay_raw.csv", index=False)
S = R.groupby("method")[["Pk", "pr_auc"]].mean().round(3)
S["rounds"] = R.groupby("method")["round"].nunique()
print("Mean over rounds and 5 seeds (rounds start at 18,24,30,36,42 h; F needs both classes so it starts at round 2)"); print(S.to_string())
P = R.groupby(["method", "round"])[["Pk", "pr_auc"]].mean().round(3).unstack(0)
print("\nPk by round"); print(P["Pk"].to_string()); S.to_csv("results/feedback_delay.csv")
