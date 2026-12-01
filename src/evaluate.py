import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

REVIEW_COST = 10.0   # ASSUMPTION: cost to manually review one alert (currency units). Varied in sensitivity analysis.

def recall_at_budget(y, score, amt, frac):
    """Alert on top `frac` of transactions by score. Returns (count recall, amount-weighted recall)."""
    k = max(1, int(round(frac * len(y)))); idx = np.argsort(-score)[:k]
    caught = y[idx] == 1
    return caught.sum() / max(1, y.sum()), (amt[idx][caught].sum()) / max(1e-9, amt[y == 1].sum())

def net_savings(y, score, amt, thr, review_cost=REVIEW_COST):
    """Fraud amount stopped minus review cost of all alerts (a missed fraud costs its amount)."""
    alert = score >= thr
    return float(amt[alert & (y == 1)].sum() - review_cost * alert.sum())

def best_threshold(y, score, amt, review_cost=REVIEW_COST):
    cands = np.unique(np.quantile(score, np.linspace(0.90, 0.99999, 300)))
    vals = [net_savings(y, score, amt, t, review_cost) for t in cands]
    return float(cands[int(np.argmax(vals))])

def boot_ci(y, score, fn, B=500, seed=0):
    rng = np.random.default_rng(seed); n = len(y); v = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        if y[i].sum() > 0: v.append(fn(y[i], score[i]))
    return np.percentile(v, [2.5, 97.5])

def summarize(y, score, amt, thr):
    r1c, r1a = recall_at_budget(y, score, amt, 0.01); r5c, r5a = recall_at_budget(y, score, amt, 0.005)
    ap = average_precision_score(y, score); lo, hi = boot_ci(y, score, average_precision_score)
    return dict(pr_auc=ap, pr_lo=lo, pr_hi=hi, roc_auc=roc_auc_score(y, score),
                recall_at_0p5pct=r5c, amt_recall_at_0p5pct=r5a, recall_at_1pct=r1c,
                net_savings=net_savings(y, score, amt, thr), alerts=int((score >= thr).sum()))
