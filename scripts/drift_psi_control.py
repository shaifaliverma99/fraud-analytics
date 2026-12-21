"""PSI controls for results/drift.csv. The main table uses the TRAINING window (<28 h) as PSI reference, so blocks 0-3 are compared with a
reference that contains them. Two controls put the 1.0-1.6 values in context:
  noise floor : max-feature PSI between two random halves of the training window (what sampling noise alone gives)
  leave-out   : PSI of each in-training block against the rest of the training window (block excluded from reference)
Blocks 4+ are compared with the full training window, as in the main table."""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from src.data import load, temporal_split, FEATS

def psi(ref, cur, bins=10):      # identical to scripts/drift.py
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1))); edges[0], edges[-1] = -np.inf, np.inf
    a = np.histogram(ref, edges)[0] / len(ref); b = np.histogram(cur, edges)[0] / len(cur)
    a, b = np.clip(a, 1e-4, None), np.clip(b, 1e-4, None); return float(np.sum((b - a) * np.log(b / a)))

df = load(); df["block"] = (df.Time // (6 * 3600)).astype(int); tr, va, te = temporal_split(df)
mx = lambda ref, cur: max(psi(ref[f], cur[f]) for f in FEATS)
rng = np.random.default_rng(0); rows = []
fl = []
for _ in range(20):
    m = rng.random(len(tr)) < 0.5; fl.append(mx(tr[m], tr[~m]))
rows.append(dict(comparison="training random half vs other half (20 draws)", max_psi_median=np.median(fl), max_psi_max=np.max(fl)))
for b in range(4):
    g = tr[tr.block == b]; rest = tr[tr.block != b]
    rows.append(dict(comparison=f"block {b} ({6*b}-{6*b+6} h) vs rest of training", max_psi_median=mx(rest, g), max_psi_max=mx(rest, g)))
R = pd.DataFrame(rows).round(3); print(R.to_string(index=False)); R.to_csv("results/drift_psi_control.csv", index=False)
