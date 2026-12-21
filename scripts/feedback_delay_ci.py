"""Uncertainty for the feedback simulation (RQ5), computed from results/feedback_delay_raw.csv (no refit).
Two sources of variation are shown separately:
  seed spread  : SD over the 5 model seeds of the round-averaged metric (model randomness only)
  round spread : the 5 rounds are the independent-ish units of time; with n=5 the bootstrap over rounds is only indicative.
Paired differences are formed per round (seed-averaged), so round difficulty cancels."""
import numpy as np, pandas as pd
R = pd.read_csv("results/feedback_delay_raw.csv"); rng = np.random.default_rng(0)
piv = lambda m, col: R[R.method == m].pivot_table(index="round", columns="seed", values=col)
rows = []
def cmp(a, b, min_round=1):
    for col in ["Pk", "pr_auc"]:
        A, B = piv(a, col), piv(b, col); r = sorted(x for x in set(A.index) & set(B.index) if x >= min_round); A, B = A.loc[r], B.loc[r]
        d_round = (A - B).mean(axis=1).values                 # per-round paired difference, averaged over seeds
        d_seed = (A - B).mean(axis=0).values                  # per-seed paired difference, averaged over rounds
        bs = [rng.choice(d_round, len(d_round)).mean() for _ in range(10000)]
        rows.append(dict(a=a, b=b, metric=col, n_rounds=len(r), mean_diff=d_round.mean(), seed_sd=d_seed.std(ddof=1),
                         round_min=d_round.min(), round_max=d_round.max(), rounds_a_better=int((d_round > 0).sum()),
                         boot_lo=np.percentile(bs, 2.5), boot_hi=np.percentile(bs, 97.5)))
# round 1 has no feedback, so AW = W there by construction: AW comparisons use rounds 2-5 only
cmp("AW (prob. average)", "W (delayed only)", 2); cmp("AW (rank average)", "W (delayed only)", 2)
cmp("Full (no delay, upper bound)", "W (delayed only)"); cmp("F (feedback only)", "W (delayed only)")
C = pd.DataFrame(rows).round(4); pd.set_option("display.width", 250); print(C.to_string(index=False)); C.to_csv("results/feedback_delay_ci.csv", index=False)
print("\nper-round seed-averaged values (Pk | pr_auc)")
for col in ["Pk", "pr_auc"]:
    print(col); print(R.pivot_table(index="round", columns="method", values=col).round(3).to_string())
