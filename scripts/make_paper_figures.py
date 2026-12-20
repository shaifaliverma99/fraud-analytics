"""Figures for the paper, drawn from results/*.csv (no numbers typed by hand)."""
import pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8, "axes.linewidth": 0.6, "font.family": "serif"})
C = pd.read_csv("results/cost_sensitivity.csv"); D = pd.read_csv("results/drift.csv"); L = pd.read_csv("results/label_delay.csv")
W = 3.45

fig, ax = plt.subplots(figsize=(W, 2.3))
for m, mk, ls in [("xgb", "o", "-"), ("logreg", "s", "--")]:
    d = C[C.model == m].sort_values("review_cost"); ax.plot(d.review_cost, d.net_savings, marker=mk, ls=ls, lw=1.2, ms=3.5, color="k", label={"xgb": "XGBoost (5-seed mean)", "logreg": "Logistic regression"}[m])
ax.axhline(0, color="0.5", lw=0.6); ax.set_xscale("log"); ax.set_xlabel("Review cost per alert (assumed)"); ax.set_ylabel("Net savings on test (amount units)")
ax.legend(frameon=False, loc="lower left"); ax.grid(alpha=0.25, lw=0.4); fig.tight_layout(); fig.savefig("paper/figures/cost_sensitivity.pdf")

fig, (a, b) = plt.subplots(2, 1, figsize=(W, 3.1), sharex=True)
x = range(len(D)); a.bar(x, D.max_psi, color=["0.8" if i < 4 else ("0.55" if i == 4 else "0.2") for i in range(len(D))], edgecolor="k", lw=0.5)
a.axhline(0.25, color="k", ls="--", lw=0.8); a.set_ylabel("Max feature PSI"); a.text(len(D) - 0.5, 0.31, "0.25", ha="right", va="bottom", fontsize=7)
oos = D.iloc[5:]; b.plot(list(oos.index), oos.pr_auc, "o-", color="k", ms=3.5, lw=1.2); b.set_ylabel("Block PR-AUC"); b.set_ylim(0.6, 1.0)
b.set_xticks(list(x)); b.set_xticklabels(D.hours, rotation=0, fontsize=6.5); b.set_xlabel("6-hour block (h); training ends at 28 h", fontsize=8)
for ax_ in (a, b): ax_.grid(alpha=0.25, lw=0.4)
fig.tight_layout(); fig.savefig("paper/figures/drift.pdf")

fig, ax = plt.subplots(figsize=(W, 2.0)); ax.plot(L.label_delay_h, L.test_pr_auc, "o-", color="k", lw=1.2, ms=3.5)
for _, r in L.iterrows(): ax.annotate(f"{int(r.train_frauds)}", (r.label_delay_h, r.test_pr_auc), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=6.5)
ax.set_xlabel("Label delay (h)"); ax.set_ylabel("Test PR-AUC"); ax.set_xticks(L.label_delay_h); ax.set_ylim(0.72, 0.83); ax.grid(alpha=0.25, lw=0.4)
fig.tight_layout(); fig.savefig("paper/figures/label_delay.pdf"); print("figures written")
