"""Protocol figure: main time-ordered split and the four rolling folds (paper/figures/protocol.pdf)."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams.update({"pdf.fonttype": 42, "font.size": 7})
rows = [("Main split", 28, 36, 48), ("Fold 1", 20, 28, 36), ("Fold 2", 24, 32, 40), ("Fold 3", 28, 36, 44), ("Fold 4", 32, 40, 48)]
col = {"train": "#9db7e0", "val": "#e8b26a", "test": "#5a9e6f"}
fig, ax = plt.subplots(figsize=(3.45, 1.9))
for i, (name, a, b, c) in enumerate(rows):
    y = len(rows) - 1 - i
    ax.barh(y, a, left=0, color=col["train"], edgecolor="white"); ax.barh(y, b - a, left=a, color=col["val"], edgecolor="white")
    ax.barh(y, c - b, left=b, color=col["test"], edgecolor="white")
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1]); ax.set_xlim(0, 48); ax.set_xlabel("Time (h)")
ax.set_xticks(range(0, 49, 8))
for s in ("top", "right"): ax.spines[s].set_visible(False)
h = [plt.Rectangle((0, 0), 1, 1, color=col[k]) for k in ("train", "val", "test")]
ax.legend(h, ["train", "validation", "test"], ncol=3, loc="upper center", bbox_to_anchor=(0.45, 1.22), frameon=False, handlelength=1, columnspacing=1)
fig.tight_layout(); fig.savefig("paper/figures/protocol.pdf"); print("ok")
