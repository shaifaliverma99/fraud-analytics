"""Builds dashboard/index.html (self-contained, no external assets) from results/*.csv."""
import pandas as pd, html
B = pd.read_csv("results/baselines_raw.csv"); C = pd.read_csv("results/cost_sensitivity.csv")
E = pd.read_csv("results/evasion.csv"); CM = pd.read_csv("results/confusion.csv"); TU = pd.read_csv("results/tuning.csv"); CA = pd.read_csv("results/calibration.csv"); LD = pd.read_csv("results/label_delay.csv"); D = pd.read_csv("results/drift.csv")
PB = pd.read_csv("results/paired_bootstrap.csv"); RT = pd.read_csv("results/rolling_threshold.csv"); MB = pd.read_csv("results/more_baselines.csv")
COL = ["#2a6fdb", "#e0782b", "#3a9d5d", "#8a63d2"]

def table(df, fmt=3):
    h = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    r = "".join("<tr>" + "".join(f"<td>{round(v, fmt) if isinstance(v, float) else html.escape(str(v))}</td>" for v in row) + "</tr>" for row in df.values)
    return f"<div class=scroll><table><tr>{h}</tr>{r}</table></div>"

def lines(series, xs, ylab, ymin=None, ymax=None, w=560, h=220):
    """series: {name: [y...]} over categorical xs; inline SVG line chart."""
    allv = [v for s in series.values() for v in s if v == v]; lo = min(allv) if ymin is None else ymin; hi = max(allv) if ymax is None else ymax
    px = lambda i: 50 + i * (w - 70) / max(1, len(xs) - 1); py = lambda v: h - 30 - (v - lo) / ((hi - lo) or 1) * (h - 50)
    o = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{html.escape(ylab)}">']
    for t in range(5):
        v = lo + (hi - lo) * t / 4; o.append(f'<line x1="50" x2="{w-20}" y1="{py(v):.1f}" y2="{py(v):.1f}" class=grid /><text x="46" y="{py(v)+4:.1f}" class=ax text-anchor=end>{v:.2f}</text>')
    for i, x in enumerate(xs): o.append(f'<text x="{px(i):.1f}" y="{h-12}" class=ax text-anchor=middle>{html.escape(str(x))}</text>')
    for k, (n, s) in enumerate(series.items()):
        pts = " ".join(f"{px(i):.1f},{py(v):.1f}" for i, v in enumerate(s) if v == v)
        o.append(f'<polyline points="{pts}" fill=none stroke="{COL[k%4]}" stroke-width=2 />')
        for i, v in enumerate(s):
            if v == v: o.append(f'<circle cx="{px(i):.1f}" cy="{py(v):.1f}" r=3 fill="{COL[k%4]}"><title>{html.escape(n)} @ {xs[i]}: {v:.3f}</title></circle>')
    o.append("</svg><div class=legend>" + "".join(f'<span><i style="background:{COL[k%4]}"></i>{html.escape(n)}</span>' for k, n in enumerate(series)) + "</div>")
    return "".join(o)

# 1 baselines
T = B[B.split == "temporal"].groupby("model")[["pr_auc", "recall_at_0p5pct", "amt_recall_at_0p5pct", "net_savings"]].mean().round(3).reset_index()
rnd = B[B.split == "random"][["pr_auc", "recall_at_0p5pct", "amt_recall_at_0p5pct", "net_savings"]].mean().round(3)
T.loc[len(T)] = ["xgb, RANDOM split (control)"] + list(rnd)
ci = B[(B.split == "temporal") & (B.seed == 0)][["model", "pr_auc", "pr_lo", "pr_hi"]].round(3)
# 2 cost
cx = sorted(C.review_cost.unique()); cs = {m: C[C.model == m].sort_values("review_cost").net_savings.tolist() for m in C.model.unique()}
# 3 evasion
fx = sorted(E.factor.unique(), reverse=True); ev = {v: E[E.variant == v].sort_values("factor", ascending=False).recall.tolist() for v in E.variant.unique()}
# 4 drift
dr = lines({"max PSI over features": D.max_psi.tolist()}, D.hours.tolist(), "max PSI") + "<p class=note>PSI &gt; 0.25 is a common 'major shift' rule of thumb.</p>"
dp = lines({"PR-AUC": D.pr_auc.tolist(), "recall@0.5%": D.recall_0p5.tolist()}, D.hours.tolist(), "performance per block", 0, 1)

# 7 paired bootstrap, 8 rolling threshold, 9 more baselines
pb = PB[["metric", "xgb", "logreg", "diff", "ci_lo", "ci_hi", "p_diff_le_0"]]
rcx = sorted(RT.review_cost.unique())
rs = {f"{m} tuned": RT[RT.model == m].sort_values("review_cost").net_tuned.tolist() for m in ["logreg", "xgb"]}
rs.update({f"{m} oracle": RT[RT.model == m].sort_values("review_cost").net_oracle.tolist() for m in ["logreg", "xgb"]})
rt = RT[RT.review_cost.isin([10, 50, 100])][["model", "review_cost", "alerts_min", "alerts_max", "net_tuned", "net_oracle", "net_budget", "regret", "frac_tuned_beats_budget"]]
mb = MB[["model", "pr_auc", "pr_auc_sd", "roc_auc", "recall_0p5", "diff_vs_xgb_seed0", "diff_ci_lo", "diff_ci_hi"]]

page = f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Fraud analytics dashboard</title><style>
:root{{--bg:#fff;--fg:#1c2230;--mut:#5b6475;--card:#f4f6fa;--line:#d9dee8}}
@media(prefers-color-scheme:dark){{:root{{--bg:#12151c;--fg:#e6e9f0;--mut:#9aa3b5;--card:#1b2030;--line:#2e3548}}}}
body{{margin:0;padding:16px;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;max-width:900px;margin:auto}}
h1{{font-size:1.4rem}}h2{{font-size:1.1rem;margin-top:0}}section{{background:var(--card);border-radius:10px;padding:14px 16px;margin:14px 0}}
table{{border-collapse:collapse;width:100%;font-size:.85rem}}th,td{{padding:4px 8px;border-bottom:1px solid var(--line);text-align:right}}th:first-child,td:first-child{{text-align:left}}
.scroll{{overflow-x:auto}}svg{{width:100%;height:auto}}.grid{{stroke:var(--line)}}.ax{{fill:var(--mut);font-size:10px}}
.legend span{{margin-right:14px;font-size:.85rem}}.legend i{{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px}}
.note,.cav{{color:var(--mut);font-size:.85rem}}.cav{{border-left:3px solid #e0782b;padding-left:8px}}</style></head><body>
<h1>Cost-aware card-fraud detection: results</h1>
<p class=note>ULB credit-card data (284,807 txns / 48 h / 492 frauds). Time-ordered split; threshold chosen on validation; test has only 115 frauds. Review cost (10) is an assumption.</p>
<section><h2>1. Baselines (test period)</h2>{table(T)}<p class=note>PR-AUC 95% bootstrap CI (seed 0)</p>{table(ci)}
<p class=cav>Paired bootstrap: XGBoost's PR-AUC edge over logistic regression is 0.055 (95% CI 0.004 to 0.115), small but detectable; temporal vs random split differs by about the CI width, so that gap is suggestive, not established. Isolation Forest (unsupervised) is far worse.</p></section>
<section><h2>2. Net savings vs review cost</h2>{lines(cs, cx, "net savings")}
<p class=cav>Above cost ~50 the validation-tuned threshold collapses to a few alerts (44 validation frauds): threshold instability, not model quality. Total test fraud amount: 16,413.</p></section>
<section><h2>3. Evasion: fraudster scales down Amount (recall @0.5% alerts)</h2>{lines(ev, [f"x{f}" for f in fx], "recall", 0.7, 0.9)}
<p class=cav>No evasion effect: detection relies on V1..V28, not Amount. A weak single-feature attack; adversarial-training gains are within noise.</p></section>
<section><h2>4. Drift vs training window, per 6 h block</h2>{dr}{dp}{table(D[["hours","n","frauds","max_psi","worst_feat","n_psi_gt_0p25","pr_auc","recall_0p5","split","pr_auc_oos"]], 2)}
<p class=cav>Blocks before 28 h are in-sample (PR-AUC ~1). Two daily cycles only: time-of-day effects cannot be separated from drift. Per-block PR-AUC rests on 27-63 frauds.</p></section>
<section><h2>5. Precision, F1 and confusion matrix (test)</h2>{table(CM, 3)}
<p class=cav>Accuracy is 0.996-1.000 in every row; predicting "no fraud" gives 0.9988, so it is uninformative. The two operating points trade precision for recall. F1 differences rest on 115 test frauds.</p></section>
<section><h2>6. Tuning, calibration, label delay</h2><p class=note>Tuning (25-config search, selected on validation)</p>{table(TU)}<p class=note>Calibration (test, seed 0)</p>{table(CA, 5)}
<p class=note>Simulated label delay (fixed top-0.5% budget)</p>{table(LD)}{lines({"PR-AUC": LD.test_pr_auc.tolist(), "recall@0.5%": LD.test_recall_0p5.tolist()}, [f"{d}h" for d in LD.label_delay_h], "label delay", 0.6, 1)}
<p class=cav>Tuning gain (+0.006) is inside the CI. Class weighting inflates probabilities; Platt scaling fixes the mean without changing ranking. Delay simulation only shortens the training window and is short relative to real verification delays.</p></section>
<section><h2>7. Paired bootstrap: XGBoost vs logistic regression</h2>{table(pb, 4)}
<p class=cav>Same 2,000 resamples of the test transactions for both models (XGBoost seed 0). PR-AUC difference 0.055, 95% CI 0.004 to 0.115: detectable but small. ROC-AUC and recall at 0.5% are not separated. Treats transactions as independent and uses one seed, so it probably understates the uncertainty.</p></section>
<section><h2>8. Rolling-window threshold test</h2><p class=note>Four sliding folds (8 h validation, 8 h test). Net savings of the validation-tuned threshold vs an oracle tuned on the test window.</p>{lines(rs, [f"c={c}" for c in rcx], "net savings", None, None)}{table(rt, 1)}
<p class=cav>At review cost 10, XGBoost raises 71 to 515 alerts across folds and logistic regression 55 to 73; at cost 100 both can raise none. A fixed 0.5% budget ignores cost and loses heavily at high cost. Test windows of neighbouring folds overlap, so folds are not independent.</p></section>
<section><h2>9. Further baselines (test, 5 seeds)</h2>{table(mb, 3)}
<p class=cav>Random forest has the highest mean PR-AUC (0.809 vs 0.794; paired difference 0.025, 95% CI 0.009 to 0.044) but a lower ROC-AUC. Undersampling did not help, and logistic regression with undersampling is unstable. Models were not selected on validation; 115 test frauds do not support naming a best model. SMOTE and a second dataset were not run.</p></section>
</body></html>"""
open("dashboard/index.html", "w").write(page); print("wrote dashboard/index.html", len(page), "bytes")
