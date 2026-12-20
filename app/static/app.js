"use strict";
const $ = (s, r = document) => r.querySelector(s);
const esc = v => String(v ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (n, d = 0) => n == null ? "—" : Number(n).toLocaleString(undefined, { minimumFractionDigits: d, maximumFractionDigits: d });
const pct = (n, d = 1) => n == null ? "—" : (100 * n).toFixed(d) + "%";
const money = n => n == null ? "—" : Number(n).toLocaleString(undefined, { maximumFractionDigits: 2 });
const FEATS = Array.from({ length: 28 }, (_, i) => "V" + (i + 1));
const TITLES = { overview: "Overview", monitoring: "Transaction monitoring", analytics: "Fraud analytics", live: "Live fraud detection", bulk: "Bulk analysis", performance: "Model performance", explain: "Explainable AI" };
let charts = [], state = { source: localStorage.getItem("source") || "all", page: 1, filters: {} };

function toast(msg, kind = "") { const t = document.createElement("div"); t.className = "toast " + kind; t.textContent = msg; $("#toasts").append(t); setTimeout(() => t.remove(), 5200); }
async function api(path, opts = {}) {
  const key = sessionStorage.getItem("apiKey"); if (key) (opts.headers = opts.headers || {})["X-API-Key"] = key;
  let r; try { r = await fetch(path, opts); } catch (e) { throw new Error("Cannot reach the server. Is it running?"); }
  if (!r.ok) {
    let d = r.statusText; try { const j = await r.json(); d = Array.isArray(j.detail) ? j.detail.map(x => (x.loc || []).slice(1).join(".") + ": " + x.msg).join("; ") : (j.detail || d); } catch { }
    if (r.status === 401) { const k = prompt("This server requires an API key:"); if (k) { sessionStorage.setItem("apiKey", k); return api(path, opts); } }
    throw new Error(d);
  }
  return r;
}
const getJSON = async p => (await api(p)).json();
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
function chart(canvas, cfg) {
  Chart.defaults.color = css("--mut"); Chart.defaults.borderColor = css("--line"); Chart.defaults.font.family = getComputedStyle(document.body).fontFamily;
  const c = new Chart(canvas, cfg); charts.push(c); return c;
}
const kpi = (label, value, sub = "", cls = "") => `<div class="card kpi ${cls}"><h3>${esc(label)}</h3><div class="v">${value}</div><div class="s">${sub}</div></div>`;
const badge = (txt, cls) => `<span class="badge b-${cls}">${esc(txt)}</span>`;
const predBadge = p => badge(p, p === "Legitimate" ? "legit" : "fraud");
const loading = () => `<div class="loading"><span class="spinner"></span> Loading…</div>`;
const src = () => "source=" + encodeURIComponent(state.source);
const empty = msg => `<div class="empty">${msg}</div>`;
const EMPTY_HINT = `No stored predictions for this data source yet. Load the historical replay with <code>python ml/seed_from_ulb.py</code>, upload a CSV on the Bulk analysis page, or submit a transaction on Live detection.`;

/* ------------------------------------------------------------------ pages */
const pages = {
  async overview(v) {
    const [o, m] = await Promise.all([getJSON(`/api/overview?${src()}`), getJSON("/api/performance").catch(() => null)]);
    if (!o.total) return v.innerHTML = `<div class="card">${empty(EMPTY_HINT)}</div>`;
    v.innerHTML = `
      <div class="grid g4">
        ${kpi("Transactions analysed", fmt(o.total), "stored predictions")}
        ${kpi("Legitimate", fmt(o.legitimate), pct(o.legitimate / o.total, 2) + " of total", "good")}
        ${kpi("Potentially fraudulent", fmt(o.flagged), `${(o.flagged_pct).toFixed(3)}% flagged`, "bad")}
        ${kpi("On watch (medium risk)", fmt(o.watch), "probability in the top-0.5% alert band", "warn")}
        ${kpi("Total amount", money(o.total_amount), "all transactions")}
        ${kpi("Average amount", money(o.avg_amount), "per transaction")}
        ${kpi("Flagged amount", money(o.flagged_amount), "value of flagged transactions")}
        ${kpi("Fraud detection rate", o.detection_rate == null ? "n/a" : pct(o.detection_rate), o.labelled ? `recall on ${fmt(o.labelled)} labelled rows · precision ${o.precision == null ? "n/a" : pct(o.precision)}` : "needs rows with known labels")}
      </div>
      <div class="grid g2">
        <div class="card"><h2>Risk level mix</h2><div class="chart"><canvas id="c1"></canvas></div></div>
        <div class="card"><h2>Model performance summary (held-out test window)</h2>${m ? `
          <div class="grid g2">${kpi("PR-AUC", m.pr_auc.toFixed(3), "ranking quality on rare frauds")}${kpi("ROC-AUC", m.roc_auc.toFixed(3))}
          ${kpi("Precision", pct(m.precision), `${m.confusion.TP} of ${m.confusion.TP + m.confusion.FP} alerts were fraud`)}${kpi("Recall", pct(m.recall), `${m.confusion.TP} of ${m.frauds} frauds caught`)}</div>
          <p class="note">Window ${esc(m.window)}. ${esc(m.caveats)}</p>` : empty("Artifacts not built. Run python ml/build_artifacts.py")}</div>
      </div>`;
    const a = await getJSON(`/api/analytics?${src()}`);
    chart($("#c1"), { type: "doughnut", data: { labels: ["Low", "Medium", "High"].map(k => `${k} (${fmt(a.risk_counts[k] || 0)})`), datasets: [{ data: ["Low", "Medium", "High"].map(k => a.risk_counts[k] || 0), backgroundColor: [css("--good"), css("--warn"), css("--bad")], borderWidth: 0 }] }, options: { maintainAspectRatio: false, cutout: "62%", plugins: { legend: { position: "bottom" } } } });
  },

  async monitoring(v) {
    const f = state.filters;
    v.innerHTML = `<div class="card">
      <div class="toolbar">
        <label>Search ID<input type="search" id="fq" placeholder="e.g. ULB-0123" value="${esc(f.q || "")}"></label>
        <label>Risk<select id="frisk"><option value="">All</option>${["High", "Medium", "Low"].map(x => `<option ${f.risk === x ? "selected" : ""}>${x}</option>`).join("")}</select></label>
        <label>Prediction<select id="fpred"><option value="">All</option><option value="fraud" ${f.prediction === "fraud" ? "selected" : ""}>Potentially fraudulent</option><option value="legit" ${f.prediction === "legit" ? "selected" : ""}>Legitimate</option></select></label>
        <label>Min probability<input type="number" id="fmin" min="0" max="1" step="0.01" value="${f.min ?? 0}" style="width:100px"></label>
        <label>Sort<select id="fsort">${[["-fraud_prob", "Highest probability"], ["-created_at", "Newest"], ["-amount", "Largest amount"], ["tx_time", "Dataset time"]].map(([k, t]) => `<option value="${k}" ${(f.sort || "-fraud_prob") === k ? "selected" : ""}>${t}</option>`).join("")}</select></label>
        <button class="btn" id="fgo">Apply</button><button class="btn sec" id="freset">Reset</button>
      </div><div id="tbl">${loading()}</div></div>`;
    const apply = () => { state.filters = { q: $("#fq").value.trim(), risk: $("#frisk").value, prediction: $("#fpred").value, min: $("#fmin").value || 0, sort: $("#fsort").value }; state.page = 1; load(); };
    $("#fgo").onclick = apply; $("#fq").onkeydown = e => e.key === "Enter" && apply(); $("#freset").onclick = () => { state.filters = {}; state.page = 1; pages.monitoring(v); };
    async function load() {
      const q = state.filters, p = new URLSearchParams({ source: state.source, page: state.page, page_size: 20, sort: q.sort || "-fraud_prob", min_prob: q.min || 0 });
      if (q.q) p.set("q", q.q); if (q.risk) p.set("risk", q.risk); if (q.prediction) p.set("prediction", q.prediction);
      const d = await getJSON("/api/transactions?" + p);
      if (!d.total) return $("#tbl").innerHTML = empty(state.filters.q || state.filters.risk ? "No transactions match these filters." : EMPTY_HINT);
      const pages_ = Math.ceil(d.total / d.page_size);
      $("#tbl").innerHTML = `<div class="scroll"><table><thead><tr><th>Transaction ID</th><th class="num">Amount</th><th>Time</th><th>Fraud probability</th><th>Prediction</th><th>Risk</th><th>Status</th><th></th></tr></thead><tbody>
        ${d.items.map(r => `<tr><td>${esc(r.transaction_id)}</td><td class="num">${money(r.amount)}</td><td>${r.tx_time != null ? "t+" + (r.tx_time / 3600).toFixed(2) + " h" : esc(r.created_at.slice(0, 16).replace("T", " ")) + " UTC"}</td>
          <td><span class="bar"><i style="width:${Math.max(2, r.fraud_probability * 100)}%"></i></span>${(r.fraud_probability * 100).toFixed(2)}%</td><td>${predBadge(r.prediction)}</td><td>${badge(r.risk_level, r.risk_level)}</td><td>${esc(r.status)}</td>
          <td><button class="link" data-id="${r.id}">Why?</button></td></tr>`).join("")}</tbody></table></div>
        <div class="pager"><span>${fmt(d.total)} transactions · page ${d.page} of ${fmt(pages_)}</span><button class="btn sec" id="pp" ${d.page <= 1 ? "disabled" : ""}>Prev</button><button class="btn sec" id="pn" ${d.page >= pages_ ? "disabled" : ""}>Next</button></div>`;
      $("#pp").onclick = () => { state.page--; load(); }; $("#pn").onclick = () => { state.page++; load(); };
      document.querySelectorAll("#tbl [data-id]").forEach(b => b.onclick = () => showExplain(b.dataset.id));
    }
    load();
  },

  async analytics(v) {
    const [a, o] = await Promise.all([getJSON(`/api/analytics?${src()}`), getJSON(`/api/overview?${src()}`)]), tot = Object.values(a.risk_counts).reduce((x, y) => x + y, 0);
    if (!tot) return v.innerHTML = `<div class="card">${empty(EMPTY_HINT)}</div>`;
    const lab = h => h.hi == null ? `${h.lo}+` : `${h.lo}–${h.hi}`, flagged = Object.entries(a.risk_counts).find(([k]) => k === "High");
    v.innerHTML = `<div class="grid g2">
      <div class="card"><h2>Legitimate vs potentially fraudulent</h2><div class="chart"><canvas id="a1"></canvas></div></div>
      <div class="card"><h2>Flags over dataset time</h2><div class="chart"><canvas id="a2"></canvas></div><p class="note">By hour since the first transaction in the dataset (rows with a Time value only).</p></div>
      <div class="card"><h2>Transaction amount distribution</h2><div class="chart"><canvas id="a3"></canvas></div></div>
      <div class="card"><h2>Fraud probability distribution</h2><div class="chart"><canvas id="a4"></canvas></div><p class="note">Counts per probability band, split by the model's decision (log scale, bars side by side): most transactions score near zero.</p></div>
      <div class="card"><h2>Most influential features (global)</h2><div class="chart tall"><canvas id="a5"></canvas></div><p class="note">Mean |TreeSHAP| on the test window. Features are anonymised PCA components.</p></div>
      <div class="card"><h2>Model comparison (test PR-AUC)</h2><div class="chart tall"><canvas id="a6"></canvas></div><p class="note">${esc(a.comparison.note || "")}</p></div>
      <div class="card"><h2>Fraud by transaction category</h2>${empty(esc(a.categories_note))}</div>
      <div class="card"><h2>Fraud patterns</h2><p><b>${fmt(o.flagged)}</b> of ${fmt(o.total)} transactions (${o.flagged_pct.toFixed(3)}%) were flagged. Flagged transactions average <b>${money(o.flagged ? o.flagged_amount / o.flagged : 0)}</b> versus <b>${money(o.avg_amount)}</b> overall.</p>
        <p>Because flagged cases are so rare, a model that labelled everything legitimate would be right ${pct(o.legitimate / o.total, 2)} of the time on this selection, which is why precision and recall matter more than accuracy.</p><p class="note">See Model performance for precision, recall and the confusion matrix, and Explainable AI for why individual transactions were flagged.</p></div></div>`;
    const G = css("--good"), R = css("--bad"), B = css("--accent");
    const opts = { maintainAspectRatio: false, plugins: { legend: { position: "bottom" } } };
    const nL = a.amount_hist.reduce((s, h) => s + h.legitimate, 0), nF = a.amount_hist.reduce((s, h) => s + h.flagged, 0);
    chart($("#a1"), { type: "doughnut", data: { labels: ["Legitimate", "Potentially fraudulent"], datasets: [{ data: [nL, nF], backgroundColor: [G, R], borderWidth: 0 }] }, options: { ...opts, cutout: "62%" } });
    chart($("#a2"), { type: "bar", data: { labels: a.trend.map(t => t.hour + "h"), datasets: [{ label: "Flagged", data: a.trend.map(t => t.flagged), backgroundColor: R }] }, options: { ...opts, scales: { y: { beginAtZero: true, title: { display: true, text: "flagged transactions" } } } } });
    chart($("#a3"), { type: "bar", data: { labels: a.amount_hist.map(lab), datasets: [{ label: "Legitimate", data: a.amount_hist.map(h => h.legitimate), backgroundColor: G }, { label: "Flagged", data: a.amount_hist.map(h => h.flagged), backgroundColor: R }] }, options: { ...opts, scales: { x: { title: { display: true, text: "amount" } }, y: { type: "logarithmic", min: 0.8, title: { display: true, text: "count (log scale)" } } } } });
    chart($("#a4"), { type: "bar", data: { labels: a.prob_hist.map(h => `${h.lo}–${h.hi == null ? 1 : Math.min(h.hi, 1)}`), datasets: [{ label: "Legitimate", data: a.prob_hist.map(h => h.legitimate), backgroundColor: G }, { label: "Flagged", data: a.prob_hist.map(h => h.flagged), backgroundColor: R }] }, options: { ...opts, scales: { y: { type: "logarithmic", min: 0.8, title: { display: true, text: "count (log scale)" } } } } });
    chart($("#a5"), { type: "bar", data: { labels: a.importance.map(i => i.feature), datasets: [{ label: "mean |SHAP|", data: a.importance.map(i => i.mean_abs_shap), backgroundColor: B }] }, options: { ...opts, indexAxis: "y", plugins: { legend: { display: false } } } });
    const cmp = a.comparison.rows || []; chart($("#a6"), { type: "bar", data: { labels: cmp.map(r => r.model), datasets: [{ label: "PR-AUC", data: cmp.map(r => r.pr_auc), backgroundColor: cmp.map(r => /deployed/.test(r.model) ? B : css("--mut")) }] }, options: { ...opts, indexAxis: "y", plugins: { legend: { display: false } }, scales: { x: { min: 0, max: 1 } } } });
  },

  async live(v) {
    v.innerHTML = `<div class="grid" style="grid-template-columns:minmax(0,1.5fr) minmax(0,1fr)">
      <div class="card"><h2>Enter transaction details</h2>
        <div class="row"><button class="btn sec" id="exL">Load a real legitimate example</button><button class="btn sec" id="exF">Load a real fraud example</button><span class="note">Examples are labelled transactions from the held-out replay window.</span></div>
        <form id="lf"><div class="row"><label>Amount<input type="number" step="any" min="0" id="amount" required value="0"></label><label>Time (s, optional)<input type="number" step="any" min="0" id="time"></label>
          <label>Transaction ID (optional)<input type="text" id="tid" maxlength="64" pattern="[A-Za-z0-9_.:\\-]{1,64}"></label></div>
          <h3 style="margin:6px 0">PCA components (as in the ULB dataset)</h3>
          <div class="form-grid">${FEATS.map(f => `<label>${f}<input type="number" step="any" id="f_${f}" value="0" required></label>`).join("")}</div>
          <div class="row" style="margin-top:16px"><button class="btn" id="go" type="submit">Assess risk</button><label style="flex-direction:row;align-items:center;gap:6px"><input type="checkbox" id="persist" checked> save to database</label></div></form></div>
      <div class="card" id="res"><h2>Result</h2>${empty("Submit a transaction to see the model's risk assessment.")}</div></div>`;
    let truth = null;
    const fill = ex => { $("#amount").value = ex.amount; $("#time").value = ex.time ?? ""; $("#tid").value = ""; FEATS.forEach(f => $("#f_" + f).value = ex.features[f]); truth = ex.true_label; toast(`Loaded ${ex.transaction_id} (known label: ${ex.true_label ? "fraud" : "legitimate"})`, "ok"); };
    for (const [id, kind] of [["exL", "legit"], ["exF", "fraud"]]) $("#" + id).onclick = async () => { try { fill(await getJSON(`/api/examples?kind=${kind}`)); } catch (e) { toast(e.message, "err"); } };
    $("#lf").onsubmit = async e => {
      e.preventDefault(); const b = $("#go"); b.disabled = true; $("#res").innerHTML = `<h2>Result</h2>${loading()}`;
      const body = { amount: +$("#amount").value, features: Object.fromEntries(FEATS.map(f => [f, +$("#f_" + f).value])) };
      if ($("#time").value) body.time = +$("#time").value; if ($("#tid").value) body.transaction_id = $("#tid").value;
      try {
        const r = await (await api(`/api/predict?persist=${$("#persist").checked}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })).json();
        $("#res").innerHTML = `<h2>Result</h2><div class="result-head"><div class="big">${(r.fraud_probability * 100).toFixed(2)}%</div><div>${predBadge(r.prediction)} ${badge(r.risk_level + " risk", r.risk_level)}<div class="note">${esc(r.status)} · ${esc(r.transaction_id)}</div></div></div>
          <div class="gauge"><i style="left:${Math.min(100, Math.max(0, Math.sqrt(r.fraud_probability) * 100))}%"></i></div><div class="note">Scale is square-root spaced. Alert threshold ${(r.threshold_high * 100).toFixed(1)}%, watch band from ${(r.threshold_medium * 100).toFixed(2)}%.</div>
          ${truth != null ? `<p class="note">Known label of the loaded example: <b>${truth ? "fraud" : "legitimate"}</b>.</p>` : ""}
          <h3 style="margin-top:16px">What drove this score</h3><div class="chart" style="height:${40 + 34 * r.factors.length}px"><canvas id="fx"></canvas></div>
          ${r.warnings.map(w => `<div class="warn-box">⚠ ${esc(w)}</div>`).join("")}<p class="note" style="margin-top:12px">${esc(r.disclaimer)}${r.stored ? " Saved to the database." : ""}</p>`;
        factorChart($("#fx"), r.factors); toast(`${r.prediction}: ${(r.fraud_probability * 100).toFixed(2)}%`, r.prediction === "Legitimate" ? "ok" : "");
      } catch (err) { $("#res").innerHTML = `<h2>Result</h2>${empty(esc(err.message))}`; toast(err.message, "err"); } finally { b.disabled = false; }
    };
  },

  async bulk(v) {
    v.innerHTML = `<div class="card"><h2>Upload a transaction CSV</h2>
      <div class="drop" id="drop" tabindex="0">Drop a .csv file here or click to choose<br><span class="note">Required columns: V1…V28, Amount · optional: transaction_id, Time, Class (known label) · max 10 MB / 50,000 rows · <a href="/api/template.csv">download template</a></span><input type="file" id="file" accept=".csv,text/csv" hidden></div></div><div id="bres"></div>`;
    const run = async f => {
      if (!f) return; $("#bres").innerHTML = `<div class="card">${loading()}</div>`; const fd = new FormData(); fd.append("file", f);
      try {
        const r = await (await api("/api/predict/batch", { method: "POST", body: fd })).json();
        $("#bres").innerHTML = `<div class="grid g4">${kpi("Rows analysed", fmt(r.rows), esc(r.filename))}${kpi("Legitimate", fmt(r.legitimate), "", "good")}${kpi("Potentially fraudulent", fmt(r.potentially_fraudulent), r.flagged_pct + "% of rows", "bad")}${kpi("Flagged amount", money(r.flagged_amount), "of " + money(r.total_amount) + " total")}</div>
          ${r.labelled_check ? `<div class="card"><h3>Check against the labels in your file</h3>TP ${r.labelled_check.TP} · FP ${r.labelled_check.FP} · FN ${r.labelled_check.FN} · TN ${r.labelled_check.TN} · precision ${pct(r.labelled_check.precision)} · recall ${pct(r.labelled_check.recall)}</div>` : ""}
          <div class="card"><div class="row" style="justify-content:space-between;margin:0 0 10px"><h2 style="margin:0">Highest-risk rows (top 25 of ${fmt(r.rows)})</h2><a class="btn" href="/api/batches/${esc(r.batch_id)}/report.csv" download>Download full report (CSV)</a></div>
          <div class="scroll"><table><thead><tr><th>Transaction ID</th><th class="num">Amount</th><th>Probability</th><th>Prediction</th><th>Risk</th><th>Status</th></tr></thead><tbody>${r.preview.map(x => `<tr><td>${esc(x.transaction_id)}</td><td class="num">${money(x.amount)}</td><td>${(x.fraud_probability * 100).toFixed(2)}%</td><td>${predBadge(x.prediction)}</td><td>${badge(x.risk_level, x.risk_level)}</td><td>${esc(x.status)}</td></tr>`).join("")}</tbody></table></div>
          <p class="note">Processed in ${r.seconds}s and saved (batch ${esc(r.batch_id)}). ${esc(r.disclaimer)}</p></div>`;
        toast(`Analysed ${fmt(r.rows)} rows`, "ok");
      } catch (e) { $("#bres").innerHTML = `<div class="card"><h2>Upload failed</h2><p>${esc(e.message)}</p></div>`; toast(e.message, "err"); }
    };
    const d = $("#drop"), fi = $("#file"); d.onclick = () => fi.click(); d.onkeydown = e => e.key === "Enter" && fi.click(); fi.onchange = () => run(fi.files[0]);
    d.ondragover = e => { e.preventDefault(); d.classList.add("over"); }; d.ondragleave = () => d.classList.remove("over"); d.ondrop = e => { e.preventDefault(); d.classList.remove("over"); run(e.dataTransfer.files[0]); };
  },

  async performance(v) {
    const m = await getJSON("/api/performance"), c = m.confusion;
    v.innerHTML = `<div class="grid g4">${kpi("Precision", pct(m.precision), "alerts that were fraud")}${kpi("Recall (sensitivity)", pct(m.recall), "frauds caught")}${kpi("F1-score", m.f1.toFixed(3))}${kpi("Specificity", pct(m.specificity, 3), "legitimate correctly cleared")}
      ${kpi("Balanced accuracy", pct(m.balanced_accuracy), "mean of recall and specificity")}${kpi("ROC-AUC", m.roc_auc.toFixed(3))}${kpi("PR-AUC", m.pr_auc.toFixed(3), `fraud rate ${(m.prevalence * 100).toFixed(3)}%`)}${kpi("False-positive / false-negative rate", `${pct(m.fpr, 3)} / ${pct(m.fnr)}`)}</div>
      <div class="grid g3"><div class="card"><h2>Confusion matrix</h2><div class="cm"><div class="h"></div><div class="h">Predicted legitimate</div><div class="h">Predicted fraud</div>
        <div class="h">Actually<br>legitimate</div><div class="tn"><b>${fmt(c.TN)}</b>TN</div><div class="fp"><b>${fmt(c.FP)}</b>FP</div>
        <div class="h">Actually<br>fraud</div><div class="fn"><b>${fmt(c.FN)}</b>FN</div><div class="tp"><b>${fmt(c.TP)}</b>TP</div></div>
        <p class="note">${fmt(m.n)} test transactions, ${m.frauds} frauds, threshold ${(m.threshold * 100).toFixed(1)}%. Accuracy ${pct(m.accuracy, 3)} sounds high, but predicting "legitimate" for everything scores ${pct(m.accuracy_no_fraud_baseline, 3)}.</p></div>
        <div class="card"><h2>ROC curve</h2><div class="chart"><canvas id="p1"></canvas></div></div><div class="card"><h2>Precision–recall curve</h2><div class="chart"><canvas id="p2"></canvas></div></div></div>
      <div class="card"><h3>Read with care</h3><p>${esc(m.caveats)} Window: ${esc(m.window)}. The test window contains only ${m.frauds} frauds, so every number here has wide uncertainty (see the paper for bootstrap intervals).</p></div>`;
    const line = (id, data, xl, yl, extra) => chart($(id), { type: "scatter", data: { datasets: [{ data: data.map(([x, y]) => ({ x, y })), showLine: true, borderColor: css("--accent"), backgroundColor: css("--accent"), pointRadius: 0, borderWidth: 2 }, ...(extra || [])] }, options: { maintainAspectRatio: false, plugins: { legend: { display: false } }, scales: { x: { min: 0, max: 1, title: { display: true, text: xl } }, y: { min: 0, max: 1, title: { display: true, text: yl } } } } });
    line("#p1", m.roc_curve, "false-positive rate", "true-positive rate", [{ data: [{ x: 0, y: 0 }, { x: 1, y: 1 }], showLine: true, borderColor: css("--mut"), borderDash: [5, 5], pointRadius: 0, borderWidth: 1 }]);
    line("#p2", m.pr_curve, "recall", "precision", [{ data: [{ x: 0, y: m.prevalence }, { x: 1, y: m.prevalence }], showLine: true, borderColor: css("--mut"), borderDash: [5, 5], pointRadius: 0, borderWidth: 1 }]);
  },

  async explain(v) {
    const [g, t] = await Promise.all([getJSON("/api/explain/global"), getJSON(`/api/transactions?${src()}&prediction=fraud&sort=-fraud_prob&page_size=12`)]);
    v.innerHTML = `<div class="grid g2"><div class="card"><h2>Global feature importance</h2><div class="chart tall"><canvas id="e1"></canvas></div><p class="note">${esc(g.note)}</p></div>
      <div class="card"><h2>Explain a flagged transaction</h2>${t.total ? `<div class="scroll"><table><thead><tr><th>Transaction ID</th><th class="num">Amount</th><th>Probability</th><th></th></tr></thead><tbody>${t.items.map(r => `<tr><td>${esc(r.transaction_id)}</td><td class="num">${money(r.amount)}</td><td>${(r.fraud_probability * 100).toFixed(1)}%</td><td><button class="link" data-id="${r.id}">Explain</button></td></tr>`).join("")}</tbody></table></div><p class="note">Highest-probability flagged transactions in the selected data source. Pick one to see the factors behind its score.</p>` : empty(EMPTY_HINT)}</div></div>
      <div class="card" id="ex1"><h3>Selected transaction</h3>${empty("Choose a flagged transaction to explain.")}</div>`;
    chart($("#e1"), { type: "bar", data: { labels: g.importance.slice(0, 15).map(i => i.feature), datasets: [{ label: "All test transactions", data: g.importance.slice(0, 15).map(i => i.mean_abs_shap), backgroundColor: css("--accent") }, { label: "Fraud cases only", data: g.importance.slice(0, 15).map(i => i.mean_abs_shap_frauds), backgroundColor: css("--bad") }] }, options: { maintainAspectRatio: false, indexAxis: "y", plugins: { legend: { position: "bottom" } } } });
    document.querySelectorAll("#view [data-id]").forEach(b => b.onclick = async () => {
      try { const r = await getJSON(`/api/transactions/${b.dataset.id}/explain`); $("#ex1").innerHTML = explainHTML(r); factorChart($("#fx"), r.factors); $("#ex1").scrollIntoView({ behavior: "smooth" }); } catch (e) { toast(e.message, "err"); }
    });
  }
};

function explainHTML(r) {
  return `<h2>${esc(r.transaction_id)}</h2><div class="result-head"><div class="big">${(r.fraud_probability * 100).toFixed(2)}%</div><div>${predBadge(r.prediction)} ${badge(r.risk_level + " risk", r.risk_level)}<div class="note">Amount ${money(r.amount)}${r.true_label != null ? " · known label: " + (r.true_label ? "fraud" : "legitimate") : ""}</div></div></div>
  <h3 style="margin-top:14px">Factors behind this score</h3><div class="chart" style="height:${40 + 34 * r.factors.length}px"><canvas id="fx"></canvas></div>
  <p class="note">Bars show each feature's contribution to the model's log-odds (exact TreeSHAP). Red pushes toward fraud, green toward legitimate. Features are anonymised PCA components, so they describe the model's behaviour, not a real-world cause.</p>${r.warnings.map(w => `<div class="warn-box">⚠ ${esc(w)}</div>`).join("")}`;
}
function factorChart(canvas, fs) {
  chart(canvas, { type: "bar", data: { labels: fs.map(f => `${f.feature} = ${Number(f.value).toPrecision(3)}`), datasets: [{ data: fs.map(f => f.contribution), backgroundColor: fs.map(f => f.contribution > 0 ? css("--bad") : css("--good")) }] }, options: { maintainAspectRatio: false, indexAxis: "y", plugins: { legend: { display: false } }, scales: { x: { title: { display: true, text: "contribution to fraud score (log-odds)" } } } } });
}
async function showExplain(id) {
  try { const r = await getJSON(`/api/transactions/${id}/explain`); $("#mbody").innerHTML = explainHTML(r); $("#modal").showModal(); factorChart($("#fx"), r.factors); } catch (e) { toast(e.message, "err"); }
}

/* ------------------------------------------------------------------ router */
async function route() {
  const p = (location.hash || "#overview").slice(1); const name = pages[p] ? p : "overview";
  charts.forEach(c => c.destroy()); charts = []; document.querySelectorAll("#nav a").forEach(a => a.classList.toggle("on", a.dataset.p === name));
  $("#title").textContent = TITLES[name]; $("#side").classList.remove("open"); const v = $("#view"); v.innerHTML = loading();
  try { await pages[name](v); } catch (e) { v.innerHTML = `<div class="card"><h2>Something went wrong</h2><p>${esc(e.message)}</p></div>`; toast(e.message, "err"); }
}
$("#source").value = state.source; $("#source").onchange = e => { state.source = e.target.value; localStorage.setItem("source", state.source); state.page = 1; route(); };
$("#menu").onclick = () => $("#side").classList.toggle("open"); $("#mclose").onclick = () => $("#modal").close();
const th = localStorage.getItem("theme") || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"); document.documentElement.dataset.theme = th;
$("#theme").onclick = () => { const n = document.documentElement.dataset.theme === "dark" ? "light" : "dark"; document.documentElement.dataset.theme = n; localStorage.setItem("theme", n); route(); };
addEventListener("hashchange", route); route();
