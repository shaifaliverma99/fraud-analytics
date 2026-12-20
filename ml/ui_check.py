"""End-to-end UI check with headless Chromium against a RUNNING server: visits every page, uses the live form and CSV upload, saves screenshots,
and fails if any page throws a JavaScript error. Usage: python ml/ui_check.py http://127.0.0.1:8099 docs/screenshots"""
import sys, io, re, pandas as pd
from pathlib import Path
from playwright.sync_api import sync_playwright
base, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True); errors, report = [], []
df = pd.read_csv("data/raw/creditcard.csv"); te = df[df.Time / 3600 >= 36]; sample = pd.concat([te[te.Class == 1].head(30), te[te.Class == 0].head(170)]).sample(frac=1, random_state=0)
sample.to_csv("/tmp/ui_sample.csv", index=False); open("/tmp/ui_bad.csv", "w").write("a,b\n1,2\n")
with sync_playwright() as p:
    b = p.chromium.launch(); pg = b.new_page(viewport={"width": 1440, "height": 900}); pg.on("pageerror", lambda e: errors.append(str(e))); pg.on("console", lambda m: m.type == "error" and "status of 422" not in m.text and errors.append(m.text))  # the deliberate bad-file upload logs one expected 422
    for name in ["overview", "monitoring", "analytics", "performance", "explain"]:
        pg.goto(f"{base}/#{name}"); pg.wait_for_load_state("networkidle"); pg.wait_for_timeout(900); pg.screenshot(path=str(out / f"{name}.png"), full_page=True); report.append((name, "ok"))
    # monitoring: filter + modal
    pg.goto(f"{base}/#monitoring"); pg.wait_for_selector("#tbl table"); pg.select_option("#frisk", "High"); pg.click("#fgo"); pg.wait_for_timeout(700)
    rows = pg.locator("#tbl tbody tr").count(); pg.locator("#tbl [data-id]").first.click(); pg.wait_for_selector("#modal[open] canvas"); pg.wait_for_timeout(500)
    pg.screenshot(path=str(out / "explain_modal.png")); report.append(("monitoring filter High rows=%d + modal" % rows, "ok")); pg.keyboard.press("Escape")
    # live form
    pg.goto(f"{base}/#live"); pg.wait_for_selector("#lf"); pg.click("#exF"); pg.wait_for_timeout(600); pg.click("#go"); pg.wait_for_selector("#res .big"); pg.wait_for_timeout(600)
    fraud_txt = pg.inner_text("#res .big"); pg.screenshot(path=str(out / "live_detection.png"), full_page=True)
    pg.click("#exL"); pg.wait_for_timeout(500); pg.click("#go"); pg.wait_for_timeout(1200); legit_txt = pg.inner_text("#res .big"); report.append((f"live: fraud example -> {fraud_txt}, legit example -> {legit_txt}", "ok"))
    # bulk upload (good) and bad file
    pg.goto(f"{base}/#bulk"); pg.wait_for_selector("#drop"); pg.set_input_files("#file", "/tmp/ui_sample.csv"); pg.wait_for_selector("#bres table"); pg.wait_for_timeout(600)
    kp = pg.inner_text("#bres .grid"); pg.screenshot(path=str(out / "bulk_analysis.png"), full_page=True)
    with pg.expect_download() as d: pg.click("a:has-text('Download full report')")
    dl = d.value; text = Path(dl.path()).read_text(); n = len(text.strip().splitlines()) - 1; report.append((f"bulk: 200 rows uploaded, report rows={n}, kpis={re.sub(chr(10)+'+', ' | ', kp)[:120]}", "ok"))
    pg.set_input_files("#file", "/tmp/ui_bad.csv"); pg.wait_for_selector("#bres h2:has-text('Upload failed')"); report.append(("bulk: bad file -> " + pg.inner_text("#bres p")[:110], "ok"))
    pg.set_viewport_size({"width": 390, "height": 800}); pg.goto(f"{base}/#overview"); pg.wait_for_timeout(1200); pg.screenshot(path=str(out / "overview_mobile.png"), full_page=True)
    b.close()
for r in report: print(r[1], "-", r[0])
print("JS errors:", errors or "none"); sys.exit(1 if errors else 0)
