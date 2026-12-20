import io, json, time
import numpy as np, pandas as pd
from fastapi.testclient import TestClient
from app.main import create_app
from app.schemas import FEATURES
from conftest import csv_bytes, make_settings, needs_data, payload, upload


def test_health_and_model_info(client):
    h = client.get("/api/health").json(); assert h["status"] == "ok" and h["model_loaded"] and h["stored_predictions"] == 0
    m = client.get("/api/model").json(); assert m["features"][-1] == "Amount" and "not a financial decision" in m["disclaimer"].lower()
    assert client.get("/docs").status_code == 200 and client.get("/openapi.json").status_code == 200


def test_dashboard_and_security_headers(client):
    r = client.get("/"); assert r.status_code == 200 and "Card Fraud Monitor" in r.text and r.headers["x-content-type-options"] == "nosniff"


@needs_data
def test_single_prediction_on_known_fraud_and_legitimate(client, real_rows):
    fr = real_rows[real_rows.Class == 1]; lg = real_rows[real_rows.Class == 0]
    hits = [client.post("/api/predict", json=payload(fr.iloc[i])).json() for i in range(30)]
    assert sum(h["prediction"] == "Potentially fraudulent" for h in hits) >= 15      # recall is ~72% on this window; 30 frauds, so >=15 is a loose floor
    assert all(0 <= h["fraud_probability"] <= 1 and h["factors"] and h["disclaimer"] for h in hits)
    cleared = [client.post("/api/predict", json=payload(lg.iloc[i])).json() for i in range(200)]
    assert sum(c["prediction"] == "Legitimate" for c in cleared) >= 195


@needs_data
def test_api_scores_equal_direct_model_scores(client, real_rows):
    from app.config import Settings; from app.model_service import ModelService
    S = Settings(); svc = ModelService(S.model_path, S.card_path, S.artifacts_dir); rows = real_rows.sample(40, random_state=3)
    direct = svc.score(rows[svc.features])[1]; api = [client.post("/api/predict", json=payload(r)).json()["fraud_probability"] for _, r in rows.iterrows()]
    assert np.allclose(direct, api, atol=1e-9)           # predictions come from the model, not from anything else


def test_persist_false_does_not_store(client):
    assert client.post("/api/predict?persist=false", json=payload()).json()["stored"] is False
    assert client.get("/api/health").json()["stored_predictions"] == 0
    assert client.post("/api/predict", json=payload(transaction_id="ABC-1")).json()["stored"] is True
    assert client.get("/api/health").json()["stored_predictions"] == 1


def test_single_prediction_validation_errors(client):
    bad = [payload(amount=-5), {"amount": 5}, payload(transaction_id="bad id<script>"), {**payload(), "features": {"V1": 1.0}},
           {**payload(), "features": {**payload()["features"], "Vx": 1.0}}, payload(amount="abc"), payload(true_label=7), payload(time=-1)]
    for b in bad:
        r = client.post("/api/predict", json=b); assert r.status_code == 422, (b, r.text[:200])
    assert client.post("/api/predict", content="not json", headers={"content-type": "application/json"}).status_code == 422
    assert client.get("/api/health").json()["stored_predictions"] == 0                  # nothing stored from rejected requests


def _frame(n=50, labelled=True):
    rng = np.random.default_rng(0); df = pd.DataFrame(rng.normal(size=(n, 28)), columns=FEATURES); df["Amount"] = rng.uniform(1, 500, n)
    if labelled: df["Class"] = (rng.random(n) < 0.1).astype(int)
    return df


def test_bulk_upload_counts_and_report(client):
    df = _frame(60); r = upload(client, csv_bytes(df)); assert r.status_code == 200, r.text; j = r.json()
    assert j["rows"] == 60 and j["legitimate"] + j["potentially_fraudulent"] == 60 and abs(j["total_amount"] - df.Amount.sum()) < 1e-6
    assert j["labelled_check"]["TP"] + j["labelled_check"]["FN"] == int(df.Class.sum())
    rep = client.get(f"/api/batches/{j['batch_id']}/report.csv"); assert rep.status_code == 200 and rep.headers["content-type"].startswith("text/csv")
    out = pd.read_csv(io.StringIO(rep.text)); assert len(out) == 60 and set(out.prediction) <= {"Legitimate", "Potentially fraudulent"}
    assert (out.prediction.eq("Potentially fraudulent").sum()) == j["potentially_fraudulent"]
    assert client.get("/api/batches/doesnotexist/report.csv").status_code == 404 and client.get("/api/batches/..%2Fx/report.csv").status_code in (400, 404)


def test_bulk_accepts_case_insensitive_headers_and_ids(client):
    df = _frame(5, labelled=False).rename(columns={"Amount": "amount", "V1": "v1"}); df.insert(0, "transaction_id", [f"T{i}" for i in range(5)])
    assert upload(client, csv_bytes(df)).status_code == 200
    ids = [t["transaction_id"] for t in client.get("/api/transactions?sort=id").json()["items"]]; assert ids == ["T0", "T1", "T2", "T3", "T4"]


def test_bulk_error_handling(tmp_path):
    with TestClient(create_app(make_settings(tmp_path, max_rows=20, max_upload_mb=1))) as c:
        good = _frame(10)
        assert upload(c, b"", "x.csv").status_code == 422                                         # empty file
        assert upload(c, csv_bytes(good), "x.txt").status_code == 415                             # wrong extension
        assert upload(c, b"a,b\n1,2\n").status_code == 422                                        # missing columns
        assert upload(c, csv_bytes(good.drop(columns=["V3"]))).status_code == 422
        assert upload(c, csv_bytes(good.assign(Amount=-1))).status_code == 422                    # negative amount
        x = good.copy(); x.loc[2, "V5"] = np.nan; r = upload(c, csv_bytes(x)); assert r.status_code == 422 and "row" in r.json()["detail"]
        x = good.copy().astype({"V1": object}); x.loc[1, "V1"] = "oops"; assert upload(c, csv_bytes(x)).status_code == 422
        assert upload(c, csv_bytes(good.assign(Class=3))).status_code == 422
        assert upload(c, csv_bytes(good.assign(transaction_id="A"))).status_code == 422           # duplicate ids
        assert upload(c, csv_bytes(good.assign(transaction_id=[f"<b>{i}" for i in range(10)]))).status_code == 422
        assert upload(c, csv_bytes(_frame(21))).status_code == 413                                # row limit
        assert upload(c, b"\xff\xfe\x00bad").status_code == 422                                   # not UTF-8 text
        assert upload(c, b"x" * (1024 * 1024 + 10)).status_code == 413                            # size limit
        assert c.get("/api/health").json()["stored_predictions"] == 0                             # nothing stored from any rejected upload
        assert upload(c, csv_bytes(good)).status_code == 200


def test_transactions_listing_filters_sort_and_pagination(client):
    upload(client, csv_bytes(_frame(80)))
    d = client.get("/api/transactions?page_size=10&sort=-fraud_prob").json(); p = [x["fraud_probability"] for x in d["items"]]
    assert d["total"] == 80 and len(p) == 10 and p == sorted(p, reverse=True)
    assert client.get("/api/transactions?page=9&page_size=10").json()["items"] == []
    hi = client.get("/api/transactions?risk=High&page_size=200").json(); assert all(x["risk_level"] == "High" for x in hi["items"])
    assert all(x["fraud_probability"] >= 0.5 for x in client.get("/api/transactions?min_prob=0.5&page_size=200").json()["items"])
    assert client.get("/api/transactions?sort=drop_table").status_code == 400 and client.get("/api/transactions?page_size=5000").status_code == 422
    assert client.get("/api/transactions?q=%25%27%3B--").status_code == 200                        # odd search text is handled safely


def test_explain_endpoint(client):
    client.post("/api/predict", json=payload(transaction_id="E1")); item = client.get("/api/transactions?q=E1").json()["items"][0]
    e = client.get(f"/api/transactions/{item['id']}/explain").json(); assert len(e["factors"]) == 10 and e["transaction_id"] == "E1"
    assert client.get("/api/transactions/999999/explain").status_code == 404


def test_overview_numbers_come_from_stored_rows(client):
    df = _frame(100); j = upload(client, csv_bytes(df)).json(); o = client.get("/api/overview?source=upload").json(); lc = j["labelled_check"]
    assert o["total"] == 100 and o["flagged"] == j["potentially_fraudulent"] and o["legitimate"] == 100 - o["flagged"]
    assert abs(o["total_amount"] - df.Amount.sum()) < 1e-6 and abs(o["avg_amount"] - df.Amount.mean()) < 1e-6
    assert o["labelled_counts"] == dict(TP=lc["TP"], FP=lc["FP"], FN=lc["FN"])
    assert client.get("/api/overview?source=live").json()["total"] == 0                          # source filter separates data
    a = client.get("/api/analytics?source=upload").json(); assert sum(h["legitimate"] + h["flagged"] for h in a["amount_hist"]) == 100 and sum(a["risk_counts"].values()) == 100


def test_empty_database_endpoints_do_not_fail(client):
    o = client.get("/api/overview").json(); assert o["total"] == 0 and o["detection_rate"] is None
    assert client.get("/api/analytics").status_code == 200 and client.get("/api/examples?kind=fraud").status_code == 404


def test_api_key_required_when_configured(tmp_path):
    with TestClient(create_app(make_settings(tmp_path, api_key="s3cret"))) as c:
        assert c.post("/api/predict", json=payload()).status_code == 401
        assert c.post("/api/predict", json=payload(), headers={"X-API-Key": "wrong"}).status_code == 401
        assert c.post("/api/predict", json=payload(), headers={"X-API-Key": "s3cret"}).status_code == 200
        assert c.get("/api/health").status_code == 200                                            # read-only health stays open


def test_rate_limit(tmp_path):
    with TestClient(create_app(make_settings(tmp_path, rate_limit_per_min=5))) as c:
        codes = [c.get("/api/health").status_code for _ in range(8)]; assert codes[:5] == [200] * 5 and 429 in codes[5:]


def test_unhandled_errors_do_not_leak_details(tmp_path):
    app = create_app(make_settings(tmp_path))
    @app.get("/api/boom")
    def boom(): raise RuntimeError("secret internal detail")
    with TestClient(app, raise_server_exceptions=False) as c:
        r = c.get("/api/boom"); assert r.status_code == 500 and "secret" not in r.text


def test_persistence_survives_restart(tmp_path):
    s = make_settings(tmp_path)
    with TestClient(create_app(s)) as c1:
        c1.post("/api/predict", json=payload(transaction_id="KEEP-1")); bid = upload(c1, csv_bytes(_frame(30))).json()["batch_id"]
    with TestClient(create_app(s)) as c2:                                                      # a brand-new app and engine on the same file
        assert c2.get("/api/health").json()["stored_predictions"] == 31
        assert c2.get("/api/transactions?q=KEEP-1").json()["total"] == 1 and c2.get(f"/api/batches/{bid}/report.csv").status_code == 200


def test_logs_do_not_contain_transaction_data(client, caplog):
    import logging; caplog.set_level(logging.INFO)
    client.post("/api/predict", json=payload(transaction_id="SENSITIVE-ID-123", amount=98765.4321))
    assert "98765" not in caplog.text and "SENSITIVE-ID" not in caplog.text.replace("tx=SENSITIVE-ID-123", "")


def test_performance_single_and_batch(client):
    lat = []
    for _ in range(30):
        t = time.perf_counter(); client.post("/api/predict?persist=false", json=payload()); lat.append(time.perf_counter() - t)
    assert np.percentile(lat, 95) < 0.5, f"p95 single prediction {np.percentile(lat, 95):.3f}s"
    t = time.perf_counter(); r = upload(client, csv_bytes(_frame(10_000, labelled=False))); dt = time.perf_counter() - t
    assert r.status_code == 200 and r.json()["rows"] == 10_000 and dt < 20, f"10k-row batch took {dt:.1f}s"
    print(f"\nperformance: single p95 {1000 * np.percentile(lat, 95):.0f} ms; 10,000-row batch {dt:.2f} s")
