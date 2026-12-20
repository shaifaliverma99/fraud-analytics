"""FastAPI application: REST API + the dashboard (static single-page app). Run: uvicorn --factory app.main:create_app"""
import io, json, logging, math, time, uuid
from pathlib import Path
import numpy as np, pandas as pd
from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from sqlalchemy import case, func, insert, select

from .config import Settings
from .db import Prediction, make_engine, make_session_factory, utcnow
from .model_service import DISCLAIMER, ModelService
from .schemas import FEATURES, STATUS, PredictionOut, TransactionIn
from .security import RateLimiter, require_key

log = logging.getLogger("fraudapp")
STATIC = Path(__file__).parent / "static"
SOURCES = {"live", "upload", "ulb_replay"}


def _load(settings, name):
    try: return json.load(open(settings.artifacts_dir / name))
    except FileNotFoundError: return None


def create_app(settings: Settings | None = None) -> FastAPI:
    s = settings or Settings()
    logging.basicConfig(level=s.log_level, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    if s.database_url.startswith("sqlite:///"): Path(s.database_url[10:]).parent.mkdir(parents=True, exist_ok=True)
    engine = make_engine(s.database_url); Session = make_session_factory(engine); svc = ModelService(s.model_path, s.card_path, s.artifacts_dir)
    app = FastAPI(title="Card-fraud risk assessment API", version="1.0.0",
                  description="Research demonstration. " + DISCLAIMER + " Scores come from the trained XGBoost model in models/xgb_fraud.json.")
    app.state.settings, app.state.svc, app.state.Session = s, svc, Session
    if s.cors_origins: app.add_middleware(CORSMiddleware, allow_origins=s.cors_origins, allow_methods=["GET", "POST"], allow_headers=["X-API-Key", "Content-Type"])
    app.add_middleware(RateLimiter, per_min=s.rate_limit_per_min, upload_per_min=s.upload_limit_per_min)
    key_dep = Depends(require_key(s))

    @app.middleware("http")
    async def access_log(request: Request, call_next):  # method, path, status, time only: never request bodies or transaction data
        t0 = time.perf_counter(); resp = await call_next(request)
        if request.url.path.startswith("/api/"): log.info("%s %s -> %s (%.0f ms)", request.method, request.url.path, resp.status_code, 1000 * (time.perf_counter() - t0))
        resp.headers.setdefault("X-Content-Type-Options", "nosniff"); resp.headers.setdefault("Referrer-Policy", "no-referrer"); return resp

    # ---------------------------------------------------------------------------------------------------- helpers
    def src_filter(q, source):
        return q.where(Prediction.source == source) if source and source != "all" else q

    def store(session, df, probs_etc, source, batch_id=None, tx_ids=None, tx_time=None, labels=None):
        raw, prob, lvl, lab = probs_etc; now = utcnow(); rows = []
        for i in range(len(df)):
            rows.append(dict(tx_id=tx_ids[i], source=source, batch_id=batch_id, created_at=now, tx_time=None if tx_time is None or tx_time[i] != tx_time[i] else float(tx_time[i]),
                             amount=float(df["Amount"].iloc[i]), raw_score=float(raw[i]), fraud_prob=float(prob[i]), risk_level=str(lvl[i]), predicted_label=int(lab[i]),
                             true_label=None if labels is None or labels[i] != labels[i] else int(labels[i]), features=json.dumps({f: float(df[f].iloc[i]) for f in FEATURES})))
        for k in range(0, len(rows), 5000): session.execute(insert(Prediction), rows[k:k + 5000])
        session.commit()

    def model_frame(feat_rows, amounts):
        df = pd.DataFrame(feat_rows, columns=FEATURES); df["Amount"] = amounts; return df[svc.features]

    # ---------------------------------------------------------------------------------------------------- core API
    @app.get("/api/health", tags=["system"])
    def health():
        with Session() as ss: n = ss.scalar(select(func.count(Prediction.id)))
        return dict(status="ok", model_loaded=True, stored_predictions=n, thresholds=dict(high=svc.thr_high, medium=svc.thr_medium))

    @app.get("/api/model", tags=["system"])
    def model_info():
        c = svc.card; return dict(features=svc.features, trained_on=c["trained_on"], calibrated_and_thresholded_on=c["calibrated_and_thresholded_on"],
                                  review_cost_assumption=c["review_cost_assumption"], threshold_high=svc.thr_high, threshold_medium=svc.thr_medium,
                                  test_report=c["test_report"], limitations=c["limitations"], disclaimer=DISCLAIMER,
                                  risk_levels=dict(High="calibrated probability >= alert threshold (cost-tuned on validation)", Medium="probability in the top-0.5% alert budget on validation",
                                                   Low="below both"))

    @app.post("/api/predict", response_model=PredictionOut, tags=["prediction"], dependencies=[key_dep])
    def predict(tx: TransactionIn, persist: bool = True):
        df = model_frame([[tx.features[f] for f in FEATURES]], [tx.amount]); res = svc.score(df)
        tid = tx.transaction_id or "TX-" + uuid.uuid4().hex[:12]; now = utcnow()
        if persist:
            with Session() as ss: store(ss, df, res, "live", tx_ids=[tid], tx_time=[tx.time if tx.time is not None else float("nan")], labels=[tx.true_label if tx.true_label is not None else float("nan")])
        lvl = str(res[2][0]); prob = float(res[1][0]); log.info("predict tx=%s level=%s persisted=%s", tid, lvl, persist)
        return PredictionOut(transaction_id=tid, prediction="Potentially fraudulent" if res[3][0] else "Legitimate", risk_level=lvl, status=STATUS[lvl], fraud_probability=prob,
                             risk_score=int(round(100 * prob)), raw_model_score=float(res[0][0]), threshold_high=svc.thr_high, threshold_medium=svc.thr_medium,
                             factors=svc.explain(df)[0], warnings=svc.warnings({**tx.features, "Amount": tx.amount}), stored=persist, created_at=now.isoformat() + "Z", disclaimer=DISCLAIMER)

    def parse_csv(raw: bytes):
        try: df = pd.read_csv(io.BytesIO(raw), nrows=s.max_rows + 1, encoding="utf-8-sig")
        except UnicodeDecodeError: raise HTTPException(422, "The file is not valid UTF-8 text. Export it as a UTF-8 CSV.")
        except (pd.errors.ParserError, pd.errors.EmptyDataError) as e: raise HTTPException(422, f"Could not read the file as CSV: {str(e)[:150]}")
        if len(df) > s.max_rows: raise HTTPException(413, f"Too many rows: the limit is {s.max_rows:,} per upload.")
        if len(df) == 0: raise HTTPException(422, "The CSV has a header but no rows.")
        df.columns = [str(c).strip() for c in df.columns]; low = {c.lower(): c for c in df.columns}
        if len(low) != len(df.columns): raise HTTPException(422, "Duplicate column names (case-insensitive) in the CSV header.")
        ren = {}
        for f in FEATURES + ["Amount", "Time", "Class", "transaction_id"]:
            if f.lower() in low and low[f.lower()] != f: ren[low[f.lower()]] = f
        df = df.rename(columns=ren); need = FEATURES + ["Amount"]; miss = [c for c in need if c not in df.columns]
        if miss: raise HTTPException(422, f"Missing required columns: {miss[:10]}{' ...' if len(miss) > 10 else ''}. Required: V1..V28 and Amount (optional: Time, Class, transaction_id).")
        for c in need + [c for c in ("Time", "Class") if c in df.columns]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        bad = df[need].isna().any(axis=1) | ~np.isfinite(df[need].to_numpy(dtype=float)).all(axis=1)
        if bad.any(): raise HTTPException(422, f"{int(bad.sum())} row(s) have missing, non-numeric or infinite values in required columns (first rows: {[int(i) + 2 for i in np.where(bad)[0][:5]]}; line numbers include the header).")
        if (df["Amount"] < 0).any(): raise HTTPException(422, "Amount must be non-negative.")
        if "Class" in df and not df["Class"].dropna().isin([0, 1]).all(): raise HTTPException(422, "Class, if present, must contain only 0 or 1.")
        if "transaction_id" in df:
            ids = df["transaction_id"].astype(str).str.strip()
            if ids.duplicated().any(): raise HTTPException(422, "Duplicate transaction_id values in the file.")
            if not ids.str.match(r"^[A-Za-z0-9_.:\-]{1,64}$").all(): raise HTTPException(422, "transaction_id may contain only letters, digits, _ . : - (max 64).")
        return df

    @app.post("/api/predict/batch", tags=["prediction"], dependencies=[key_dep])
    async def predict_batch(file: UploadFile = File(...)):
        t0 = time.perf_counter(); name = (file.filename or "upload.csv")[:120]
        if not name.lower().endswith(".csv"): raise HTTPException(415, "Only .csv files are accepted.")
        raw = await file.read(s.max_upload_mb * 1024 * 1024 + 1)
        if len(raw) > s.max_upload_mb * 1024 * 1024: raise HTTPException(413, f"File too large: the limit is {s.max_upload_mb} MB.")
        df = parse_csv(raw); res = svc.score(model_frame(df[FEATURES].to_numpy(), df["Amount"].to_numpy()))
        bid = uuid.uuid4().hex[:12]; tx_ids = df["transaction_id"].astype(str).str.strip().tolist() if "transaction_id" in df else [f"{bid}-{i + 1:06d}" for i in range(len(df))]
        labels = df["Class"].to_numpy(dtype=float) if "Class" in df else None; times = df["Time"].to_numpy(dtype=float) if "Time" in df else None
        with Session() as ss: store(ss, df, res, "upload", batch_id=bid, tx_ids=tx_ids, tx_time=times, labels=labels)
        lab, lvl = res[3], res[2]; out = dict(batch_id=bid, filename=name, rows=len(df), legitimate=int((lab == 0).sum()), potentially_fraudulent=int(lab.sum()),
                                             watch=int((lvl == "Medium").sum()), flagged_pct=round(100 * float(lab.mean()), 3), total_amount=float(df["Amount"].sum()),
                                             flagged_amount=float(df["Amount"][lab == 1].sum()), seconds=round(time.perf_counter() - t0, 3), disclaimer=DISCLAIMER)
        if labels is not None and not np.isnan(labels).all():
            k = ~np.isnan(labels); y = labels[k].astype(int); p = lab[k]; tp, fp, fn = int(((p == 1) & (y == 1)).sum()), int(((p == 1) & (y == 0)).sum()), int(((p == 0) & (y == 1)).sum())
            out["labelled_check"] = dict(labelled_rows=int(k.sum()), TP=tp, FP=fp, FN=fn, TN=int(((p == 0) & (y == 0)).sum()), precision=tp / (tp + fp) if tp + fp else None, recall=tp / (tp + fn) if tp + fn else None)
        log.info("batch %s rows=%d flagged=%d seconds=%.2f", bid, len(df), int(lab.sum()), out["seconds"])
        with Session() as ss:
            out["preview"] = [row_dict(r) for r in ss.scalars(select(Prediction).where(Prediction.batch_id == bid).order_by(Prediction.fraud_prob.desc()).limit(25))]
        return out

    def row_dict(r: Prediction):
        return dict(id=r.id, transaction_id=r.tx_id, source=r.source, batch_id=r.batch_id, created_at=r.created_at.isoformat() + "Z", tx_time=r.tx_time, amount=r.amount,
                    fraud_probability=r.fraud_prob, prediction="Potentially fraudulent" if r.predicted_label else "Legitimate", risk_level=r.risk_level,
                    status=STATUS[r.risk_level], true_label=r.true_label)

    @app.get("/api/template.csv", tags=["prediction"])
    def template():
        return Response(",".join(["transaction_id", "Time"] + FEATURES + ["Amount", "Class"]) + "\n", media_type="text/csv",
                        headers={"Content-Disposition": 'attachment; filename="transactions_template.csv"'})

    @app.get("/api/batches/{batch_id}/report.csv", tags=["prediction"])
    def batch_report(batch_id: str):
        if not batch_id.isalnum() or len(batch_id) > 32: raise HTTPException(400, "Invalid batch id")
        with Session() as ss: rows = list(ss.scalars(select(Prediction).where(Prediction.batch_id == batch_id).order_by(Prediction.id)))
        if not rows: raise HTTPException(404, "Batch not found")
        df = pd.DataFrame([dict(transaction_id=r.tx_id, amount=r.amount, time=r.tx_time, fraud_probability=round(r.fraud_prob, 6), prediction="Potentially fraudulent" if r.predicted_label else "Legitimate",
                                risk_level=r.risk_level, status=STATUS[r.risk_level], true_label=r.true_label) for r in rows])
        return Response(df.to_csv(index=False), media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="fraud_report_{batch_id}.csv"'})

    @app.get("/api/transactions", tags=["monitoring"])
    def transactions(q: str = "", risk: str = "", prediction: str = "", source: str = "all", batch_id: str = "", min_prob: float = 0, max_prob: float = 1,
                     sort: str = "-created_at", page: int = Query(1, ge=1), page_size: int = Query(25, ge=1, le=200)):
        cols = dict(created_at=Prediction.created_at, fraud_prob=Prediction.fraud_prob, amount=Prediction.amount, tx_time=Prediction.tx_time, id=Prediction.id)
        key = sort.lstrip("-")
        if key not in cols: raise HTTPException(400, f"sort must be one of {sorted(cols)} (prefix - for descending)")
        qs = select(Prediction).where(Prediction.fraud_prob >= min_prob, Prediction.fraud_prob <= max_prob)
        qs = src_filter(qs, source)
        if q: qs = qs.where(Prediction.tx_id.like(f"%{q.replace('%', '').replace('_', '')[:64]}%"))
        if risk in ("Low", "Medium", "High"): qs = qs.where(Prediction.risk_level == risk)
        if prediction == "fraud": qs = qs.where(Prediction.predicted_label == 1)
        if prediction == "legit": qs = qs.where(Prediction.predicted_label == 0)
        if batch_id: qs = qs.where(Prediction.batch_id == batch_id)
        order = cols[key].desc() if sort.startswith("-") else cols[key].asc()
        with Session() as ss:
            total = ss.scalar(select(func.count()).select_from(qs.subquery()))
            rows = ss.scalars(qs.order_by(order, Prediction.id.desc()).offset((page - 1) * page_size).limit(page_size))
            return dict(total=total, page=page, page_size=page_size, items=[row_dict(r) for r in rows])

    @app.get("/api/transactions/{pid}/explain", tags=["explainability"])
    def explain_one(pid: int):
        with Session() as ss: r = ss.get(Prediction, pid)
        if not r: raise HTTPException(404, "Prediction not found")
        feats = json.loads(r.features); df = model_frame([[feats[f] for f in FEATURES]], [r.amount])
        return dict(**row_dict(r), factors=svc.explain(df, top=10)[0], warnings=svc.warnings({**feats, "Amount": r.amount}), disclaimer=DISCLAIMER)

    @app.get("/api/examples", tags=["monitoring"])
    def examples(kind: str = Query("legit", pattern="^(legit|fraud)$"), source: str = "ulb_replay"):
        """Real labelled transactions from the held-out replay window, for trying the live form. Returns features so the form can be filled."""
        with Session() as ss:
            r = ss.scalars(select(Prediction).where(Prediction.source == source, Prediction.true_label == (1 if kind == "fraud" else 0)).order_by(func.random()).limit(1)).first()
        if not r: raise HTTPException(404, "No labelled example stored. Load the replay window first: python ml/seed_from_ulb.py")
        return dict(transaction_id=r.tx_id, amount=r.amount, time=r.tx_time, features=json.loads(r.features), true_label=r.true_label)

    # ---------------------------------------------------------------------------------------------------- analytics
    @app.get("/api/overview", tags=["monitoring"])
    def overview(source: str = "all"):
        P = Prediction
        with Session() as ss:
            row = ss.execute(src_filter(select(func.count(P.id), func.coalesce(func.sum(P.predicted_label), 0), func.coalesce(func.sum(P.amount), 0), func.coalesce(func.avg(P.amount), 0),
                                              func.coalesce(func.sum(case((P.risk_level == "Medium", 1), else_=0)), 0),
                                              func.coalesce(func.sum(case((P.predicted_label == 1, P.amount), else_=0)), 0)), source)).one()
            lab = ss.execute(src_filter(select(func.count(P.id), func.coalesce(func.sum(case(((P.predicted_label == 1) & (P.true_label == 1), 1), else_=0)), 0),
                                               func.coalesce(func.sum(case(((P.predicted_label == 1) & (P.true_label == 0), 1), else_=0)), 0),
                                               func.coalesce(func.sum(case(((P.predicted_label == 0) & (P.true_label == 1), 1), else_=0)), 0)).where(P.true_label.is_not(None)), source)).one()
        n, flagged, amt, avg, watch, famt = row; nl, tp, fp, fn = lab
        return dict(total=n, legitimate=n - flagged, flagged=int(flagged), watch=int(watch), flagged_pct=100 * flagged / n if n else 0, total_amount=float(amt), avg_amount=float(avg),
                    flagged_amount=float(famt), labelled=nl, detection_rate=tp / (tp + fn) if (tp + fn) else None, precision=tp / (tp + fp) if (tp + fp) else None,
                    labelled_counts=dict(TP=int(tp), FP=int(fp), FN=int(fn)), model=dict(test_report=svc.card["test_report"]))

    @app.get("/api/analytics", tags=["monitoring"])
    def analytics(source: str = "all"):
        P = Prediction; amt_edges = [0, 1, 5, 10, 25, 50, 100, 250, 500, 1000, 1e12]; p_edges = [0, 0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0000001]
        with Session() as ss:
            def hist(col, edges):
                e = []
                for a, b in zip(edges[:-1], edges[1:]):
                    r = ss.execute(src_filter(select(func.coalesce(func.sum(case((P.predicted_label == 0, 1), else_=0)), 0), func.coalesce(func.sum(case((P.predicted_label == 1, 1), else_=0)), 0)).where(col >= a, col < b), source)).one()
                    e.append(dict(lo=a, hi=None if b > 1e11 else b, legitimate=int(r[0]), flagged=int(r[1])))
                return e
            hour = func.floor(P.tx_time / 3600)
            trend = ss.execute(src_filter(select(hour.label("h"), func.count(P.id), func.sum(P.predicted_label), func.avg(P.fraud_prob)).where(P.tx_time.is_not(None)), source).group_by("h").order_by("h")).all()
            risk = ss.execute(src_filter(select(P.risk_level, func.count(P.id)).group_by(P.risk_level), source)).all()
        imp = _load(s, "importance.json") or []; comp = _load(s, "comparison.json") or {}
        return dict(amount_hist=hist(P.amount, amt_edges), prob_hist=hist(P.fraud_prob, p_edges), trend=[dict(hour=int(h), transactions=int(n), flagged=int(f or 0), mean_prob=float(m)) for h, n, f, m in trend],
                    risk_counts={k: int(v) for k, v in risk}, importance=imp[:15], comparison=comp,
                    categories=None, categories_note="The ULB dataset has no merchant, channel or category field, so fraud-by-category cannot be shown.")

    @app.get("/api/performance", tags=["monitoring"])
    def performance():
        m = _load(s, "metrics.json")
        if not m: raise HTTPException(404, "Artifacts not built. Run: python ml/build_artifacts.py")
        return m

    @app.get("/api/explain/global", tags=["explainability"])
    def explain_global():
        return dict(importance=_load(s, "importance.json") or [], note="Mean |TreeSHAP| on the 36-48 h test window, in model log-odds. Features are anonymised PCA components, so they describe the model, not real-world causes.")

    # ---------------------------------------------------------------------------------------------------- dashboard
    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception):
        log.exception("unhandled error on %s", request.url.path)  # traceback goes to the log; the client gets a generic message
        return JSONResponse({"detail": "Internal server error"}, status_code=500)

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def index(): return FileResponse(STATIC / "index.html")

    return app

