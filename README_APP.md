# Card Fraud Monitor: web application for the fraud-risk model

A working demonstration application built **on top of the existing research project** (nothing in `paper/`, `src/`, `scripts/` or `results/` was changed). It serves the trained XGBoost model in `models/xgb_fraud.json` through a REST API and a seven-page dashboard, and stores every prediction in a database.

> **Fraud risk assessment, not a financial decision.** The model was trained on 48 hours of public, PCA-anonymised data (ULB credit-card set) and has not been validated on any other data. Historical replay is past data with known labels, not live traffic. This is an academic demonstration, not production fraud software.

![Overview](docs/screenshots/overview.png)

## What it does
| Requirement | Implementation | Where |
|---|---|---|
| Individual prediction + risk score, level, factors | `POST /api/predict`; Live detection page; exact TreeSHAP factors | `app/main.py`, `app/model_service.py` |
| CSV bulk analysis, validation, report download | `POST /api/predict/batch`, `GET /api/batches/{id}/report.csv`; Bulk analysis page | `app/main.py` |
| REST API with validation, errors, docs | FastAPI, Pydantic; interactive docs at `/docs` | `app/schemas.py` |
| Database, persistence | SQLAlchemy; SQLite by default, PostgreSQL via `DATABASE_URL` | `app/db.py` |
| Dashboard (7 pages) | Overview, Transaction monitoring, Fraud analytics, Live detection, Bulk analysis, Model performance, Explainable AI | `app/static/` |
| Explainability | Exact TreeSHAP from XGBoost (`pred_contribs`), global and per-transaction | `app/model_service.py` |
| Security basics | upload type/size/row limits, input validation, optional API key, rate limiting, CORS allow-list, no payloads in logs, generic 500 errors, parameterised queries | `app/security.py`, `app/config.py` |

All dashboard numbers are computed from stored predictions or from `app/artifacts/*.json`, which `ml/build_artifacts.py` derives from the model and the data. Nothing is random or hardcoded.

## How scores and risk levels work
1. The booster outputs a class-weighted score; a Platt calibrator fitted on the **28–36 h validation window** (stored in `models/model_card.json`) turns it into a probability.
2. **High** (= "Potentially fraudulent"): probability ≥ 0.358, the threshold tuned on validation for an *assumed* review cost of 10.
3. **Medium** ("Watch"): probability ≥ 0.0056, the top-0.5% alert band on validation. **Low**: below both.
4. The model was trained on 0–28 h. The 36–48 h test window is used only for the reported metrics. `ml/build_artifacts.py` fails if the model file does not reproduce the model card (TP 83, FP 8, FN 32 on 115 test frauds), and it does.

## Quick start (local)
```bash
python3 -m venv .venv-app --system-site-packages && . .venv-app/bin/activate   # or a plain venv
pip install -r requirements-dev.txt
python ml/build_artifacts.py            # needs data/raw/creditcard.csv (see README.md); writes app/artifacts/*.json
python ml/seed_from_ulb.py              # optional: replay the 36-48 h window (92,576 labelled transactions) into the database
uvicorn --factory app.main:create_app --port 8000      # open http://localhost:8000 and http://localhost:8000/docs
```
Without the dataset the app still runs (empty database); use the Live detection and Bulk pages, or the API. `app/artifacts/` is committed, so only `seed_from_ulb.py` needs the data.

## API examples
```bash
curl -s localhost:8000/api/health
curl -s -X POST localhost:8000/api/predict -H 'content-type: application/json' -d @transaction.json
curl -s -F file=@transactions.csv localhost:8000/api/predict/batch
curl -s 'localhost:8000/api/transactions?risk=High&sort=-fraud_prob&page_size=20'
curl -s -H 'X-API-Key: ...' ...       # when API_KEY is set
```
`transaction.json` = `{"amount": 25.0, "transaction_id": "optional", "features": {"V1": 0.0, ..., "V28": 0.0}}`. CSV columns: `V1..V28`, `Amount` (required); `transaction_id`, `Time`, `Class` (optional; `Class` is a known label used only to report a check against the file). Template: `GET /api/template.csv`.

## Tests (26 pass; output in `docs/test_results.txt`)
`python -m pytest -q` covers: model loading; scores equal direct model output; SHAP contributions sum to the model margin; reproduction of the model card on the test window; single and bulk prediction; 15+ validation and error cases (wrong extension, missing columns, NaN, negative amount, duplicate IDs, row and size limits, non-UTF-8); filters, sorting, pagination; dashboard numbers equal values recomputed from the stored rows; API key; rate limit; generic 500s; **persistence across a restart** (new app and engine on the same file); logs contain no transaction data; performance.
Checked that the tests can fail: replacing the calibrator with a constant makes 3 tests fail, and removing the negative-amount check makes 1 fail. Data-dependent tests skip if `data/raw/creditcard.csv` is absent.
Measured here (one machine, not a benchmark): single prediction p95 about 25 ms; 10,000-row CSV in about 1.5 s.
End-to-end UI check (`ml/ui_check.py`, headless Chromium): all pages load with no JavaScript errors; live form with real fraud and legitimate examples; a 200-row upload and report download; a bad file shows a clear error. Screenshots are in `docs/screenshots/`.

## Deployment: what is and is not verified
- **Verified:** the container's exact start command, run in a clean directory containing only the files the Dockerfile copies (`app/`, `models/`), with `PORT`, `DATABASE_URL`, `API_KEY` and two workers: health, dashboard, docs and static files respond, prediction is rejected without the key (401) and works with it, data is written to the configured database.
- **Not verified (no Docker or PostgreSQL in the build environment):** `docker build`, `docker compose up`, the PostgreSQL path and `render.yaml`. The compose and Render files parse and were written to standard patterns; expect to debug them on first use.
- **Not deployed:** there is no live URL. Deploying needs your own account.
  - **Render:** push to GitHub, then New → Blueprint, select the repository (`render.yaml`). It creates a Docker web service and a free PostgreSQL database. A generated `API_KEY` is set; the dashboard asks for it when a write is rejected (remove that entry in `render.yaml` for an open demo, but then anyone can store predictions).
  - **Hugging Face Spaces (Docker SDK)** also works with this Dockerfile (set the port to 8000 and `API_KEY` as a secret). Streamlit Cloud does not fit: this is a FastAPI app with its own front end.
  - Free tiers sleep when idle and use ephemeral disks, so use PostgreSQL there, not SQLite.
- Run in production: `uvicorn --factory app.main:create_app --host 0.0.0.0 --port $PORT --workers 1 --proxy-headers`, behind HTTPS (the platform proxy). TLS is not handled by the app.

## Security notes and limits
Implemented: see the table above. **Not implemented:** user accounts or login (the API key is a single shared secret), per-user data separation, a data-retention or delete endpoint (uploaded transactions stay in the database), a shared rate-limit store (limits are per process), audit logging, HTTPS termination. Anyone who can reach an open instance can store predictions, so set `API_KEY` for anything public. Do not upload real cardholder data to a demonstration instance.

## Research-validity notes
- No model was retrained for the app; the deployed model is the one from `scripts/train_final.py` (train 0–28 h, calibration and threshold on 28–36 h, test 36–48 h reported only). The comparison chart reuses the committed results (logistic regression, XGBoost, Isolation Forest, random forest, histogram gradient boosting, undersampling), which come from the paper's experiments, 5-seed means.
- Not included: LightGBM (not installed here and not needed for the paper's questions), SMOTE and hyper-parameter search results beyond those already in `results/` (SMOTE did not help in the paper), and fraud-by-category (the dataset has no category field, and the dashboard says so).
- The test window has 115 frauds, so every performance number has wide uncertainty (see the paper). The threshold depends on an assumed review cost, and the paper's cost analysis shows that single-threshold rules are unstable at high costs.
- "Time" in stored rows is the dataset's seconds since the first transaction, not a calendar timestamp; `created_at` is the prediction time.
- Inputs far outside the training range trigger a visible warning because the score may be unreliable there.

## Layout
`app/` FastAPI app (`main.py`, `model_service.py`, `db.py`, `schemas.py`, `security.py`, `config.py`), `app/static/` dashboard, `app/artifacts/` derived JSON · `ml/` artifact builder, replay seeding, UI check · `tests/` · `docs/` screenshots and test output · `Dockerfile`, `docker-compose.yml`, `render.yaml`, `.env.example`, `requirements-app.txt`, `requirements-dev.txt`.
