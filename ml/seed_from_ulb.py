"""Replays the held-out 36-48 h window of the ULB data through the deployed model and stores the predictions (source = 'ulb_replay').
This is HISTORICAL replay with known labels, not live traffic; the dashboard labels it as such. Usage: python ml/seed_from_ulb.py [--reset]"""
import argparse, sys, time
sys.path.insert(0, ".")
import numpy as np
from sqlalchemy import delete, func, select
from app.config import Settings
from app.db import Prediction, make_engine, make_session_factory, utcnow
from app.model_service import ModelService
from app.schemas import FEATURES
from src.data import load, temporal_split
import json

ap = argparse.ArgumentParser(); ap.add_argument("--reset", action="store_true", help="delete previously replayed rows first"); a = ap.parse_args()
S = Settings(); eng = make_engine(S.database_url); Session = make_session_factory(eng); svc = ModelService(S.model_path, S.card_path, S.artifacts_dir)
_, _, te = temporal_split(load()); te = te.reset_index(); t0 = time.time()
with Session() as ss:
    if a.reset: ss.execute(delete(Prediction).where(Prediction.source == "ulb_replay")); ss.commit()
    elif ss.scalar(select(func.count()).select_from(Prediction).where(Prediction.source == "ulb_replay")):
        sys.exit("ulb_replay rows already stored. Use --reset to replace them.")
    raw, prob, lvl, lab = svc.score(te[svc.features]); now = utcnow(); rows = []
    for i in range(len(te)):
        rows.append(dict(tx_id=f"ULB-{int(te['index'].iloc[i]):06d}", source="ulb_replay", batch_id=None, created_at=now, tx_time=float(te.Time.iloc[i]), amount=float(te.Amount.iloc[i]),
                         raw_score=float(raw[i]), fraud_prob=float(prob[i]), risk_level=str(lvl[i]), predicted_label=int(lab[i]), true_label=int(te.Class.iloc[i]),
                         features=json.dumps({f: float(te[f].iloc[i]) for f in FEATURES})))
    from sqlalchemy import insert
    for k in range(0, len(rows), 5000): ss.execute(insert(Prediction), rows[k:k + 5000])
    ss.commit()
print(f"stored {len(rows):,} replayed predictions in {time.time() - t0:.1f}s; flagged {int(lab.sum())}; true frauds {int(te.Class.sum())}")
