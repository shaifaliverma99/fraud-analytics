import io, json, sys
from pathlib import Path
import numpy as np, pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fastapi.testclient import TestClient
from app.config import ROOT, Settings
from app.main import create_app
from app.schemas import FEATURES

DATA = ROOT / "data" / "raw" / "creditcard.csv"
needs_data = pytest.mark.skipif(not DATA.exists(), reason="ULB data not present (data/raw/creditcard.csv); data-dependent test skipped")


def make_settings(tmp_path, **kw):
    base = dict(database_url=f"sqlite:///{tmp_path / 'test.db'}", rate_limit_per_min=10_000, upload_limit_per_min=10_000)
    base.update(kw); return Settings(**base)


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(make_settings(tmp_path))) as c: yield c


@pytest.fixture(scope="session")
def real_rows():
    """Real labelled rows from the held-out 36-48 h window (skips if the data file is absent)."""
    if not DATA.exists(): pytest.skip("ULB data not present")
    df = pd.read_csv(DATA); return df[df.Time / 3600 >= 36].reset_index(drop=True)


def payload(row=None, **over):
    """JSON body for /api/predict. With no row, all-zero PCA features (valid for validation tests, not for accuracy claims)."""
    feats = {f: float(row[f]) if row is not None else 0.0 for f in FEATURES}
    body = dict(amount=float(row["Amount"]) if row is not None else 10.0, features=feats); body.update(over); return body


def csv_bytes(df): return df.to_csv(index=False).encode()


def upload(client, content, name="t.csv"): return client.post("/api/predict/batch", files={"file": (name, content, "text/csv")})
