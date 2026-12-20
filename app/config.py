"""Settings from environment variables (see .env.example). No secrets are hardcoded."""
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _int(name, default): return int(os.getenv(name, default))


def _db_url(url: str) -> str:
    """Hosting platforms hand out postgres:// or postgresql:// URLs; SQLAlchemy needs the driver named explicitly."""
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix): return "postgresql+psycopg2://" + url[len(prefix):]
    return url


@dataclass
class Settings:
    database_url: str = field(default_factory=lambda: _db_url(os.getenv("DATABASE_URL", f"sqlite:///{ROOT / 'data' / 'app.db'}")))
    model_path: Path = field(default_factory=lambda: Path(os.getenv("MODEL_PATH", ROOT / "models" / "xgb_fraud.json")))
    card_path: Path = field(default_factory=lambda: Path(os.getenv("MODEL_CARD_PATH", ROOT / "models" / "model_card.json")))
    artifacts_dir: Path = field(default_factory=lambda: Path(os.getenv("ARTIFACTS_DIR", ROOT / "app" / "artifacts")))
    api_key: str = field(default_factory=lambda: os.getenv("API_KEY", ""))              # empty = no key required (local demo)
    cors_origins: list = field(default_factory=lambda: [o for o in os.getenv("CORS_ORIGINS", "").split(",") if o])
    max_upload_mb: int = field(default_factory=lambda: _int("MAX_UPLOAD_MB", 10))
    max_rows: int = field(default_factory=lambda: _int("MAX_ROWS", 50000))
    rate_limit_per_min: int = field(default_factory=lambda: _int("RATE_LIMIT_PER_MIN", 120))
    upload_limit_per_min: int = field(default_factory=lambda: _int("UPLOAD_LIMIT_PER_MIN", 10))
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))
