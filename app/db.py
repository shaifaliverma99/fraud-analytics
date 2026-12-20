"""SQLAlchemy models and helpers. SQLite for development, PostgreSQL via DATABASE_URL in production."""
from datetime import datetime, timezone
from sqlalchemy import Float, Index, Integer, String, Text, create_engine, event
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker


class Base(DeclarativeBase): pass


def utcnow(): return datetime.now(timezone.utc).replace(tzinfo=None)


class Prediction(Base):
    __tablename__ = "predictions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    tx_id: Mapped[str] = mapped_column(String(64), index=True)
    source: Mapped[str] = mapped_column(String(32), index=True)            # live | upload | ulb_replay
    batch_id: Mapped[str | None] = mapped_column(String(32), index=True, nullable=True)
    created_at: Mapped[datetime] = mapped_column(default=utcnow, index=True)  # when the prediction was made (UTC)
    tx_time: Mapped[float | None] = mapped_column(Float, nullable=True)       # dataset 'Time' (seconds since first transaction), if given
    amount: Mapped[float] = mapped_column(Float)
    raw_score: Mapped[float] = mapped_column(Float)
    fraud_prob: Mapped[float] = mapped_column(Float, index=True)              # Platt-calibrated on the validation window
    risk_level: Mapped[str] = mapped_column(String(8), index=True)            # Low | Medium | High
    predicted_label: Mapped[int] = mapped_column(Integer, index=True)         # 1 = potentially fraudulent (prob >= alert threshold)
    true_label: Mapped[int | None] = mapped_column(Integer, nullable=True)    # only when the input carried a label
    features: Mapped[str] = mapped_column(Text)                               # JSON {V1..V28}, needed to recompute explanations
    __table_args__ = (Index("ix_pred_source_time", "source", "tx_time"),)


def make_engine(url: str):
    kw = {"connect_args": {"check_same_thread": False}} if url.startswith("sqlite") else {"pool_pre_ping": True}
    eng = create_engine(url, **kw)
    if url.startswith("sqlite"):
        @event.listens_for(eng, "connect")
        def _pragma(conn, _):  # WAL: readers don't block the writer
            cur = conn.cursor(); cur.execute("PRAGMA journal_mode=WAL"); cur.execute("PRAGMA synchronous=NORMAL"); cur.close()
    Base.metadata.create_all(eng)
    return eng


def make_session_factory(engine): return sessionmaker(engine, expire_on_commit=False, class_=Session)
