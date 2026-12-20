import math, re
from pydantic import BaseModel, Field, field_validator

FEATURES = [f"V{i}" for i in range(1, 29)]
ID_RE = re.compile(r"^[A-Za-z0-9_.:\-]{1,64}$")


class TransactionIn(BaseModel):
    transaction_id: str | None = Field(None, description="Optional identifier (letters, digits, _ . : -; max 64)")
    amount: float = Field(..., ge=0, le=1e9, description="Transaction amount (same currency units as the training data)")
    time: float | None = Field(None, ge=0, description="Optional seconds since the first transaction in the dataset")
    features: dict[str, float] = Field(..., description="PCA components V1..V28 (anonymised, as in the ULB dataset)")
    true_label: int | None = Field(None, ge=0, le=1, description="Optional known label, stored for evaluation only")

    @field_validator("transaction_id")
    @classmethod
    def _id(cls, v):
        if v is not None and not ID_RE.match(v): raise ValueError("transaction_id may contain only letters, digits, _ . : - (max 64)")
        return v

    @field_validator("features")
    @classmethod
    def _features(cls, v):
        missing, extra = [f for f in FEATURES if f not in v], [k for k in v if k not in FEATURES]
        if missing or extra: raise ValueError(f"features must be exactly V1..V28 (missing: {missing[:5]}, unexpected: {extra[:5]})")
        bad = [k for k, x in v.items() if not math.isfinite(x)]
        if bad: raise ValueError(f"non-finite values in: {bad[:5]}")
        return v


class Factor(BaseModel):
    feature: str; value: float; contribution: float; direction: str


class PredictionOut(BaseModel):
    transaction_id: str
    prediction: str
    risk_level: str
    status: str
    fraud_probability: float
    risk_score: int
    raw_model_score: float
    threshold_high: float
    threshold_medium: float
    factors: list[Factor]
    warnings: list[str]
    stored: bool
    created_at: str
    disclaimer: str


STATUS = {"High": "Flagged for review", "Medium": "Watch", "Low": "Cleared"}
