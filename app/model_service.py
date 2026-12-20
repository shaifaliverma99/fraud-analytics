"""Loads the trained XGBoost booster and scores transactions. Nothing here is randomised or hardcoded: every score comes from the model.
Score pipeline: raw booster probability -> Platt calibration fitted on the validation window (models/model_card.json) -> risk level.
Explanations use XGBoost's exact TreeSHAP (pred_contribs), in units of the model's log-odds."""
import json
import numpy as np, pandas as pd
import xgboost as xgb

DISCLAIMER = ("Fraud RISK ASSESSMENT from a research model trained on 48 h of public, PCA-anonymised data. "
              "It is not a financial decision and has not been validated on any other data.")


class ModelService:
    def __init__(self, model_path, card_path, artifacts_dir):
        self.card = json.load(open(card_path)); self.features = self.card["features"]
        self.booster = xgb.Booster(); self.booster.load_model(str(model_path))
        self.thr_high = float(self.card["alert_threshold_prob"])
        self.thr_medium, self.ranges = self.thr_high, {}
        try:
            t = json.load(open(artifacts_dir / "thresholds.json")); self.thr_medium = min(float(t["medium"]), self.thr_high)
            self.ranges = json.load(open(artifacts_dir / "ranges.json"))
        except FileNotFoundError:
            pass  # artifacts are built by ml/build_artifacts.py; without them risk levels fall back to a two-level scheme

    # -- scoring -------------------------------------------------------------------------------------------------
    def frame(self, X) -> pd.DataFrame:
        return pd.DataFrame(np.asarray(X, dtype=float), columns=self.features)

    def raw_scores(self, df: pd.DataFrame) -> np.ndarray:
        return self.booster.predict(xgb.DMatrix(df[self.features]))

    def calibrate(self, raw: np.ndarray) -> np.ndarray:
        r = np.clip(raw, 1e-6, 1 - 1e-6); z = np.log(r / (1 - r))
        return 1 / (1 + np.exp(-(self.card["platt_coef"] * z + self.card["platt_intercept"])))

    def levels(self, prob: np.ndarray) -> np.ndarray:
        return np.where(prob >= self.thr_high, "High", np.where(prob >= self.thr_medium, "Medium", "Low"))

    def score(self, df: pd.DataFrame):
        raw = self.raw_scores(df); prob = self.calibrate(raw)
        return raw, prob, self.levels(prob), (prob >= self.thr_high).astype(int)

    # -- explanations --------------------------------------------------------------------------------------------
    def contributions(self, df: pd.DataFrame) -> np.ndarray:
        """(n, n_features+1) TreeSHAP values in model log-odds; last column is the bias. Row sums equal the raw margin."""
        return self.booster.predict(xgb.DMatrix(df[self.features]), pred_contribs=True)

    def explain(self, df: pd.DataFrame, top=6):
        C = self.contributions(df); out = []
        for i in range(len(df)):
            order = np.argsort(-np.abs(C[i, :-1]))[:top]
            out.append([dict(feature=self.features[j], value=float(df.iloc[i][self.features[j]]), contribution=float(C[i, j]),
                             direction="toward fraud" if C[i, j] > 0 else "toward legitimate") for j in order])
        return out

    def warnings(self, row: dict):
        w = []
        for f, (lo, hi) in self.ranges.items():
            v = row.get(f)
            if v is not None and (v < lo or v > hi):
                w.append(f"{f}={v:.4g} is outside the range seen in training ({lo:.4g} to {hi:.4g}); the score may be unreliable")
        return w
