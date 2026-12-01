"""Score transactions. Usage: python scripts/predict.py input.csv [output.csv]   (input needs columns V1..V28, Amount)"""
import sys, json; sys.path.insert(0, ".")
import numpy as np, pandas as pd
import xgboost as xgb
card = json.load(open("models/model_card.json")); F = card["features"]
df = pd.read_csv(sys.argv[1]); missing = [c for c in F if c not in df.columns]
if missing: sys.exit(f"missing columns: {missing}")
b = xgb.Booster(); b.load_model("models/xgb_fraud.json")   # raw booster: avoids xgboost/scikit-learn wrapper version issues
raw = np.clip(b.predict(xgb.DMatrix(df[F])), 1e-6, 1 - 1e-6); z = np.log(raw / (1 - raw))
df["fraud_prob"] = 1 / (1 + np.exp(-(card["platt_coef"] * z + card["platt_intercept"]))); df["alert"] = df.fraud_prob >= card["alert_threshold_prob"]
out = sys.argv[2] if len(sys.argv) > 2 else "scored.csv"; df.to_csv(out, index=False)
print(f"scored {len(df)} rows -> {out}; alerts: {int(df.alert.sum())}" + (f"; true frauds among alerts: {int(df[df.alert].Class.sum())}/{int(df.Class.sum())}" if "Class" in df else ""))
