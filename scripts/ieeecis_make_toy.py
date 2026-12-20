"""SMOKE-TEST ONLY. Reshapes the ULB data into the IEEE-CIS column layout so scripts/ieeecis_pipeline.py can be checked to run.
The output is NOT IEEE-CIS data and its numbers must never be reported. Usage: python scripts/ieeecis_make_toy.py OUT.csv"""
import sys
import numpy as np, pandas as pd
df = pd.read_csv("data/raw/creditcard.csv"); rng = np.random.default_rng(0)
out = pd.DataFrame({"TransactionID": np.arange(len(df)), "isFraud": df.Class, "TransactionDT": (df.Time * 90).astype(int),  # 48 h -> ~173 days
                    "TransactionAmt": df.Amount, "card1": rng.integers(1000, 20000, len(df))})
for i in range(1, 29): out[f"V{i}"] = df[f"V{i}"].where(rng.random(len(df)) > 0.2)   # 20% missing, like IEEE-CIS
out["C1"] = rng.poisson(2, len(df)); out["D1"] = np.where(rng.random(len(df)) > 0.3, rng.integers(0, 400, len(df)), np.nan)
out.to_csv(sys.argv[1], index=False); print("toy file written:", out.shape, "(NOT real IEEE-CIS data)")
