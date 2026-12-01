import pandas as pd
FEATS = [f"V{i}" for i in range(1, 29)] + ["Amount"]

def load(path="data/raw/creditcard.csv"):
    return pd.read_csv(path)

def temporal_split(df, train_end_h=28, val_end_h=36):
    """Time-ordered split: train < 28h <= val < 36h <= test. Mirrors deployment (train on past, score future)."""
    h = df.Time / 3600
    return df[h < train_end_h], df[(h >= train_end_h) & (h < val_end_h)], df[h >= val_end_h]
