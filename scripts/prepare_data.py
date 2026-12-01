import pandas as pd
from scipy.io import arff
data, _ = arff.loadarff("data/raw/creditcard.arff")
df = pd.DataFrame(data); df["Class"] = df["Class"].astype(str).str.strip("'").astype(int)
df.to_csv("data/raw/creditcard.csv", index=False); print(df.shape)
