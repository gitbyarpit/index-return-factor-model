import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

index_path = os.path.join(BASE_DIR, "data", "index_returns.csv")
factors_path = os.path.join(BASE_DIR, "data", "factors.csv")

index_df = pd.read_csv(index_path, parse_dates=["date"])
factors_df = pd.read_csv(factors_path, parse_dates=["date"])

df = index_df.merge(factors_df, on="date", how="inner")
df = df.dropna()

print(df)
