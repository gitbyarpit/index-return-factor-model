import pandas as pd
import os
import statsmodels.api as sm

# Get project root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load data
index_df = pd.read_csv(
    os.path.join(BASE_DIR, "data", "index_returns.csv"),
    parse_dates=["date"]
)

factors_df = pd.read_csv(
    os.path.join(BASE_DIR, "data", "factors.csv"),
    parse_dates=["date"]
)

# Merge
df = index_df.merge(factors_df, on="date", how="inner")
df = df.dropna()

# Prepare X and y
X = df.drop(columns=["date", "index_return"])
y = df["index_return"]

# Add constant (important for regression)
X = sm.add_constant(X)

# Build model
model = sm.OLS(y, X).fit()

# Print results
print(model.summary())
