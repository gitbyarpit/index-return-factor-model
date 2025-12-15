import pandas as pd
import os
import statsmodels.api as sm
import json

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

df = index_df.merge(factors_df, on="date", how="inner")
df = df.dropna()

# Prepare X and y
X = df.drop(columns=["date", "index_return"])
y = df["index_return"]

# Train regression model
X_const = sm.add_constant(X)
model = sm.OLS(y, X_const).fit()

# Extract factor contributions (coefficients)
factor_contributions = {
    factor: float(model.params[factor])
    for factor in X.columns
}

# Save to JSON (machine-readable output)
output_path = os.path.join(BASE_DIR, "outputs", "factor_contributions.json")
with open(output_path, "w") as f:
    json.dump(factor_contributions, f, indent=4)

print("Factor contributions saved:")
print(factor_contributions)
