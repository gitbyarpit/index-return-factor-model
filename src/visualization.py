import pandas as pd
import os
import statsmodels.api as sm
import matplotlib.pyplot as plt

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

# Train model
X_const = sm.add_constant(X)
model = sm.OLS(y, X_const).fit()

# Calculate contribution over time
contributions = X.mul(model.params[1:], axis=1)
contributions["date"] = df["date"]

# Plot
contributions.set_index("date").plot(figsize=(10, 6))
plt.title("Factor Contribution to Index Returns Over Time")
plt.ylabel("Return Contribution")
plt.xlabel("Date")

# Save plot
output_path = os.path.join(BASE_DIR, "outputs", "factor_attribution.png")
plt.savefig(output_path)
plt.show()
