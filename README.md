# Multi-Factor Regression Model for Stock Index Returns

## Objective
The goal of this project is to build an interpretable AI-powered regression
model that explains stock market index returns using multiple macroeconomic
and market-based factors. The model attributes index performance to each
factor and presents results in both machine-readable and human-readable
formats.

## Index Used
- NIFTY 50 (monthly returns)

## Factors Considered
- CPI (Inflation)
- Interest Rate
- Crude Oil Price
- USD/INR Exchange Rate
- Market Volatility Index (VIX)

## Methodology
1. Historical index returns and factor time series were collected and aligned
   on a common time index.
2. Data preprocessing included merging datasets and handling missing values.
3. A multiple linear regression (OLS) model was trained using the aligned data.
4. Regression coefficients were interpreted as factor sensitivities.
5. Factor contributions were calculated and exported as structured JSON.
6. Visualizations were generated to show factor attribution over time.

## Tools & Libraries
- Python
- Pandas, NumPy
- statsmodels (OLS regression)
- Matplotlib
- JSON / Markdown outputs

## Outputs
- `outputs/factor_contributions.json`  
  Machine-readable factor sensitivities.
- `outputs/summary_report.md`  
  Human-readable explanation of results.
- `outputs/factor_attribution.png`  
  Visualization of factor contributions over time.

## How to Run
```bash
pip install pandas numpy matplotlib statsmodels
python src/data_preprocessing.py
python src/regression_model.py
python src/factor_attribution.py
python src/visualization.py
