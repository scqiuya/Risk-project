from pathlib import Path
import pandas as pd


# 1. Locate the project folder and CSV
project_root = Path(__file__).resolve().parent.parent
portfolio_path = project_root / "config" / "portfolio.csv"

print(f"Reading portfolio from: {portfolio_path}")


# 2. Confirm that the CSV exists
if not portfolio_path.exists():
    raise FileNotFoundError(
        f"portfolio.csv was not found at: {portfolio_path}"
    )


# 3. Load the portfolio
portfolio = pd.read_csv(portfolio_path)


# 4. Validate the configuration
assert portfolio["ticker"].is_unique, "Duplicate tickers found."
assert portfolio["weight"].notna().all(), "Some weights are missing."
assert (portfolio["weight"] >= 0).all(), "Negative weights found."
assert abs(portfolio["weight"].sum() - 1.0) < 1e-10, \
    "Weights do not sum to 100%."


# 5. Calculate initial dollar allocations
initial_capital = 10_000_000
portfolio["initial_value"] = initial_capital * portfolio["weight"]


# 6. Display the result
print("\nValidation passed.")
print(f"Total weight: {portfolio['weight'].sum():.0%}")
print("\nPortfolio configuration:")
print(portfolio.to_string(index=False))