from pathlib import Path

import pandas as pd
import yfinance as yf


# Absolute path to the portfolio-risk-project folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent

START_DATE = "2018-01-01"

CONFIG_PATH = PROJECT_ROOT / "config" / "portfolio.csv"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


print("PROJECT_ROOT:", PROJECT_ROOT)
print("CONFIG_PATH:", CONFIG_PATH)
print("CSV exists:", CONFIG_PATH.exists())


def load_portfolio_config():
    print("\nAttempting to load:")
    print(CONFIG_PATH)


    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            "\nportfolio.csv could not be found.\n"
            f"Expected location: {CONFIG_PATH}\n"
            "Confirm that portfolio.csv is inside the config folder."
        )


    portfolio = pd.read_csv(CONFIG_PATH)


    required_columns = {"ticker", "asset_class", "weight"}
    missing_columns = required_columns - set(portfolio.columns)


    if missing_columns:
        raise ValueError(
            f"Missing CSV columns: {missing_columns}"
        )


    if not portfolio["ticker"].is_unique:
        raise ValueError("Duplicate tickers found.")


    if portfolio["weight"].isna().any():
        raise ValueError("Missing portfolio weights found.")


    if (portfolio["weight"] < 0).any():
        raise ValueError("Negative portfolio weights found.")


    total_weight = portfolio["weight"].sum()


    if abs(total_weight - 1.0) >= 1e-10:
        raise ValueError(
            f"Weights sum to {total_weight}, not 1.0."
        )


    print("Portfolio configuration loaded and validated.")
    return portfolio


def download_adjusted_prices(tickers):
    data = yf.download(
        tickers=tickers,
        start=START_DATE,
        auto_adjust=True,
        progress=False,
        group_by="column",
    )

    # With auto_adjust=True, Close is the adjusted closing price.
    prices = data["Close"].copy()

    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=tickers[0])

    return prices.sort_index()


def inspect_prices(prices):
    report = pd.DataFrame({
        "start_date": prices.apply(lambda x: x.first_valid_index()),
        "end_date": prices.apply(lambda x: x.last_valid_index()),
        "observations": prices.count(),
        "missing_count": prices.isna().sum(),
        "missing_pct": prices.isna().mean() * 100,
    })

    return report


def clean_prices(prices):
    # Remove dates on which every instrument is missing.
    prices = prices.dropna(how="all")

    # Restrict the sample to the common valid starting point.
    common_start = max(
        prices[column].first_valid_index()
        for column in prices.columns
    )
    prices = prices.loc[common_start:]

    # Keep only dates for which every ETF has a price.
    # This avoids creating artificial zero returns through forward filling.
    clean = prices.dropna(how="any")

    return clean


def calculate_returns(clean_prices):
    returns = clean_prices.pct_change(fill_method=None).dropna(how="any")
    return returns


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    portfolio = load_portfolio_config()
    tickers = portfolio["ticker"].tolist()

    prices = download_adjusted_prices(tickers)
    prices.to_csv(RAW_DIR / "adjusted_prices_raw.csv")

    missing_report = inspect_prices(prices)
    missing_report.to_csv(PROCESSED_DIR / "missing_data_report.csv")

    clean_prices = clean_prices_fn(prices)
    returns = calculate_returns(clean_prices)

    clean_prices.to_csv(PROCESSED_DIR / "clean_prices.csv")
    returns.to_csv(PROCESSED_DIR / "daily_returns.csv")

    print("\nMissing-data report:")
    print(missing_report)
    print(f"\nClean price period: {clean_prices.index.min()} to "
          f"{clean_prices.index.max()}")
    print(f"Clean price observations: {len(clean_prices):,}")
    print(f"Return observations: {len(returns):,}")


# Avoid a name collision between the function and local variable.
clean_prices_fn = clean_prices


if __name__ == "__main__":
    main()