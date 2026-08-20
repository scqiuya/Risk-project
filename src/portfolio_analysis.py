from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


INITIAL_CAPITAL = 10_000_000
TRADING_DAYS = 252

# portfolio_analysis.py is inside src.
# parent.parent gives the portfolio-risk-project directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "processed"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
CHART_DIR = PROJECT_ROOT / "outputs" / "charts"
CONFIG_PATH = PROJECT_ROOT / "config" / "portfolio.csv"


print("PROJECT_ROOT:", PROJECT_ROOT)
print("CONFIG_PATH:", CONFIG_PATH)
print("Portfolio CSV exists:", CONFIG_PATH.exists())
print(
    "Daily returns exist:",
    (DATA_DIR / "daily_returns.csv").exists()
)


def calculate_statistics(returns):
    statistics = pd.DataFrame({
        "count": returns.count(),
        "daily_mean": returns.mean(),
        "daily_volatility": returns.std(),
        "minimum": returns.min(),
        "p5": returns.quantile(0.05),
        "median": returns.median(),
        "p95": returns.quantile(0.95),
        "maximum": returns.max(),
        "skewness": returns.skew(),
        "excess_kurtosis": returns.kurt(),
        "annualized_return_approx": returns.mean() * TRADING_DAYS,
        "annualized_volatility": returns.std() * np.sqrt(TRADING_DAYS),
    })

    return statistics

# =========================================================
# MAIN ANALYSIS
# =========================================================

def main():

    # -----------------------------------------------------
    # 1. Create output folders
    # -----------------------------------------------------

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)

    # Full path of the daily-return dataset
    returns_path = DATA_DIR / "daily_returns.csv"

    print("Project root:")
    print(PROJECT_ROOT)

    print("\nPortfolio configuration:")
    print(CONFIG_PATH)

    print("\nDaily returns:")
    print(returns_path)

    # -----------------------------------------------------
    # 2. Confirm that the required files exist
    # -----------------------------------------------------

    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            "Cannot find portfolio.csv at:\n"
            f"{CONFIG_PATH}"
        )

    if not returns_path.exists():
        raise FileNotFoundError(
            "Cannot find daily_returns.csv at:\n"
            f"{returns_path}\n"
            "Run data_pipeline.py before portfolio_analysis.py."
        )

    # -----------------------------------------------------
    # 3. Load portfolio weights and daily returns
    # -----------------------------------------------------

    portfolio = pd.read_csv(
        CONFIG_PATH
    ).set_index("ticker")

    returns = pd.read_csv(
        returns_path,
        index_col=0,
        parse_dates=True,
    )

    print("\nFiles loaded successfully.")
    print(f"Number of return observations: {len(returns):,}")

    # -----------------------------------------------------
    # 4. Validate the loaded data
    # -----------------------------------------------------

    required_tickers = portfolio.index.tolist()
    available_tickers = returns.columns.tolist()

    missing_tickers = [
        ticker
        for ticker in required_tickers
        if ticker not in available_tickers
    ]

    if missing_tickers:
        raise ValueError(
            "The following portfolio tickers are missing "
            f"from daily_returns.csv: {missing_tickers}"
        )

    if returns.isna().any().any():
        raise ValueError(
            "daily_returns.csv contains missing values."
        )

    if abs(portfolio["weight"].sum() - 1.0) >= 1e-10:
        raise ValueError(
            "Portfolio weights do not sum to 100%."
        )

    print("Portfolio and return data validated.")

    # Arrange the return columns in portfolio order.
    returns = returns[required_tickers]

    # Extract portfolio weights.
    weights = portfolio["weight"]

    # -----------------------------------------------------
    # Final data-quality checks
    # -----------------------------------------------------

    assert not returns.empty, \
        "The return dataset is empty."

    assert returns.index.is_monotonic_increasing, \
        "Return dates are not in ascending order."

    assert returns.index.is_unique, \
        "Duplicate return dates were found."

    assert not returns.isna().any().any(), \
        "Missing return values were found."

    assert np.isfinite(returns.to_numpy()).all(), \
        "Infinite or invalid return values were found."

    assert list(returns.columns) == list(weights.index), \
        "Return columns do not match the portfolio tickers."

    assert abs(weights.sum() - 1.0) < 1e-10, \
        "Portfolio weights do not sum to 100%."

    assert len(returns) >= 500, \
        "There are fewer than 500 return observations."

    # This is a diagnostic check, not a universal rule.
    extreme_returns = returns.abs() >= 1

    if extreme_returns.any().any():
        print(
            "\nWarning: at least one daily return is "
            "100% or greater in absolute value."
        )
        print(
            returns.where(extreme_returns).dropna(
                how="all"
            )
        )

    print("\nAll final quality checks passed.")

    # -----------------------------------------------------
    # 5. Calculate daily portfolio returns
    # -----------------------------------------------------

    # Each asset return is multiplied by its portfolio weight.
    weighted_returns = returns.mul(
        weights,
        axis=1,
    )

    # Add the weighted asset returns across each date.
    portfolio_return = weighted_returns.sum(axis=1)
    portfolio_return.name = "Portfolio"

    # -----------------------------------------------------
    # 6. Calculate portfolio value and dollar P&L
    # -----------------------------------------------------

    # Portfolio value after compounding daily returns.
    nav = INITIAL_CAPITAL * (
        1 + portfolio_return
    ).cumprod()

    # Value at the beginning of each trading day.
    beginning_nav = nav.shift(1)
    beginning_nav.iloc[0] = INITIAL_CAPITAL

    # Daily dollar profit or loss.
    dollar_pnl = beginning_nav * portfolio_return

    # Combine the results.
    results = pd.DataFrame({
        "portfolio_return": portfolio_return,
        "dollar_pnl": dollar_pnl,
        "portfolio_value": nav,
        "cumulative_return": (
            nav / INITIAL_CAPITAL - 1
        ),
    })

    results.to_csv(
        DATA_DIR / "portfolio_daily_results.csv"
    )

    # -----------------------------------------------------
    # 7. Calculate summary statistics
    # -----------------------------------------------------

    all_returns = returns.copy()
    all_returns["Portfolio"] = portfolio_return

    statistics = calculate_statistics(all_returns)

    statistics.to_csv(
        TABLE_DIR / "summary_statistics.csv"
    )

    # -----------------------------------------------------
    # 8. Find the ten worst portfolio days
    # -----------------------------------------------------

    largest_losses = results.nsmallest(
        10,
        "portfolio_return",
    ).copy()

    largest_losses.insert(
        0,
        "loss_rank",
        range(1, len(largest_losses) + 1),
    )

    largest_losses.to_csv(
        TABLE_DIR / "largest_one_day_losses.csv"
    )
    # -----------------------------------------------------
    # 8A. Calculate asset contributions on the worst days
    # -----------------------------------------------------

    # weighted_returns was previously calculated as:
    # each asset's return multiplied by its portfolio weight.
    contributions = weighted_returns.copy()

    # Identify the dates of the ten worst portfolio returns.
    worst_dates = portfolio_return.nsmallest(10).index

    # Select asset contributions on those dates.
    worst_day_contributions = contributions.loc[worst_dates].copy()

    # Add the total portfolio return for comparison.
    worst_day_contributions["Portfolio"] = (
        portfolio_return.loc[worst_dates]
    )

    # Save the contribution table.
    worst_day_contributions.to_csv(
        TABLE_DIR / "worst_day_asset_contributions.csv"
    )

    # Confirm that individual contributions sum to the
    # portfolio return.
    assert np.allclose(
        worst_day_contributions[
            required_tickers
        ].sum(axis=1),
        worst_day_contributions["Portfolio"],
    ), "Asset contributions do not reconcile."

    print("\nWorst-day asset contributions:")
    print(
        worst_day_contributions.round(4)
    )

    # -----------------------------------------------------
    # 9. Create the cumulative-performance chart
    # -----------------------------------------------------

    cumulative_assets = (
        1 + returns
    ).cumprod() - 1

    cumulative_assets["Portfolio"] = (
        1 + portfolio_return
    ).cumprod() - 1

    plt.figure(figsize=(12, 7))

    for column in cumulative_assets.columns:

        if column == "Portfolio":
            plt.plot(
                cumulative_assets.index,
                cumulative_assets[column],
                color="black",
                linewidth=2.8,
                label=column,
            )

        else:
            plt.plot(
                cumulative_assets.index,
                cumulative_assets[column],
                linewidth=1,
                alpha=0.75,
                label=column,
            )

    plt.axhline(
        0,
        color="gray",
        linewidth=0.8,
    )

    plt.title("Cumulative Performance Since 2018")
    plt.ylabel("Cumulative return")
    plt.xlabel("")
    plt.legend(ncol=3)
    plt.tight_layout()

    plt.savefig(
        CHART_DIR / "cumulative_performance.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # -----------------------------------------------------
    # 10. Create the correlation heatmap
    # -----------------------------------------------------

    correlation = all_returns.corr()

    correlation.to_csv(
        TABLE_DIR / "return_correlations.csv"
    )

    plt.figure(figsize=(10, 8))

    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
    )

    plt.title("Daily Return Correlations")
    plt.tight_layout()

    plt.savefig(
        CHART_DIR / "correlation_heatmap.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # -----------------------------------------------------
    # 11. Display results in the console
    # -----------------------------------------------------

    print("\nPortfolio statistics:")
    print(
        statistics.loc["Portfolio"].round(4)
    )

    print("\nTen largest one-day losses:")

    print(
        largest_losses[
            [
                "portfolio_return",
                "dollar_pnl",
                "portfolio_value",
            ]
        ].round(2)
    )

    print("\nAnalysis completed successfully.")

    print("\nTables saved to:")
    print(TABLE_DIR)

    print("\nCharts saved to:")
    print(CHART_DIR)


# =========================================================
# RUN THE PROGRAM
# =========================================================

if __name__ == "__main__":
    main()