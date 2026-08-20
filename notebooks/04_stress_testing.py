from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# 1. Project paths
# ============================================================

# This file should be:
# portfolio-risk-project/notebooks/04_stress_testing.py
#
# parents[0] = notebooks
# parents[1] = portfolio-risk-project
PROJECT_ROOT = Path(__file__).resolve().parents[1]

RETURNS_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "daily_returns.csv"
)

PORTFOLIO_FILE = (
    PROJECT_ROOT
    / "config"
    / "portfolio.csv"
)

TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
CHARTS_DIR = PROJECT_ROOT / "outputs" / "charts"

TABLES_DIR.mkdir(parents=True, exist_ok=True)
CHARTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. Day 4 settings
# ============================================================

# Keep this consistent with Days 2 and 3.
portfolio_value = 10_000_000

# Used later for current volatility-risk decomposition.
risk_window = 500

ASSET_CLASS = {
    "SPY": "Equity",
    "QQQ": "Equity",
    "IEF": "Rates",
    "TLT": "Rates",
    "LQD": "Credit",
    "GLD": "Commodity",
    "USO": "Commodity",
    "UUP": "FX"
}


# ============================================================
# 3. Validate input files
# ============================================================

if not RETURNS_FILE.exists():
    raise FileNotFoundError(
        f"Daily returns file not found:\n{RETURNS_FILE}"
    )

if not PORTFOLIO_FILE.exists():
    raise FileNotFoundError(
        f"Portfolio configuration file not found:\n{PORTFOLIO_FILE}"
    )


# ============================================================
# 4. Load daily returns
# ============================================================

# The first column of daily_returns.csv should be the date index.
returns = pd.read_csv(
    RETURNS_FILE,
    index_col=0,
    parse_dates=True
)

returns.index = pd.to_datetime(returns.index)
returns.index.name = "Date"

# Clean ticker names in case the CSV contains extra spaces.
returns.columns = (
    returns.columns
    .astype(str)
    .str.strip()
    .str.upper()
)

# Force return observations to numeric.
returns = returns.apply(pd.to_numeric, errors="coerce")

# Ensure chronological order and remove duplicate dates.
returns = (
    returns
    .sort_index()
    .loc[lambda x: ~x.index.duplicated(keep="last")]
)


# ============================================================
# 5. Load portfolio weights
# ============================================================

portfolio = pd.read_csv(PORTFOLIO_FILE)

# Standardize column names.
portfolio.columns = (
    portfolio.columns
    .astype(str)
    .str.strip()
    .str.lower()
)

required_columns = {"ticker", "weight"}

if not required_columns.issubset(portfolio.columns):
    raise ValueError(
        "portfolio.csv must contain the columns "
        "'ticker' and 'weight'. "
        f"Found: {portfolio.columns.tolist()}"
    )

portfolio["ticker"] = (
    portfolio["ticker"]
    .astype(str)
    .str.strip()
    .str.upper()
)

portfolio["weight"] = pd.to_numeric(
    portfolio["weight"],
    errors="raise"
)

weights = portfolio.set_index("ticker")["weight"]

# Check for duplicate assets.
if weights.index.duplicated().any():
    duplicate_tickers = weights.index[
        weights.index.duplicated()
    ].tolist()

    raise ValueError(
        f"Duplicate tickers in portfolio.csv: "
        f"{duplicate_tickers}"
    )

# Confirm that weights sum to 100%.
if not np.isclose(weights.sum(), 1.0):
    raise ValueError(
        f"Portfolio weights sum to {weights.sum():.6f}, "
        "not 1.0."
    )


# ============================================================
# 6. Align returns and portfolio
# ============================================================

missing_assets = weights.index.difference(returns.columns)

if len(missing_assets) > 0:
    raise ValueError(
        "The following portfolio assets are missing from "
        f"daily_returns.csv: {missing_assets.tolist()}"
    )

# Keep only portfolio instruments and arrange columns in the
# same order as the weights.
returns = returns.loc[:, weights.index]

# Remove dates with missing returns for any portfolio asset.
returns = returns.dropna(how="any")

# Daily portfolio return based on fixed portfolio weights.
portfolio_returns = returns.mul(
    weights,
    axis="columns"
).sum(axis=1)


# ============================================================
# 7. Basic validation
# ============================================================

print("=" * 65)
print("DAY 4 — STRESS TESTING AND RISK DECOMPOSITION")
print("=" * 65)

print(f"\nProject root:\n{PROJECT_ROOT}")
print(f"\nReturns file:\n{RETURNS_FILE}")
print(f"\nPortfolio file:\n{PORTFOLIO_FILE}")

print("\nPortfolio weights:")
print(weights.to_string())

print(f"\nWeight sum: {weights.sum():.6f}")
print(f"Portfolio value: ${portfolio_value:,.0f}")

print(f"\nReturn-data shape: {returns.shape}")
print(
    f"Return period: "
    f"{returns.index.min().date()} to "
    f"{returns.index.max().date()}"
)

print("\nFirst five portfolio returns:")
print(portfolio_returns.head())


# ============================================================
# 8. Historical scenario definitions
# ============================================================

historical_scenarios = {
    "COVID-19 shock": (
        pd.Timestamp("2020-02-19"),
        pd.Timestamp("2020-03-23")
    ),
    "2022 inflation/rate shock": (
        pd.Timestamp("2022-01-03"),
        pd.Timestamp("2022-10-12")
    )
}


# Calculate rolling five-day compounded returns by instrument.
rolling_5d_asset_returns = (
    (1 + returns)
    .rolling(window=5)
    .apply(np.prod, raw=True)
    - 1
)

# Portfolio return based on the initial portfolio weights.
rolling_5d_portfolio_return = (
    rolling_5d_asset_returns
    .mul(weights, axis="columns")
    .sum(axis=1)
)

worst_5d_end = rolling_5d_portfolio_return.idxmin()

worst_end_position = returns.index.get_loc(worst_5d_end)
worst_5d_start = returns.index[worst_end_position - 4]

historical_scenarios["Worst five-day period"] = (
    worst_5d_start,
    worst_5d_end
)

print("\nHistorical scenarios:")

for scenario, (start, end) in historical_scenarios.items():
    print(
        f"{scenario}: "
        f"{start.date()} to {end.date()}"
    )

print(
    "\nWorst five-day portfolio return: "
    f"{rolling_5d_portfolio_return.loc[worst_5d_end]:.2%}"
)


# ============================================================
# 9. Historical stress calculations
# ============================================================

def compounded_return(data):
    """Calculate compounded return for each dataframe column."""
    return (1 + data).prod() - 1


def historical_stress(
    returns_data,
    portfolio_weights,
    start,
    end,
    capital
):
    """
    Calculate instrument returns and portfolio contributions
    during one historical stress period.
    """

    period = returns_data.loc[
        start:end,
        portfolio_weights.index
    ]

    if period.empty:
        raise ValueError(
            f"No return observations between {start} and {end}."
        )

    asset_returns = compounded_return(period)

    return_contribution = (
        portfolio_weights * asset_returns
    )

    dollar_pnl = capital * return_contribution

    portfolio_return = return_contribution.sum()
    portfolio_pnl = dollar_pnl.sum()

    result = pd.DataFrame({
        "weight": portfolio_weights,
        "instrument_return": asset_returns,
        "return_contribution": return_contribution,
        "dollar_pnl": dollar_pnl,
        # Positive means contribution to portfolio loss.
        # Negative means the asset generated an offsetting gain.
        "loss_contribution": -dollar_pnl
    })

    result.index.name = "ticker"

    summary = {
        "start": period.index.min(),
        "end": period.index.max(),
        "observations": len(period),
        "portfolio_return": portfolio_return,
        "portfolio_pnl": portfolio_pnl,
        "total_dollar_loss": max(-portfolio_pnl, 0)
    }

    return summary, result


historical_summary_records = []
historical_details = {}

for scenario, (start, end) in historical_scenarios.items():

    summary, detail = historical_stress(
        returns_data=returns,
        portfolio_weights=weights,
        start=start,
        end=end,
        capital=portfolio_value
    )

    summary["scenario"] = scenario

    historical_summary_records.append(summary)
    historical_details[scenario] = detail


historical_summary = (
    pd.DataFrame(historical_summary_records)
    .set_index("scenario")
)

print("\nHistorical stress-scenario summary:")
print(
    historical_summary[
        [
            "start",
            "end",
            "observations",
            "portfolio_return",
            "portfolio_pnl",
            "total_dollar_loss"
        ]
    ].to_string()
)

# Every scenario's asset-level P&L must sum to portfolio P&L.
for scenario, detail in historical_details.items():

    contribution_sum = detail["dollar_pnl"].sum()
    reported_pnl = historical_summary.loc[
        scenario,
        "portfolio_pnl"
    ]

    if not np.isclose(contribution_sum, reported_pnl):
        raise ValueError(
            f"P&L attribution failed for {scenario}."
        )

print("\nHistorical P&L attribution checks passed.")


# ============================================================
# 10. Correlation and diversification analysis
# ============================================================

def average_pairwise_correlation(data):
    """Average of all unique off-diagonal correlations."""

    correlation_matrix = data.corr()

    upper_triangle = correlation_matrix.values[
        np.triu_indices_from(
            correlation_matrix,
            k=1
        )
    ]

    return float(np.nanmean(upper_triangle))


def diversification_ratio(data, portfolio_weights):
    """
    Weighted average asset volatility divided by
    portfolio volatility.
    """

    data = data.loc[:, portfolio_weights.index]

    annual_covariance = data.cov() * 252
    annual_asset_volatility = data.std() * np.sqrt(252)

    portfolio_volatility = np.sqrt(
        portfolio_weights
        @ annual_covariance
        @ portfolio_weights
    )

    if portfolio_volatility <= 0:
        return np.nan

    weighted_asset_volatility = (
        portfolio_weights @ annual_asset_volatility
    )

    return (
        weighted_asset_volatility
        / portfolio_volatility
    )

def correlation_comparison(
    returns_data,
    portfolio_weights,
    start,
    end
):
    """Compare a historical stress period with its baseline."""

    stress = returns_data.loc[
        start:end,
        portfolio_weights.index
    ]

    if stress.empty:
        raise ValueError(
            f"No stress observations between {start} and {end}."
        )

    number_of_stress_days = len(stress)

    start_position = returns_data.index.get_loc(
        stress.index[0]
    )

    baseline_start = max(
        0,
        start_position - number_of_stress_days
    )

    baseline = returns_data.iloc[
        baseline_start:start_position
    ][portfolio_weights.index]

    if len(baseline) < 20:
        raise ValueError(
            "Fewer than 20 observations in baseline period."
        )

    baseline_correlation = (
        average_pairwise_correlation(baseline)
    )

    stress_correlation = (
        average_pairwise_correlation(stress)
    )

    baseline_diversification = diversification_ratio(
        baseline,
        portfolio_weights
    )

    stress_diversification = diversification_ratio(
        stress,
        portfolio_weights
    )

    correlation_change = (
        stress_correlation - baseline_correlation
    )

    diversification_weakened = bool(
        correlation_change > 0
        and stress_diversification
        < baseline_diversification
    )

    return {
        "baseline_start": baseline.index.min(),
        "baseline_end": baseline.index.max(),
        "baseline_avg_correlation": baseline_correlation,
        "stress_avg_correlation": stress_correlation,
        "correlation_change": correlation_change,
        "baseline_diversification_ratio":
            baseline_diversification,
        "stress_diversification_ratio":
            stress_diversification,
        "diversification_weakened":
            diversification_weakened
    }

def worst_period_correlation_comparison(
    returns_data,
    portfolio_weights,
    worst_end,
    stress_window=20,
    baseline_window=60
):
    """Correlation analysis around the worst five-day period."""

    end_position = returns_data.index.get_loc(worst_end)

    stress_start_position = (
        end_position - stress_window + 1
    )

    baseline_start_position = (
        stress_start_position - baseline_window
    )

    if baseline_start_position < 0:
        raise ValueError(
            "Insufficient data before the worst period."
        )

    stress = returns_data.iloc[
        stress_start_position:end_position + 1
    ][portfolio_weights.index]

    baseline = returns_data.iloc[
        baseline_start_position:stress_start_position
    ][portfolio_weights.index]

    baseline_correlation = (
        average_pairwise_correlation(baseline)
    )

    stress_correlation = (
        average_pairwise_correlation(stress)
    )

    baseline_diversification = diversification_ratio(
        baseline,
        portfolio_weights
    )

    stress_diversification = diversification_ratio(
        stress,
        portfolio_weights
    )

    correlation_change = (
        stress_correlation - baseline_correlation
    )

    return {
        "baseline_start": baseline.index.min(),
        "baseline_end": baseline.index.max(),
        "baseline_avg_correlation": baseline_correlation,
        "stress_avg_correlation": stress_correlation,
        "correlation_change": correlation_change,
        "baseline_diversification_ratio":
            baseline_diversification,
        "stress_diversification_ratio":
            stress_diversification,
        "diversification_weakened": bool(
            correlation_change > 0
            and stress_diversification
            < baseline_diversification
        )
    }


correlation_results = {}

for scenario in [
    "COVID-19 shock",
    "2022 inflation/rate shock"
]:
    start, end = historical_scenarios[scenario]

    correlation_results[scenario] = (
        correlation_comparison(
            returns_data=returns,
            portfolio_weights=weights,
            start=start,
            end=end
        )
    )

correlation_results["Worst five-day period"] = (
    worst_period_correlation_comparison(
        returns_data=returns,
        portfolio_weights=weights,
        worst_end=worst_5d_end
    )
)

correlation_table = pd.DataFrame(
    correlation_results
).T

print("\nCorrelation and diversification analysis:")
print(correlation_table.to_string())

# ============================================================
# 11. Hypothetical scenarios
# ============================================================

hypothetical_scenarios = pd.DataFrame({
    "Traditional recession": {
        "SPY": -0.20,
        "QQQ": -0.25,
        "IEF": 0.03,
        "TLT": 0.06,
        "LQD": -0.08,
        "GLD": 0.05,
        "USO": -0.25,
        "UUP": 0.08
    },
    "Inflationary recession": {
        "SPY": -0.18,
        "QQQ": -0.22,
        "IEF": -0.05,
        "TLT": -0.12,
        "LQD": -0.10,
        "GLD": 0.08,
        "USO": -0.15,
        "UUP": 0.05
    }
}).reindex(weights.index)

if hypothetical_scenarios.isna().any().any():
    raise ValueError(
        "At least one portfolio instrument does not have "
        "a hypothetical scenario shock."
    )


hypothetical_details = {}
hypothetical_summary_records = []

for scenario in hypothetical_scenarios.columns:

    scenario_returns = hypothetical_scenarios[scenario]

    return_contribution = weights * scenario_returns
    dollar_pnl = portfolio_value * return_contribution

    scenario_detail = pd.DataFrame({
        "weight": weights,
        "scenario_return": scenario_returns,
        "return_contribution": return_contribution,
        "dollar_pnl": dollar_pnl,
        "loss_contribution": -dollar_pnl
    })

    scenario_detail.index.name = "ticker"

    hypothetical_details[scenario] = scenario_detail

    portfolio_scenario_return = return_contribution.sum()
    portfolio_scenario_pnl = dollar_pnl.sum()

    hypothetical_summary_records.append({
        "scenario": scenario,
        "portfolio_return": portfolio_scenario_return,
        "portfolio_pnl": portfolio_scenario_pnl,
        "total_dollar_loss": max(
            -portfolio_scenario_pnl,
            0
        )
    })


hypothetical_summary = (
    pd.DataFrame(hypothetical_summary_records)
    .set_index("scenario")
)

print("\nHypothetical stress-scenario summary:")
print(hypothetical_summary.to_string())

expected_returns = {
    "Traditional recession": -0.0845,
    "Inflationary recession": -0.1020
}

for scenario, expected_return in expected_returns.items():

    calculated_return = hypothetical_summary.loc[
        scenario,
        "portfolio_return"
    ]

    if not np.isclose(calculated_return, expected_return):
        raise ValueError(
            f"Unexpected result for {scenario}: "
            f"{calculated_return:.4%}"
        )

print("\nHypothetical scenario checks passed.")

# ============================================================
# 12. Asset-level volatility contribution
# ============================================================

risk_returns = returns.tail(risk_window)

annual_covariance = risk_returns.cov() * 252
annual_asset_volatility = (
    risk_returns.std() * np.sqrt(252)
)

portfolio_variance = (
    weights @ annual_covariance @ weights
)

portfolio_volatility = np.sqrt(portfolio_variance)

marginal_volatility = (
    annual_covariance @ weights
) / portfolio_volatility

component_volatility = weights * marginal_volatility

volatility_contribution_pct = (
    component_volatility / portfolio_volatility
)

risk_contribution = pd.DataFrame({
    "asset_class": weights.index.map(ASSET_CLASS),
    "weight": weights,
    "annualized_asset_volatility":
        annual_asset_volatility,
    "marginal_volatility":
        marginal_volatility,
    "component_volatility":
        component_volatility,
    "volatility_contribution_pct":
        volatility_contribution_pct
})

risk_contribution.index.name = "ticker"

if not np.isclose(
    risk_contribution["component_volatility"].sum(),
    portfolio_volatility
):
    raise ValueError(
        "Component volatility does not sum to "
        "portfolio volatility."
    )

print(
    f"\nAnnualized portfolio volatility: "
    f"{portfolio_volatility:.2%}"
)

print("\nAsset-level volatility contribution:")
print(
    risk_contribution.sort_values(
        "volatility_contribution_pct",
        ascending=False
    ).to_string()
)

# ============================================================
# 13. Asset-class concentration
# ============================================================

asset_class_concentration = (
    risk_contribution
    .groupby("asset_class")
    .agg(
        portfolio_weight=("weight", "sum"),
        component_volatility=(
            "component_volatility",
            "sum"
        ),
        volatility_contribution_pct=(
            "volatility_contribution_pct",
            "sum"
        )
    )
)

for scenario, detail in hypothetical_details.items():

    scenario_detail = detail.copy()

    scenario_detail["asset_class"] = (
        scenario_detail.index.map(ASSET_CLASS)
    )

    class_loss = (
        scenario_detail
        .groupby("asset_class")["loss_contribution"]
        .sum()
    )

    column_name = (
        scenario.lower()
        .replace(" ", "_")
        + "_loss_contribution"
    )

    asset_class_concentration[column_name] = class_loss

asset_class_concentration = (
    asset_class_concentration
    .fillna(0)
    .sort_values(
        "volatility_contribution_pct",
        ascending=False
    )
)

print("\nAsset-class concentration:")
print(asset_class_concentration.to_string())


# ============================================================
# 14. Final stress-scenario table
# ============================================================

historical_output = historical_summary[
    [
        "start",
        "end",
        "portfolio_return",
        "portfolio_pnl",
        "total_dollar_loss"
    ]
].copy()

historical_output["scenario_type"] = "Historical"

hypothetical_output = hypothetical_summary[
    [
        "portfolio_return",
        "portfolio_pnl",
        "total_dollar_loss"
    ]
].copy()

hypothetical_output["start"] = pd.NaT
hypothetical_output["end"] = pd.NaT
hypothetical_output["scenario_type"] = "Hypothetical"

stress_scenario_table = pd.concat([
    historical_output,
    hypothetical_output
])

stress_scenario_table = stress_scenario_table.join(
    correlation_table[
        [
            "baseline_avg_correlation",
            "stress_avg_correlation",
            "correlation_change",
            "baseline_diversification_ratio",
            "stress_diversification_ratio",
            "diversification_weakened"
        ]
    ],
    how="left"
)

stress_scenario_table = stress_scenario_table[
    [
        "scenario_type",
        "start",
        "end",
        "portfolio_return",
        "portfolio_pnl",
        "total_dollar_loss",
        "baseline_avg_correlation",
        "stress_avg_correlation",
        "correlation_change",
        "baseline_diversification_ratio",
        "stress_diversification_ratio",
        "diversification_weakened"
    ]
].sort_values(
    "total_dollar_loss",
    ascending=False
)

print("\nFinal stress-scenario table:")
print(stress_scenario_table.to_string())

# ============================================================
# 15. Final asset-level risk-contribution table
# ============================================================

final_risk_table = risk_contribution.copy()

for scenario, detail in historical_details.items():

    column_name = (
        scenario.lower()
        .replace("-", "")
        .replace("/", "_")
        .replace(" ", "_")
        + "_loss"
    )

    final_risk_table[column_name] = (
        detail["loss_contribution"]
    )

for scenario, detail in hypothetical_details.items():

    column_name = (
        scenario.lower()
        .replace(" ", "_")
        + "_loss"
    )

    final_risk_table[column_name] = (
        detail["loss_contribution"]
    )

final_risk_table = final_risk_table.sort_values(
    "volatility_contribution_pct",
    ascending=False
)

print("\nFinal asset-level risk-contribution table:")
print(final_risk_table.to_string())


# ============================================================
# 16. Asset-level loss-contribution chart
# ============================================================

all_loss_contributions = {}

for scenario, detail in historical_details.items():
    all_loss_contributions[scenario] = (
        detail["loss_contribution"]
    )

for scenario, detail in hypothetical_details.items():
    all_loss_contributions[scenario] = (
        detail["loss_contribution"]
    )

loss_chart_data = pd.DataFrame(
    all_loss_contributions
).T

ax = loss_chart_data.plot(
    kind="bar",
    figsize=(15, 8),
    width=0.85
)

ax.axhline(
    y=0,
    color="black",
    linewidth=0.8
)

ax.set_title(
    "Asset-Level Contribution to Scenario Loss",
    fontsize=14,
    fontweight="bold"
)

ax.set_xlabel("Stress scenario")
ax.set_ylabel("Loss contribution ($)")

ax.legend(
    title="Instrument",
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

ax.grid(
    axis="y",
    linestyle="--",
    alpha=0.4
)

plt.xticks(rotation=25, ha="right")
plt.tight_layout()

loss_chart_file = (
    CHARTS_DIR
    / "asset_loss_contribution.png"
)

plt.savefig(
    loss_chart_file,
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

print(f"\nSaved chart: {loss_chart_file}")


# ============================================================
# 17. Volatility-contribution chart
# ============================================================

volatility_chart_data = (
    risk_contribution[
        "volatility_contribution_pct"
    ]
    .sort_values()
)

colors = np.where(
    volatility_chart_data >= 0,
    "steelblue",
    "seagreen"
)

fig, ax = plt.subplots(figsize=(9, 6))

ax.barh(
    volatility_chart_data.index,
    volatility_chart_data.values,
    color=colors
)

ax.axvline(
    x=0,
    color="black",
    linewidth=0.8
)

ax.set_title(
    "Asset Contribution to Portfolio Volatility",
    fontsize=14,
    fontweight="bold"
)

ax.set_xlabel("Percentage of portfolio volatility")
ax.set_ylabel("Instrument")

ax.xaxis.set_major_formatter(
    plt.FuncFormatter(lambda x, _: f"{x:.0%}")
)

ax.grid(
    axis="x",
    linestyle="--",
    alpha=0.4
)

plt.tight_layout()

volatility_chart_file = (
    CHARTS_DIR
    / "volatility_contribution.png"
)

plt.savefig(
    volatility_chart_file,
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

print(f"Saved chart: {volatility_chart_file}")

# ============================================================
# 18. Save Day 4 outputs
# ============================================================

stress_scenario_table.to_csv(
    TABLES_DIR / "stress_scenario_table.csv"
)

correlation_table.to_csv(
    TABLES_DIR / "correlation_analysis.csv"
)

risk_contribution.to_csv(
    TABLES_DIR / "volatility_contribution.csv"
)

final_risk_table.to_csv(
    TABLES_DIR / "risk_contribution_table.csv"
)

asset_class_concentration.to_csv(
    TABLES_DIR / "asset_class_concentration.csv"
)

loss_chart_data.to_csv(
    TABLES_DIR / "scenario_loss_contributions.csv"
)

# Save individual scenario details.
for scenario, detail in historical_details.items():

    safe_name = (
        scenario.lower()
        .replace("-", "")
        .replace("/", "_")
        .replace(" ", "_")
    )

    detail.to_csv(
        TABLES_DIR
        / f"historical_{safe_name}.csv"
    )

for scenario, detail in hypothetical_details.items():

    safe_name = (
        scenario.lower()
        .replace(" ", "_")
    )

    detail.to_csv(
        TABLES_DIR
        / f"hypothetical_{safe_name}.csv"
    )

print("\nAll Day 4 tables saved successfully.")

# ============================================================
# 19. Key findings
# ============================================================

worst_scenario = (
    stress_scenario_table["total_dollar_loss"].idxmax()
)

worst_scenario_loss = stress_scenario_table.loc[
    worst_scenario,
    "total_dollar_loss"
]

largest_volatility_contributor = (
    risk_contribution[
        "volatility_contribution_pct"
    ].idxmax()
)

largest_volatility_share = risk_contribution.loc[
    largest_volatility_contributor,
    "volatility_contribution_pct"
]

traditional_equity_loss = (
    hypothetical_details["Traditional recession"]
    .loc[["SPY", "QQQ"], "loss_contribution"]
    .sum()
)

inflation_equity_loss = (
    hypothetical_details["Inflationary recession"]
    .loc[["SPY", "QQQ"], "loss_contribution"]
    .sum()
)

inflation_rates_loss = (
    hypothetical_details["Inflationary recession"]
    .loc[["IEF", "TLT"], "loss_contribution"]
    .sum()
)

weakened_scenarios = correlation_table.index[
    correlation_table["diversification_weakened"].astype(bool)
].tolist()

print("\n" + "=" * 65)
print("DAY 4 KEY FINDINGS")
print("=" * 65)

print(
    f"1. Largest stress loss: {worst_scenario}, "
    f"${worst_scenario_loss:,.0f}."
)

print(
    f"2. Largest volatility contributor: "
    f"{largest_volatility_contributor}, "
    f"{largest_volatility_share:.1%} of portfolio volatility."
)

print(
    f"3. SPY and QQQ contribute "
    f"${traditional_equity_loss:,.0f} of loss under the "
    "traditional recession."
)

print(
    f"4. SPY and QQQ contribute "
    f"${inflation_equity_loss:,.0f} of loss under the "
    "inflationary recession."
)

print(
    f"5. IEF and TLT contribute "
    f"${inflation_rates_loss:,.0f} of loss under the "
    "inflationary recession."
)

if weakened_scenarios:
    print(
        "6. Diversification weakened in: "
        + ", ".join(weakened_scenarios)
    )
else:
    print(
        "6. The strict diversification-weakening condition "
        "was not triggered."
    )