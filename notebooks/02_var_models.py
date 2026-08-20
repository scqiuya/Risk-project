from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm


# ============================================================
# 1. Locate project files
# ============================================================

# 02_var_models.py is located in:
# portfolio-risk-project/notebooks/02_var_models.py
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

# ============================================================
# Project paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RETURNS_FILE = (
    PROJECT_ROOT / "data" / "processed" / "daily_returns.csv"
)

PORTFOLIO_FILE = (
    PROJECT_ROOT / "config" / "portfolio.csv"
)

TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
CHARTS_DIR = PROJECT_ROOT / "outputs" / "charts"

# Create the folders if they do not already exist
TABLES_DIR.mkdir(parents=True, exist_ok=True)
CHARTS_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# 2. model settings
# ============================================================

portfolio_value = 10_000_000
window = 500
lambda_ewma = 0.94
confidence_levels = [0.95, 0.99]
random_seed = 42
n_simulations = 10_000


# ============================================================
# 3. Load asset returns
# ============================================================

if not RETURNS_FILE.exists():
    raise FileNotFoundError(
        f"Returns file not found:\n{RETURNS_FILE}"
    )

returns = pd.read_csv(
    RETURNS_FILE,
    index_col=0,
    parse_dates=True
)

# Convert all return columns to numeric
returns = returns.apply(
    pd.to_numeric,
    errors="coerce"
)

# Remove rows containing unavailable returns
returns = returns.dropna()

# Ensure chronological order
returns = returns.sort_index()


# ============================================================
# 4. Load portfolio weights
# ============================================================

if not PORTFOLIO_FILE.exists():
    raise FileNotFoundError(
        f"Portfolio configuration not found:\n{PORTFOLIO_FILE}"
    )

portfolio_config = pd.read_csv(PORTFOLIO_FILE)

# Standardize column names:
# "Ticker" becomes "ticker", "Weight" becomes "weight", etc.
portfolio_config.columns = (
    portfolio_config.columns
    .str.strip()
    .str.lower()
)

required_columns = {"ticker", "weight"}

if not required_columns.issubset(portfolio_config.columns):
    raise ValueError(
        "portfolio.csv must contain ticker and weight columns.\n"
        f"Existing columns: {portfolio_config.columns.tolist()}"
    )

portfolio_config["ticker"] = (
    portfolio_config["ticker"]
    .astype(str)
    .str.strip()
)

portfolio_config["weight"] = pd.to_numeric(
    portfolio_config["weight"],
    errors="raise"
)

# Convert the weight column into a ticker-indexed Series
weight_series = portfolio_config.set_index("ticker")["weight"]

# Align weights with the exact order of daily_returns.csv columns
weights = weight_series.reindex(returns.columns)

if weights.isna().any():
    missing_tickers = weights[
        weights.isna()
    ].index.tolist()

    raise ValueError(
        "No portfolio weight was found for these assets: "
        f"{missing_tickers}\n"
        f"Return columns: {returns.columns.tolist()}\n"
        f"Configured tickers: {weight_series.index.tolist()}"
    )

# Normalize weights so they sum to 1
weights = weights / weights.sum()


# ============================================================
# 5. Validate the inputs
# ============================================================

if len(returns) < window:
    raise ValueError(
        f"The model requires {window} trading days, "
        f"but daily_returns.csv contains only {len(returns)}."
    )

assert len(weights) == returns.shape[1]
assert np.isclose(weights.sum(), 1.0)
assert not returns.isna().any().any()
assert returns.index.is_monotonic_increasing


# ============================================================
# 6. Calculate portfolio returns
# ============================================================

# Series alignment makes this safer than returns @ weights
portfolio_returns = (
    returns
    .mul(weights, axis="columns")
    .sum(axis="columns")
)

# Most recent 500 complete trading days
current_returns = returns.iloc[-window:].copy()

current_portfolio_returns = (
    current_returns
    .mul(weights, axis="columns")
    .sum(axis="columns")
)


# ============================================================
# 7. Display model inputs
# ============================================================

print("Project root:")
print(PROJECT_ROOT)

print("\nReturn data:")
print(f"Shape: {returns.shape}")
print(f"Assets: {returns.columns.tolist()}")
print(
    f"Full period: {returns.index.min():%Y-%m-%d} "
    f"to {returns.index.max():%Y-%m-%d}"
)

print("\nPortfolio weights:")
print(weights)

print("\nCurrent risk-estimation window:")
print(f"Observations: {len(current_returns)}")
print(
    f"Period: {current_returns.index.min():%Y-%m-%d} "
    f"to {current_returns.index.max():%Y-%m-%d}"
)

print("\nCurrent portfolio-return summary:")
print(current_portfolio_returns.describe())

# ============================================================
# 8. Historical VaR and Expected Shortfall
# ============================================================

def historical_var_es(
    portfolio_return_series,
    confidence=0.95,
    portfolio_value=1.0
):
    """
    Calculate one-day historical VaR and Expected Shortfall.

    VaR and ES are returned as positive loss amounts.

    Parameters
    ----------
    portfolio_return_series : pd.Series or array-like
        Historical daily portfolio returns.
    confidence : float
        Confidence level, such as 0.95 or 0.99.
    portfolio_value : float
        Current portfolio market value.

    Returns
    -------
    dict
        Historical VaR, ES, return cutoff, and tail count.
    """

    portfolio_return_series = pd.Series(
        portfolio_return_series
    ).dropna()

    alpha = 1 - confidence

    # Lower-tail return quantile
    return_cutoff = portfolio_return_series.quantile(alpha)

    # Returns equal to or below the VaR cutoff
    tail_returns = portfolio_return_series[
        portfolio_return_series <= return_cutoff
    ]

    # Convert negative returns into positive dollar losses
    var = -return_cutoff * portfolio_value
    es = -tail_returns.mean() * portfolio_value

    return {
        "VaR": var,
        "ES": es,
        "Return cutoff": return_cutoff,
        "Tail observations": len(tail_returns)
    }

# ------------------------------------------------------------
# 8.1 Calculate 95% and 99% historical VaR and ES
# ------------------------------------------------------------

historical_results = []

for confidence in confidence_levels:
    result = historical_var_es(
        portfolio_return_series=current_portfolio_returns,
        confidence=confidence,
        portfolio_value=portfolio_value
    )

    historical_results.append({
        "Model": "Historical Simulation",
        "Confidence": confidence,
        "VaR": result["VaR"],
        "ES": result["ES"],
        "VaR Return": result["Return cutoff"],
        "Tail Observations": result["Tail observations"]
    })


# ------------------------------------------------------------
# 8.2 Validate unformatted numerical results
# ------------------------------------------------------------

for result in historical_results:
    assert result["VaR"] >= 0, "Historical VaR cannot be negative."
    assert result["ES"] >= result["VaR"], (
        "Historical ES should be greater than or equal to VaR."
    )


# ------------------------------------------------------------
# 8.3 Create the display table
# ------------------------------------------------------------

historical_table = pd.DataFrame(historical_results)

historical_table["Confidence"] = (
    historical_table["Confidence"] * 100
).map("{:.0f}%".format)

historical_table["VaR"] = historical_table["VaR"].round(2)
historical_table["ES"] = historical_table["ES"].round(2)

historical_table["VaR Return"] = (
    historical_table["VaR Return"] * 100
).round(4)

historical_table = historical_table.rename(
    columns={
        "VaR": "VaR ($)",
        "ES": "ES ($)",
        "VaR Return": "VaR Return (%)"
    }
)

print("\nHistorical VaR and Expected Shortfall:")
print(historical_table.to_string(index=False))


# ------------------------------------------------------------
# 8.4 Save the historical-results table
# ------------------------------------------------------------

historical_output_file = (
    TABLES_DIR / "historical_var_es.csv"
)

historical_table.to_csv(
    historical_output_file,
    index=False
)

print("\nSaved historical results to:")
print(historical_output_file)

# ============================================================
# 9. Normal Parametric VaR and Expected Shortfall
# ============================================================

def normal_parametric_var_es(
    asset_returns,
    portfolio_weights,
    confidence=0.95,
    portfolio_value=1.0
):
    """
    Calculate one-day Normal parametric VaR and Expected Shortfall.

    Parameters
    ----------
    asset_returns : pd.DataFrame
        Daily asset returns. Columns represent assets.

    portfolio_weights : pd.Series or array-like
        Fixed portfolio weights aligned with asset-return columns.

    confidence : float
        Confidence level, such as 0.95 or 0.99.

    portfolio_value : float
        Current portfolio market value.

    Returns
    -------
    dict
        Portfolio mean, volatility, VaR, and ES.
    """

    asset_returns = asset_returns.dropna()

    # Align named weights with asset-return columns
    if isinstance(portfolio_weights, pd.Series):
        portfolio_weights = portfolio_weights.reindex(
            asset_returns.columns
        )

        if portfolio_weights.isna().any():
            raise ValueError(
                "Portfolio weights do not match return columns."
            )

        weight_array = portfolio_weights.to_numpy()
    else:
        weight_array = np.asarray(portfolio_weights)

    if len(weight_array) != asset_returns.shape[1]:
        raise ValueError(
            "The number of portfolio weights must equal "
            "the number of assets."
        )

    # Estimate mean vector and covariance matrix
    mean_vector = asset_returns.mean().to_numpy()
    covariance_matrix = asset_returns.cov().to_numpy()

    # Portfolio daily mean return
    portfolio_mean = weight_array @ mean_vector

    # Portfolio daily variance and volatility
    portfolio_variance = (
        weight_array
        @ covariance_matrix
        @ weight_array
    )

    portfolio_volatility = np.sqrt(portfolio_variance)

    # Normal critical value
    z_score = norm.ppf(confidence)

    # VaR reported as a positive dollar loss
    var = (
        z_score * portfolio_volatility
        - portfolio_mean
    ) * portfolio_value

    # Normal Expected Shortfall
    es = (
        portfolio_volatility
        * norm.pdf(z_score)
        / (1 - confidence)
        - portfolio_mean
    ) * portfolio_value

    return {
        "VaR": var,
        "ES": es,
        "Portfolio mean": portfolio_mean,
        "Portfolio volatility": portfolio_volatility,
        "Z-score": z_score
    }

# ------------------------------------------------------------
# 9.1 Calculate 95% and 99% Normal VaR and ES
# ------------------------------------------------------------

normal_results = []

for confidence in confidence_levels:
    result = normal_parametric_var_es(
        asset_returns=current_returns,
        portfolio_weights=weights,
        confidence=confidence,
        portfolio_value=portfolio_value
    )

    normal_results.append({
        "Model": "Normal Parametric",
        "Confidence": confidence,
        "VaR": result["VaR"],
        "ES": result["ES"],
        "Portfolio Mean": result["Portfolio mean"],
        "Portfolio Volatility": result["Portfolio volatility"],
        "Z-score": result["Z-score"]
    })

# ------------------------------------------------------------
# 9.2 Validate results
# ------------------------------------------------------------

for result in normal_results:
    assert result["VaR"] >= 0, (
        "Normal parametric VaR cannot be negative."
    )

    assert result["ES"] >= result["VaR"], (
        "Normal parametric ES should be greater than "
        "or equal to VaR."
    )

print("\nNormal parametric validation passed.")

# ------------------------------------------------------------
# 9.3 Create the display table
# ------------------------------------------------------------

normal_table = pd.DataFrame(normal_results)

normal_table["Confidence"] = (
    normal_table["Confidence"] * 100
).map("{:.0f}%".format)

normal_table["Portfolio Mean"] = (
    normal_table["Portfolio Mean"] * 100
).round(4)

normal_table["Portfolio Volatility"] = (
    normal_table["Portfolio Volatility"] * 100
).round(4)

normal_table["VaR"] = normal_table["VaR"].round(2)
normal_table["ES"] = normal_table["ES"].round(2)
normal_table["Z-score"] = normal_table["Z-score"].round(4)

normal_table = normal_table.rename(
    columns={
        "VaR": "VaR ($)",
        "ES": "ES ($)",
        "Portfolio Mean": "Daily Mean (%)",
        "Portfolio Volatility": "Daily Volatility"
        " (%)"
    }
)

print("\nNormal Parametric VaR and Expected Shortfall:")
print(normal_table.to_string(index=False))

# ------------------------------------------------------------
# 9.4 Save the results
# ------------------------------------------------------------

normal_output_file = (
    TABLES_DIR / "normal_parametric_var_es.csv"
)

normal_table.to_csv(
    normal_output_file,
    index=False
)

print("\nSaved Normal parametric results to:")
print(normal_output_file)

# ============================================================
# 10. EWMA Parametric VaR and Expected Shortfall
# ============================================================

def calculate_ewma_covariances(
    asset_returns,
    lambda_=0.94,
    initial_window=20
):
    """
    Estimate a time series of covariance matrices using EWMA.

    Sigma_t = lambda * Sigma_(t-1)
              + (1 - lambda) * r_t * r_t'

    Returns
    -------
    covariance_history : list of np.ndarray
        EWMA covariance matrices.

    covariance_dates : pd.Index
        Date corresponding to each covariance matrix.
    """

    asset_returns = asset_returns.dropna().copy()

    if len(asset_returns) <= initial_window:
        raise ValueError(
            f"More than {initial_window} observations are required."
        )

    # RiskMetrics generally assumes approximately zero-mean
    # daily innovations. Demeaning prevents mean effects from
    # entering the covariance estimates.
    demeaned_returns = (
        asset_returns - asset_returns.mean()
    )

    return_array = demeaned_returns.to_numpy()

    # Initialize using the first 20 observations
    ewma_covariance = np.cov(
        return_array[:initial_window],
        rowvar=False,
        ddof=1
    )

    covariance_history = [ewma_covariance.copy()]
    covariance_dates = [
        asset_returns.index[initial_window - 1]
    ]

    # Recursively update the covariance matrix
    for observation_number in range(
        initial_window,
        len(return_array)
    ):
        current_return = return_array[observation_number]

        ewma_covariance = (
            lambda_ * ewma_covariance
            + (1 - lambda_) * np.outer(
                current_return,
                current_return
            )
        )

        covariance_history.append(
            ewma_covariance.copy()
        )

        covariance_dates.append(
            asset_returns.index[observation_number]
        )

    return covariance_history, pd.Index(covariance_dates)

def ewma_parametric_var_es(
    asset_returns,
    portfolio_weights,
    confidence=0.95,
    portfolio_value=1.0,
    lambda_=0.94
):
    """
    Calculate one-day EWMA Normal parametric VaR and ES.

    VaR and ES are returned as positive dollar losses.
    """

    asset_returns = asset_returns.dropna()

    if isinstance(portfolio_weights, pd.Series):
        aligned_weights = portfolio_weights.reindex(
            asset_returns.columns
        )

        if aligned_weights.isna().any():
            raise ValueError(
                "Portfolio weights do not match return columns."
            )

        weight_array = aligned_weights.to_numpy()
    else:
        weight_array = np.asarray(portfolio_weights)

    if len(weight_array) != asset_returns.shape[1]:
        raise ValueError(
            "The number of weights must equal "
            "the number of return columns."
        )

    covariance_history, covariance_dates = (
        calculate_ewma_covariances(
            asset_returns=asset_returns,
            lambda_=lambda_
        )
    )

    # Latest dynamic covariance estimate
    current_covariance = covariance_history[-1]

    portfolio_mean = (
        weight_array @ asset_returns.mean().to_numpy()
    )

    portfolio_variance = (
        weight_array
        @ current_covariance
        @ weight_array
    )

    portfolio_volatility = np.sqrt(
        max(portfolio_variance, 0)
    )

    z_score = norm.ppf(confidence)

    var = (
        z_score * portfolio_volatility
        - portfolio_mean
    ) * portfolio_value

    es = (
        portfolio_volatility
        * norm.pdf(z_score)
        / (1 - confidence)
        - portfolio_mean
    ) * portfolio_value

    return {
        "VaR": max(var, 0),
        "ES": max(es, 0),
        "Portfolio mean": portfolio_mean,
        "EWMA volatility": portfolio_volatility,
        "Z-score": z_score,
        "Covariance": current_covariance,
        "Covariance date": covariance_dates[-1]
    }


# ------------------------------------------------------------
# 10.1 Calculate current EWMA VaR and ES
# ------------------------------------------------------------

ewma_results = []

for confidence in confidence_levels:
    result = ewma_parametric_var_es(
        asset_returns=current_returns,
        portfolio_weights=weights,
        confidence=confidence,
        portfolio_value=portfolio_value,
        lambda_=lambda_ewma
    )

    ewma_results.append({
        "Model": "EWMA Parametric",
        "Confidence": confidence,
        "VaR": result["VaR"],
        "ES": result["ES"],
        "Portfolio Mean": result["Portfolio mean"],
        "EWMA Volatility": result["EWMA volatility"],
        "Lambda": lambda_ewma,
        "Covariance Date": result["Covariance date"]
    })

# ------------------------------------------------------------
# 10.2 Validate EWMA results
# ------------------------------------------------------------

for result in ewma_results:
    assert result["VaR"] >= 0, (
        "EWMA VaR cannot be negative."
    )

    assert result["ES"] >= result["VaR"], (
        "EWMA ES should be greater than or equal to VaR."
    )

print("\nEWMA validation passed.")

# ------------------------------------------------------------
# 10.3 Create EWMA results table
# ------------------------------------------------------------

ewma_table = pd.DataFrame(ewma_results)

ewma_table["Confidence"] = (
    ewma_table["Confidence"] * 100
).map("{:.0f}%".format)

ewma_table["VaR"] = ewma_table["VaR"].round(2)
ewma_table["ES"] = ewma_table["ES"].round(2)

ewma_table["Portfolio Mean"] = (
    ewma_table["Portfolio Mean"] * 100
).round(4)

ewma_table["EWMA Volatility"] = (
    ewma_table["EWMA Volatility"] * 100
).round(4)

ewma_table = ewma_table.rename(
    columns={
        "VaR": "VaR ($)",
        "ES": "ES ($)",
        "Portfolio Mean": "Daily Mean (%)",
        "EWMA Volatility": "EWMA Daily Volatility (%)"
    }
)

print("\nEWMA Parametric VaR and Expected Shortfall:")
print(ewma_table.to_string(index=False))

ewma_output_file = (
    TABLES_DIR / "ewma_parametric_var_es.csv"
)

ewma_table.to_csv(
    ewma_output_file,
    index=False
)

print("\nSaved EWMA results to:")
print(ewma_output_file)

# ------------------------------------------------------------
# 10.4 Rolling EWMA portfolio volatility
# ------------------------------------------------------------

def calculate_rolling_ewma_portfolio_volatility(
    asset_returns,
    portfolio_weights,
    lambda_=0.94
):
    """Calculate rolling daily EWMA portfolio volatility."""

    if isinstance(portfolio_weights, pd.Series):
        weight_array = (
            portfolio_weights
            .reindex(asset_returns.columns)
            .to_numpy()
        )
    else:
        weight_array = np.asarray(portfolio_weights)

    covariance_history, covariance_dates = (
        calculate_ewma_covariances(
            asset_returns=asset_returns,
            lambda_=lambda_
        )
    )

    volatility_values = []

    for covariance_matrix in covariance_history:
        variance = (
            weight_array
            @ covariance_matrix
            @ weight_array
        )

        volatility_values.append(
            np.sqrt(max(variance, 0))
        )

    return pd.Series(
        data=volatility_values,
        index=covariance_dates,
        name="EWMA Daily Volatility"
    )

rolling_ewma_volatility = (
    calculate_rolling_ewma_portfolio_volatility(
        asset_returns=returns,
        portfolio_weights=weights,
        lambda_=lambda_ewma
    )
)

plt.figure(figsize=(12, 6))

plt.plot(
    rolling_ewma_volatility.index,
    rolling_ewma_volatility * 100,
    color="darkred",
    linewidth=1.2
)

plt.title(
    "Rolling EWMA Portfolio Volatility "
    f"(Lambda = {lambda_ewma})"
)

plt.xlabel("Date")
plt.ylabel("Daily volatility (%)")
plt.grid(alpha=0.3)
plt.tight_layout()

ewma_chart_file = (
    CHARTS_DIR / "rolling_ewma_volatility.png"
)

plt.savefig(
    ewma_chart_file,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nSaved EWMA volatility chart to:")
print(ewma_chart_file)

# ============================================================
# 11. Monte Carlo VaR and Expected Shortfall
# ============================================================

def monte_carlo_var_es(
    asset_returns,
    portfolio_weights,
    confidence_levels=(0.95, 0.99),
    portfolio_value=1.0,
    n_simulations=10_000,
    random_seed=42
):
    """
    Calculate one-day Monte Carlo VaR and Expected Shortfall.

    Asset returns are simulated from a multivariate Normal
    distribution using Cholesky decomposition.

    Returns
    -------
    results : list of dict
        VaR and ES for every confidence level.

    simulated_pnl : np.ndarray
        Simulated one-day portfolio P&L values.

    simulated_asset_returns : np.ndarray
        Simulated correlated asset-return scenarios.
    """

    asset_returns = asset_returns.dropna()

    # Align portfolio weights with asset columns
    if isinstance(portfolio_weights, pd.Series):
        aligned_weights = portfolio_weights.reindex(
            asset_returns.columns
        )

        if aligned_weights.isna().any():
            raise ValueError(
                "Portfolio weights do not match return columns."
            )

        weight_array = aligned_weights.to_numpy()

    else:
        weight_array = np.asarray(portfolio_weights)

    if len(weight_array) != asset_returns.shape[1]:
        raise ValueError(
            "Number of weights must equal number of assets."
        )

    # Estimate inputs using the latest 500 trading days
    mean_vector = asset_returns.mean().to_numpy()
    covariance_matrix = asset_returns.cov().to_numpy()

    # Cholesky decomposition:
    # covariance_matrix = L @ L.T
    cholesky_matrix = np.linalg.cholesky(
        covariance_matrix
    )

    # Fixed random-number generator
    rng = np.random.default_rng(random_seed)

    # Independent standard Normal variables
    independent_normal_returns = rng.standard_normal(
        size=(
            n_simulations,
            asset_returns.shape[1]
        )
    )

    # Transform them into correlated asset returns
    simulated_asset_returns = (
        independent_normal_returns @ cholesky_matrix.T
        + mean_vector
    )

    # Simulated portfolio returns
    simulated_portfolio_returns = (
        simulated_asset_returns @ weight_array
    )

    # Convert returns to dollar P&L
    simulated_pnl = (
        simulated_portfolio_returns * portfolio_value
    )

    results = []

    for confidence in confidence_levels:
        alpha = 1 - confidence

        # Lower-tail P&L cutoff
        pnl_cutoff = np.quantile(
            simulated_pnl,
            alpha
        )

        tail_pnl = simulated_pnl[
            simulated_pnl <= pnl_cutoff
        ]

        # Report VaR and ES as positive dollar losses
        var = -pnl_cutoff
        es = -tail_pnl.mean()

        results.append({
            "Model": "Monte Carlo",
            "Confidence": confidence,
            "VaR": var,
            "ES": es,
            "P&L Cutoff": pnl_cutoff,
            "Tail Simulations": len(tail_pnl)
        })

    return (
        results,
        simulated_pnl,
        simulated_asset_returns
    )

# ------------------------------------------------------------
# 11.1 Run 10,000 correlated-return simulations
# ------------------------------------------------------------

(
    monte_carlo_results,
    simulated_pnl,
    simulated_asset_returns
) = monte_carlo_var_es(
    asset_returns=current_returns,
    portfolio_weights=weights,
    confidence_levels=confidence_levels,
    portfolio_value=portfolio_value,
    n_simulations=n_simulations,
    random_seed=random_seed
)

print(
    f"\nGenerated {len(simulated_pnl):,} "
    "Monte Carlo scenarios."
)

# ------------------------------------------------------------
# 11.2 Validate Monte Carlo results
# ------------------------------------------------------------

assert simulated_asset_returns.shape == (
    n_simulations,
    current_returns.shape[1]
)

assert len(simulated_pnl) == n_simulations
assert np.isfinite(simulated_pnl).all()

for result in monte_carlo_results:
    assert result["VaR"] >= 0, (
        "Monte Carlo VaR cannot be negative."
    )

    assert result["ES"] >= result["VaR"], (
        "Monte Carlo ES should be greater than or equal to VaR."
    )

print("Monte Carlo validation passed.")

# ------------------------------------------------------------
# 11.3 Create Monte Carlo results table
# ------------------------------------------------------------

monte_carlo_table = pd.DataFrame(
    monte_carlo_results
)

monte_carlo_table["Confidence"] = (
    monte_carlo_table["Confidence"] * 100
).map("{:.0f}%".format)

monte_carlo_table["VaR"] = (
    monte_carlo_table["VaR"].round(2)
)

monte_carlo_table["ES"] = (
    monte_carlo_table["ES"].round(2)
)

monte_carlo_table["P&L Cutoff"] = (
    monte_carlo_table["P&L Cutoff"].round(2)
)

monte_carlo_table = monte_carlo_table.rename(
    columns={
        "VaR": "VaR ($)",
        "ES": "ES ($)",
        "P&L Cutoff": "P&L Cutoff ($)"
    }
)

print("\nMonte Carlo VaR and Expected Shortfall:")
print(monte_carlo_table.to_string(index=False))

# ------------------------------------------------------------
# 11.4 Simulated portfolio P&L distribution
# ------------------------------------------------------------

mc_var_95 = next(
    result["VaR"]
    for result in monte_carlo_results
    if result["Confidence"] == 0.95
)

mc_var_99 = next(
    result["VaR"]
    for result in monte_carlo_results
    if result["Confidence"] == 0.99
)

plt.figure(figsize=(12, 6))

plt.hist(
    simulated_pnl,
    bins=80,
    density=True,
    color="steelblue",
    alpha=0.75,
    edgecolor="white"
)

# P&L losses are negative, so markers use -VaR
plt.axvline(
    -mc_var_95,
    color="darkorange",
    linestyle="--",
    linewidth=2,
    label=f"95% VaR = ${mc_var_95:,.0f}"
)

plt.axvline(
    -mc_var_99,
    color="darkred",
    linestyle="--",
    linewidth=2,
    label=f"99% VaR = ${mc_var_99:,.0f}"
)

plt.axvline(
    simulated_pnl.mean(),
    color="black",
    linestyle="-",
    linewidth=1.5,
    label=f"Mean P&L = ${simulated_pnl.mean():,.0f}"
)

plt.title(
    "Monte Carlo Simulated One-Day Portfolio P&L"
)

plt.xlabel("Simulated one-day P&L ($)")
plt.ylabel("Density")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

monte_carlo_chart_file = (
    CHARTS_DIR / "monte_carlo_pnl_distribution.png"
)

plt.savefig(
    monte_carlo_chart_file,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nSaved Monte Carlo P&L chart to:")
print(monte_carlo_chart_file)

# ============================================================
# 12. Current VaR and ES Model Comparison
# ============================================================

comparison_results = []

# ------------------------------------------------------------
# 12.1 Historical Simulation results
# ------------------------------------------------------------

for result in historical_results:
    comparison_results.append({
        "Model": "Historical Simulation",
        "Confidence": result["Confidence"],
        "VaR": result["VaR"],
        "ES": result["ES"]
    })

# ------------------------------------------------------------
# 12.2 Normal Parametric results
# ------------------------------------------------------------

for result in normal_results:
    comparison_results.append({
        "Model": "Normal Parametric",
        "Confidence": result["Confidence"],
        "VaR": result["VaR"],
        "ES": result["ES"]
    })

# ------------------------------------------------------------
# 12.3 EWMA Parametric results
# ------------------------------------------------------------

for result in ewma_results:
    comparison_results.append({
        "Model": "EWMA Parametric",
        "Confidence": result["Confidence"],
        "VaR": result["VaR"],
        "ES": result["ES"]
    })

# ------------------------------------------------------------
# 12.4 Monte Carlo results
# ------------------------------------------------------------

for result in monte_carlo_results:
    comparison_results.append({
        "Model": "Monte Carlo",
        "Confidence": result["Confidence"],
        "VaR": result["VaR"],
        "ES": result["ES"]
    })

# ------------------------------------------------------------
# 12.5 Create and validate comparison table
# ------------------------------------------------------------

comparison_table = pd.DataFrame(comparison_results)

# ES-to-VaR ratio is a useful tail-risk indicator
comparison_table["ES/VaR Ratio"] = (
    comparison_table["ES"]
    / comparison_table["VaR"]
)

expected_models = {
    "Historical Simulation",
    "Normal Parametric",
    "EWMA Parametric",
    "Monte Carlo"
}

assert set(comparison_table["Model"]) == expected_models
assert len(comparison_table) == 8
assert comparison_table["VaR"].notna().all()
assert comparison_table["ES"].notna().all()
assert (comparison_table["VaR"] >= 0).all()
assert (
    comparison_table["ES"]
    >= comparison_table["VaR"]
).all()

print("\nModel comparison validation passed.")

# ------------------------------------------------------------
# 12.6 Sort the comparison table
# ------------------------------------------------------------

model_order = [
    "Historical Simulation",
    "Normal Parametric",
    "EWMA Parametric",
    "Monte Carlo"
]

comparison_table["Model"] = pd.Categorical(
    comparison_table["Model"],
    categories=model_order,
    ordered=True
)

comparison_table = (
    comparison_table
    .sort_values(["Confidence", "Model"])
    .reset_index(drop=True)
)

comparison_table_raw = comparison_table.copy()
comparison_table_display = comparison_table.copy()

comparison_table_display["Confidence"] = (
    comparison_table_display["Confidence"] * 100
).map("{:.0f}%".format)

comparison_table_display["VaR"] = (
    comparison_table_display["VaR"].round(2)
)

comparison_table_display["ES"] = (
    comparison_table_display["ES"].round(2)
)

comparison_table_display["ES/VaR Ratio"] = (
    comparison_table_display["ES/VaR Ratio"].round(3)
)

comparison_table_display = (
    comparison_table_display.rename(
        columns={
            "VaR": "VaR ($)",
            "ES": "ES ($)"
        }
    )
)

print("\nCurrent One-Day VaR and ES Comparison:")
print(
    comparison_table_display.to_string(
        index=False
    )
)

# ------------------------------------------------------------
# 12.7 Save the final comparison table
# ------------------------------------------------------------

comparison_output_file = (
    TABLES_DIR / "current_var_es_comparison.csv"
)

comparison_table_display.to_csv(
    comparison_output_file,
    index=False
)

print("\nSaved final VaR/ES comparison to:")
print(comparison_output_file)

# ------------------------------------------------------------
# 12.8 VaR comparison chart
# ------------------------------------------------------------

var_chart_data = comparison_table_raw.pivot(
    index="Model",
    columns="Confidence",
    values="VaR"
)

# Preserve the desired model order
var_chart_data = var_chart_data.reindex(model_order)

var_chart_data.columns = [
    f"{confidence:.0%}"
    for confidence in var_chart_data.columns
]

ax = var_chart_data.plot(
    kind="bar",
    figsize=(11, 6),
    color=["steelblue", "darkred"],
    width=0.75
)

ax.set_title(
    "One-Day Portfolio VaR Comparison"
)

ax.set_xlabel("")
ax.set_ylabel("VaR ($)")
ax.legend(
    title="Confidence Level"
)

ax.tick_params(
    axis="x",
    rotation=20
)

ax.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

var_comparison_chart_file = (
    CHARTS_DIR / "var_model_comparison.png"
)

plt.savefig(
    var_comparison_chart_file,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nSaved VaR comparison chart to:")
print(var_comparison_chart_file)

es_chart_data = comparison_table_raw.pivot(
    index="Model",
    columns="Confidence",
    values="ES"
).reindex(model_order)

es_chart_data.columns = [
    f"{confidence:.0%}"
    for confidence in es_chart_data.columns
]

ax = es_chart_data.plot(
    kind="bar",
    figsize=(11, 6),
    color=["darkorange", "darkred"],
    width=0.75
)

ax.set_title(
    "One-Day Portfolio Expected Shortfall Comparison"
)
ax.set_xlabel("")
ax.set_ylabel("Expected Shortfall ($)")
ax.legend(title="Confidence Level")
ax.tick_params(axis="x", rotation=20)
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()

es_comparison_chart_file = (
    CHARTS_DIR / "es_model_comparison.png"
)

plt.savefig(
    es_comparison_chart_file,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

