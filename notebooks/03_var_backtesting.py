from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm, chi2


# ============================================================
# 1. Project paths
# ============================================================

# 03_var_backtesting.py is located in:
# portfolio-risk-project/notebooks/03_var_backtesting.py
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
# 2. Backtesting settings
# ============================================================

PORTFOLIO_VALUE = 10_000_000
WINDOW = 500
CONFIDENCE = 0.99
ALPHA = 1 - CONFIDENCE
LAMBDA_EWMA = 0.94


# ============================================================
# 3. Load asset returns
# ============================================================

if not RETURNS_FILE.exists():
    raise FileNotFoundError(
        f"Returns file not found:\n{RETURNS_FILE}"
    )

asset_returns = pd.read_csv(
    RETURNS_FILE,
    index_col=0,
    parse_dates=True
)

asset_returns = asset_returns.apply(
    pd.to_numeric,
    errors="coerce"
)

asset_returns = (
    asset_returns
    .dropna()
    .sort_index()
)

print("Return data loaded successfully.")
print("Shape:", asset_returns.shape)
print(
    "Period:",
    asset_returns.index.min(),
    "to",
    asset_returns.index.max()
)
print("Available assets:", asset_returns.columns.tolist())

# ============================================================
# 4. Load portfolio weights
# ============================================================

if not PORTFOLIO_FILE.exists():
    raise FileNotFoundError(
        f"Portfolio configuration not found:\n{PORTFOLIO_FILE}"
    )

portfolio_config = pd.read_csv(PORTFOLIO_FILE)

portfolio_config.columns = (
    portfolio_config.columns
    .str.strip()
    .str.lower()
)

WEIGHTS = (
    portfolio_config
    .set_index("ticker")["weight"]
    .astype(float)
)

WEIGHTS.index = (
    WEIGHTS.index
    .astype(str)
    .str.strip()
    .str.upper()
)

asset_returns.columns = (
    asset_returns.columns
    .astype(str)
    .str.strip()
    .str.upper()
)

if not np.isclose(WEIGHTS.sum(), 1.0):
    raise ValueError(
        f"Portfolio weights sum to {WEIGHTS.sum():.6f}, not 1.0."
    )

missing_assets = WEIGHTS.index.difference(
    asset_returns.columns
)

if len(missing_assets) > 0:
    raise ValueError(
        f"Assets missing from daily_returns.csv: "
        f"{missing_assets.tolist()}\n"
        f"Available columns: {asset_returns.columns.tolist()}"
    )

asset_returns = asset_returns[WEIGHTS.index].dropna()

print("\nPortfolio weights:")
print(WEIGHTS)
print("Weight total:", WEIGHTS.sum())

# ============================================================
# 5. Construct daily portfolio returns
# ============================================================

portfolio_returns = (
    asset_returns
    .mul(WEIGHTS, axis=1)
    .sum(axis=1)
    .rename("portfolio_return")
)

print("\nPortfolio returns:")
print(portfolio_returns.head())
print("Observations:", len(portfolio_returns))
print("Mean daily return:", portfolio_returns.mean())
print("Daily volatility:", portfolio_returns.std())

# ============================================================
# 6. Define rolling VaR functions
# ============================================================

def validate_var_inputs(
    window_returns,
    portfolio_value,
    alpha
):
    """Validate common VaR-function inputs."""

    returns_array = np.asarray(
        window_returns,
        dtype=float
    )

    if len(returns_array) < 2:
        raise ValueError(
            "At least two return observations are required."
        )

    if np.isnan(returns_array).any():
        raise ValueError(
            "The estimation window contains missing values."
        )

    if portfolio_value <= 0:
        raise ValueError(
            "Portfolio value must be positive."
        )

    if not 0 < alpha < 1:
        raise ValueError(
            "Alpha must be between 0 and 1."
        )

    return returns_array


def calculate_historical_var(
    window_returns,
    portfolio_value,
    alpha=0.01
):
    """
    Calculate one-day historical VaR.

    VaR is returned as a positive dollar loss threshold.
    """
    returns_array = validate_var_inputs(
        window_returns,
        portfolio_value,
        alpha
    )

    return_quantile = np.quantile(
        returns_array,
        alpha
    )

    var_dollars = (
        -return_quantile
        * portfolio_value
    )

    return max(float(var_dollars), 0.0)


def calculate_normal_var(
    window_returns,
    portfolio_value,
    alpha=0.01
):
    """
    Calculate one-day normal parametric VaR.

    VaR is returned as a positive dollar loss threshold.
    """
    returns_array = validate_var_inputs(
        window_returns,
        portfolio_value,
        alpha
    )

    mean_return = np.mean(returns_array)
    volatility = np.std(
        returns_array,
        ddof=1
    )

    return_quantile = (
        mean_return
        + norm.ppf(alpha) * volatility
    )

    var_dollars = (
        -return_quantile
        * portfolio_value
    )

    return max(float(var_dollars), 0.0)


def calculate_ewma_var(
    window_returns,
    portfolio_value,
    alpha=0.01,
    lambda_ewma=0.94
):
    """
    Calculate one-day EWMA parametric VaR.

    The model assumes a zero conditional daily mean.
    """
    returns_array = validate_var_inputs(
        window_returns,
        portfolio_value,
        alpha
    )

    if not 0 < lambda_ewma < 1:
        raise ValueError(
            "EWMA lambda must be between 0 and 1."
        )

    # Initialize with the first squared return.
    ewma_variance = returns_array[0] ** 2

    # The final update produces the next-day variance forecast.
    for return_value in returns_array[1:]:
        ewma_variance = (
            lambda_ewma * ewma_variance
            + (1 - lambda_ewma)
            * return_value**2
        )

    forecast_volatility = np.sqrt(
        ewma_variance
    )

    var_dollars = (
        -norm.ppf(alpha)
        * forecast_volatility
        * portfolio_value
    )

    return max(float(var_dollars), 0.0)

# ============================================================
# 7. Test VaR functions
# ============================================================

test_window = portfolio_returns.iloc[-WINDOW:]

historical_test_var = calculate_historical_var(
    test_window,
    PORTFOLIO_VALUE,
    ALPHA
)

normal_test_var = calculate_normal_var(
    test_window,
    PORTFOLIO_VALUE,
    ALPHA
)

ewma_test_var = calculate_ewma_var(
    test_window,
    PORTFOLIO_VALUE,
    ALPHA,
    LAMBDA_EWMA
)

print("\nTest 99% VaR estimates:")
print(f"Historical VaR: ${historical_test_var:,.2f}")
print(f"Normal VaR:     ${normal_test_var:,.2f}")
print(f"EWMA VaR:       ${ewma_test_var:,.2f}")

assert historical_test_var > 0
assert normal_test_var > 0
assert ewma_test_var > 0

print("VaR function sanity checks passed.")

# ============================================================
# 8. Run rolling 500-day backtest
# ============================================================

backtest_records = []

for i in range(WINDOW, len(portfolio_returns)):
    forecast_date = portfolio_returns.index[i]

    # Uses dates i-500 through i-1.
    # The realized return at i is not included in estimation.
    estimation_window = portfolio_returns.iloc[
        i-WINDOW:i
    ]
    estimation_start = estimation_window.index.min()
    estimation_end = estimation_window.index.max()

    realized_return = portfolio_returns.iloc[i]
    realized_pnl = PORTFOLIO_VALUE * realized_return
    realized_loss = -realized_pnl

    historical_var = calculate_historical_var(
        estimation_window,
        PORTFOLIO_VALUE,
        ALPHA
    )

    normal_var = calculate_normal_var(
        estimation_window,
        PORTFOLIO_VALUE,
        ALPHA
    )

    ewma_var = calculate_ewma_var(
        estimation_window,
        PORTFOLIO_VALUE,
        ALPHA,
        LAMBDA_EWMA
    )

    backtest_records.append({
        "date": forecast_date,
        "estimation_start": estimation_start,
        "estimation_end": estimation_end,
        "realized_return": realized_return,
        "realized_pnl": realized_pnl,
        "realized_loss": realized_loss,
        "historical_var_99": historical_var,
        "normal_var_99": normal_var,
        "ewma_var_99": ewma_var,
        "historical_breach": int(
            realized_loss > historical_var
        ),
        "normal_breach": int(
            realized_loss > normal_var
        ),
        "ewma_breach": int(
            realized_loss > ewma_var
        )
    })

backtest_results = (
    pd.DataFrame(backtest_records)
    .set_index("date")
)
backtest_results.index.name = "forecast_date"

# ============================================================
# 9. Validate backtesting results
# ============================================================

BREACH_COLUMNS = [
    "historical_breach",
    "normal_breach",
    "ewma_breach"
]

VAR_COLUMNS = [
    "historical_var_99",
    "normal_var_99",
    "ewma_var_99"
]

expected_observations = (
    len(portfolio_returns) - WINDOW
)

expected_exceptions = (
    expected_observations * ALPHA
)

print("\nBacktesting results:")
print(backtest_results.head())

print("\nBacktesting shape:")
print(backtest_results.shape)

print("\nExpected observations:")
print(expected_observations)

print("\nBacktesting period:")
print(
    backtest_results.index.min(),
    "to",
    backtest_results.index.max()
)

print("\nMissing values:")
print(backtest_results.isna().sum())

exception_counts = (
    backtest_results[BREACH_COLUMNS]
    .sum()
)

exception_rates = (
    backtest_results[BREACH_COLUMNS]
    .mean()
)

print("\nException counts:")
print(exception_counts)

print(
    "\nExpected exceptions for each "
    "correctly calibrated 99% VaR model:"
)
print(f"{expected_exceptions:.2f}")

print("\nException rates:")
print(
    exception_rates
    .mul(100)
    .round(3)
    .astype(str)
    + "%"
)

print("\nTen largest realized losses:")
print(
    backtest_results[
        ["realized_loss"] + VAR_COLUMNS
    ]
    .nlargest(10, "realized_loss")
    .round(2)
)

assert len(backtest_results) == expected_observations

assert not backtest_results.isna().any().any()

assert (
    backtest_results[VAR_COLUMNS] >= 0
).all().all()

assert (
    backtest_results[BREACH_COLUMNS]
    .isin([0, 1])
    .all()
    .all()
)

assert (
    backtest_results["estimation_end"]
    < backtest_results.index
).all()

print("\nAll backtesting validation checks passed.")


# ============================================================
# 10. Save backtesting dataset
# ============================================================

BACKTEST_FILE = (
    TABLES_DIR
    / "backtesting_results.csv"
)

backtest_results.to_csv(BACKTEST_FILE)

print(
    f"\nBacktesting results saved to:\n"
    f"{BACKTEST_FILE}"
)

# ============================================================
# 11. Kupiec unconditional-coverage test
# ============================================================

def log_probability(probability, count):
    """
    Calculate count * log(probability) safely.

    If count is zero, the contribution to the
    log-likelihood is zero.
    """
    if count == 0:
        return 0.0

    epsilon = 1e-12

    probability = np.clip(
        probability,
        epsilon,
        1 - epsilon
    )

    return count * np.log(probability)


def kupiec_test(
    exceptions,
    expected_rate=ALPHA
):
    """
    Test whether the observed exception rate equals
    the expected exception rate.

    Null hypothesis:
        P(exception) = expected_rate
    """
    exceptions = np.asarray(
        exceptions,
        dtype=int
    )

    number_observations = len(exceptions)
    number_exceptions = int(exceptions.sum())

    observed_rate = (
        number_exceptions
        / number_observations
    )

    # Likelihood under the null hypothesis:
    # exception probability equals 1%.
    null_log_likelihood = (
        log_probability(
            expected_rate,
            number_exceptions
        )
        + log_probability(
            1 - expected_rate,
            number_observations
            - number_exceptions
        )
    )

    # Likelihood using the observed exception rate.
    alternative_log_likelihood = (
        log_probability(
            observed_rate,
            number_exceptions
        )
        + log_probability(
            1 - observed_rate,
            number_observations
            - number_exceptions
        )
    )

    kupiec_lr = -2 * (
        null_log_likelihood
        - alternative_log_likelihood
    )

    # Prevent tiny negative values from floating-point error.
    kupiec_lr = max(float(kupiec_lr), 0.0)

    kupiec_pvalue = chi2.sf(
        kupiec_lr,
        df=1
    )

    return {
        "observations": number_observations,
        "exceptions": number_exceptions,
        "expected_exceptions":
            number_observations * expected_rate,
        "exception_rate": observed_rate,
        "kupiec_lr": kupiec_lr,
        "kupiec_pvalue": kupiec_pvalue
    }

# ============================================================
# 12. Christoffersen independence test
# ============================================================

def christoffersen_independence_test(exceptions):
    """
    Test whether VaR exceptions occur independently.

    Transition counts:
        n00: no breach followed by no breach
        n01: no breach followed by breach
        n10: breach followed by no breach
        n11: breach followed by breach
    """
    exceptions = np.asarray(
        exceptions,
        dtype=int
    )

    if len(exceptions) < 2:
        raise ValueError(
            "At least two exception observations are required."
        )

    previous_exception = exceptions[:-1]
    current_exception = exceptions[1:]

    n00 = int(np.sum(
        (previous_exception == 0)
        & (current_exception == 0)
    ))

    n01 = int(np.sum(
        (previous_exception == 0)
        & (current_exception == 1)
    ))

    n10 = int(np.sum(
        (previous_exception == 1)
        & (current_exception == 0)
    ))

    n11 = int(np.sum(
        (previous_exception == 1)
        & (current_exception == 1)
    ))

    total_transitions = (
        n00 + n01 + n10 + n11
    )

    # Overall probability of an exception.
    overall_probability = (
        (n01 + n11) / total_transitions
    )

    # Exception probability following no exception.
    probability_after_zero = (
        n01 / (n00 + n01)
        if (n00 + n01) > 0
        else 0.0
    )

    # Exception probability following an exception.
    probability_after_one = (
        n11 / (n10 + n11)
        if (n10 + n11) > 0
        else 0.0
    )

    # Null: exceptions are independent.
    null_log_likelihood = (
        log_probability(
            1 - overall_probability,
            n00 + n10
        )
        + log_probability(
            overall_probability,
            n01 + n11
        )
    )

    # Alternative: exception probability depends on
    # the previous day's exception status.
    alternative_log_likelihood = (
        log_probability(
            1 - probability_after_zero,
            n00
        )
        + log_probability(
            probability_after_zero,
            n01
        )
        + log_probability(
            1 - probability_after_one,
            n10
        )
        + log_probability(
            probability_after_one,
            n11
        )
    )

    independence_lr = -2 * (
        null_log_likelihood
        - alternative_log_likelihood
    )

    independence_lr = max(
        float(independence_lr),
        0.0
    )

    independence_pvalue = chi2.sf(
        independence_lr,
        df=1
    )

    return {
        "n00": n00,
        "n01": n01,
        "n10": n10,
        "n11": n11,
        "probability_after_no_breach":
            probability_after_zero,
        "probability_after_breach":
            probability_after_one,
        "independence_lr": independence_lr,
        "independence_pvalue":
            independence_pvalue
    }


# ============================================================
# 13. Conditional-coverage test
# ============================================================

def evaluate_var_model(
    exceptions,
    expected_rate=ALPHA,
    significance_level=0.05
):
    """
    Run Kupiec, independence, and conditional-coverage tests.
    """
    kupiec_results = kupiec_test(
        exceptions,
        expected_rate
    )

    independence_results = (
        christoffersen_independence_test(
            exceptions
        )
    )

    conditional_coverage_lr = (
        kupiec_results["kupiec_lr"]
        + independence_results["independence_lr"]
    )

    conditional_coverage_pvalue = chi2.sf(
        conditional_coverage_lr,
        df=2
    )

    return {
        **kupiec_results,
        **independence_results,
        "conditional_coverage_lr":
            conditional_coverage_lr,
        "conditional_coverage_pvalue":
            conditional_coverage_pvalue,
        "kupiec_pass":
            kupiec_results["kupiec_pvalue"]
            >= significance_level,
        "independence_pass":
            independence_results[
                "independence_pvalue"
            ] >= significance_level,
        "conditional_coverage_pass":
            conditional_coverage_pvalue
            >= significance_level
    }

# ============================================================
# 14. Create statistical-test comparison table
# ============================================================

MODEL_BREACH_COLUMNS = {
    "Historical": "historical_breach",
    "Normal": "normal_breach",
    "EWMA": "ewma_breach"
}

statistical_test_records = []

for model_name, breach_column in (
    MODEL_BREACH_COLUMNS.items()
):
    model_results = evaluate_var_model(
        backtest_results[breach_column],
        expected_rate=ALPHA
    )

    model_results["model"] = model_name

    statistical_test_records.append(
        model_results
    )

statistical_tests = (
    pd.DataFrame(statistical_test_records)
    .set_index("model")
)

TEST_DISPLAY_COLUMNS = [
    "observations",
    "exceptions",
    "expected_exceptions",
    "exception_rate",
    "kupiec_lr",
    "kupiec_pvalue",
    "independence_lr",
    "independence_pvalue",
    "conditional_coverage_lr",
    "conditional_coverage_pvalue",
    "kupiec_pass",
    "independence_pass",
    "conditional_coverage_pass"
]

print("\nStatistical validation results:")
print(
    statistical_tests[
        TEST_DISPLAY_COLUMNS
    ].round(4)
)

print("\nModel validation summary:")

for model_name, row in statistical_tests.iterrows():
    print(f"\n{model_name} VaR")
    print(
        f"  Exceptions: "
        f"{int(row['exceptions'])}"
    )
    print(
        f"  Exception rate: "
        f"{row['exception_rate']:.3%}"
    )
    print(
        f"  Kupiec p-value: "
        f"{row['kupiec_pvalue']:.4f}"
    )
    print(
        f"  Independence p-value: "
        f"{row['independence_pvalue']:.4f}"
    )
    print(
        f"  Conditional coverage p-value: "
        f"{row['conditional_coverage_pvalue']:.4f}"
    )

STATISTICAL_TEST_FILE = (
    TABLES_DIR
    / "statistical_tests.csv"
)

statistical_tests.to_csv(
    STATISTICAL_TEST_FILE
)

print(
    f"\nStatistical-test results saved to:\n"
    f"{STATISTICAL_TEST_FILE}"
)

# ============================================================
# 15. Plot P&L versus VaR with breaches
# ============================================================

MODEL_CHART_CONFIG = {
    "Historical": {
        "var_column": "historical_var_99",
        "breach_column": "historical_breach",
        "color": "darkorange"
    },
    "Normal": {
        "var_column": "normal_var_99",
        "breach_column": "normal_breach",
        "color": "green"
    },
    "EWMA": {
        "var_column": "ewma_var_99",
        "breach_column": "ewma_breach",
        "color": "purple"
    }
}

fig, axes = plt.subplots(
    nrows=3,
    ncols=1,
    figsize=(15, 14),
    sharex=True
)

for axis, (model_name, config) in zip(
    axes,
    MODEL_CHART_CONFIG.items()
):
    var_column = config["var_column"]
    breach_column = config["breach_column"]

    breach_rows = backtest_results[
        backtest_results[breach_column] == 1
    ]

    axis.plot(
        backtest_results.index,
        backtest_results["realized_pnl"],
        color="steelblue",
        linewidth=0.7,
        alpha=0.75,
        label="Realized daily P&L"
    )

    # VaR is a positive loss number, so plot its negative value.
    axis.plot(
        backtest_results.index,
        -backtest_results[var_column],
        color=config["color"],
        linewidth=1.2,
        label="Negative 99% VaR threshold"
    )

    axis.scatter(
        breach_rows.index,
        breach_rows["realized_pnl"],
        color="red",
        marker="x",
        s=50,
        linewidth=1.5,
        label=f"Breaches ({len(breach_rows)})",
        zorder=5
    )

    axis.axhline(
        0,
        color="black",
        linewidth=0.6
    )

    axis.set_title(
        f"{model_name} VaR Backtest"
    )

    axis.set_ylabel("Daily P&L ($)")
    axis.grid(alpha=0.2)
    axis.legend(loc="lower right")

axes[-1].set_xlabel("Forecast date")

fig.suptitle(
    "Rolling One-Day 99% VaR Backtesting",
    fontsize=16,
    y=1.01
)

plt.tight_layout()

BACKTEST_CHART_FILE = (
    CHARTS_DIR
    / "var_backtesting.png"
)

plt.savefig(
    BACKTEST_CHART_FILE,
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

print(
    f"\nBacktesting chart saved to:\n"
    f"{BACKTEST_CHART_FILE}"
)

# ============================================================
# 16. Compare rolling VaR estimates
# ============================================================

plt.figure(figsize=(15, 7))

plt.plot(
    backtest_results.index,
    backtest_results["historical_var_99"],
    label="Historical VaR",
    color="darkorange",
    linewidth=1.2
)

plt.plot(
    backtest_results.index,
    backtest_results["normal_var_99"],
    label="Normal VaR",
    color="green",
    linewidth=1.2
)

plt.plot(
    backtest_results.index,
    backtest_results["ewma_var_99"],
    label="EWMA VaR",
    color="purple",
    linewidth=1.2
)

plt.title(
    "Rolling One-Day 99% VaR Model Comparison"
)

plt.xlabel("Forecast date")
plt.ylabel("VaR ($)")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

VAR_COMPARISON_FILE = (
    CHARTS_DIR
    / "rolling_var_comparison.png"
)

plt.savefig(
    VAR_COMPARISON_FILE,
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

print(
    f"\nRolling VaR comparison saved to:\n"
    f"{VAR_COMPARISON_FILE}"
)

# ============================================================
# 17. Plot exception-rate comparison
# ============================================================

model_names = [
    "Historical",
    "Normal",
    "EWMA"
]

observed_exception_rates = [
    backtest_results["historical_breach"].mean(),
    backtest_results["normal_breach"].mean(),
    backtest_results["ewma_breach"].mean()
]

fig, ax = plt.subplots(figsize=(9, 6))

bars = ax.bar(
    model_names,
    np.array(observed_exception_rates) * 100,
    color=[
        "darkorange",
        "green",
        "purple"
    ],
    alpha=0.8
)

ax.axhline(
    ALPHA * 100,
    color="red",
    linestyle="--",
    linewidth=1.5,
    label="Expected rate: 1%"
)

for bar, rate in zip(
    bars,
    observed_exception_rates
):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.03,
        f"{rate:.2%}",
        ha="center",
        va="bottom"
    )

ax.set_title(
    "Observed 99% VaR Exception Rates"
)

ax.set_ylabel("Exception rate (%)")
ax.set_xlabel("VaR model")
ax.legend()
ax.grid(axis="y", alpha=0.2)

plt.tight_layout()

EXCEPTION_RATE_FILE = (
    CHARTS_DIR
    / "exception_rates.png"
)

plt.savefig(
    EXCEPTION_RATE_FILE,
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

print(
    f"\nException-rate chart saved to:\n"
    f"{EXCEPTION_RATE_FILE}"
)

# ============================================================
# 18. Breach-date and clustering analysis
# ============================================================

def create_breach_diagnostics(
    results,
    model_name,
    var_column,
    breach_column
):
    breach_data = results.loc[
        results[breach_column] == 1,
        [
            "realized_return",
            "realized_pnl",
            "realized_loss",
            var_column
        ]
    ].copy()

    breach_data = breach_data.rename(
        columns={var_column: "var_threshold"}
    )

    breach_data["model"] = model_name

    breach_data["loss_above_var"] = (
        breach_data["realized_loss"]
        - breach_data["var_threshold"]
    )

    breach_data["previous_breach_date"] = (
        breach_data.index.to_series().shift(1)
    )

    breach_data["calendar_days_since_previous"] = (
        breach_data.index.to_series()
        - breach_data["previous_breach_date"]
    ).dt.days

    breach_data["cluster_within_5_days"] = (
        breach_data[
            "calendar_days_since_previous"
        ] <= 5
    )

    return breach_data

breach_tables = []

for model_name, config in (
    MODEL_CHART_CONFIG.items()
):
    model_breaches = create_breach_diagnostics(
        backtest_results,
        model_name,
        config["var_column"],
        config["breach_column"]
    )

    breach_tables.append(model_breaches)

breach_diagnostics = pd.concat(
    breach_tables
).sort_index()

print("\nBreach dates and clustering:")
print(
    breach_diagnostics[
        [
            "model",
            "realized_loss",
            "var_threshold",
            "loss_above_var",
            "calendar_days_since_previous",
            "cluster_within_5_days"
        ]
    ].round(2)
)

BREACH_FILE = (
    TABLES_DIR
    / "breach_diagnostics.csv"
)

breach_diagnostics.to_csv(
    BREACH_FILE
)

print(
    f"\nBreach diagnostics saved to:\n"
    f"{BREACH_FILE}"
)

# ============================================================
# 19. Plot breach timeline
# ============================================================

fig, ax = plt.subplots(figsize=(15, 5))

model_positions = {
    "Historical": 3,
    "Normal": 2,
    "EWMA": 1
}

model_colors = {
    "Historical": "darkorange",
    "Normal": "green",
    "EWMA": "purple"
}

for model_name, position in model_positions.items():
    model_breaches = breach_diagnostics[
        breach_diagnostics["model"] == model_name
    ]

    ax.scatter(
        model_breaches.index,
        [position] * len(model_breaches),
        color=model_colors[model_name],
        s=45,
        alpha=0.8,
        label=model_name
    )

ax.set_yticks([1, 2, 3])
ax.set_yticklabels([
    "EWMA",
    "Normal",
    "Historical"
])

ax.set_title(
    "Timeline of 99% VaR Breaches"
)

ax.set_xlabel("Date")
ax.set_ylabel("VaR model")
ax.grid(axis="x", alpha=0.2)
ax.legend()

plt.tight_layout()

BREACH_TIMELINE_FILE = (
    CHARTS_DIR
    / "breach_timeline.png"
)

plt.savefig(
    BREACH_TIMELINE_FILE,
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

print(
    f"\nBreach timeline saved to:\n"
    f"{BREACH_TIMELINE_FILE}"
)

# ============================================================
# 20. Model responsiveness diagnostics
# ============================================================

backtest_results["realized_volatility_20d"] = (
    backtest_results["realized_return"]
    .rolling(20)
    .std()
    * np.sqrt(252)
)

DIAGNOSTIC_MODEL_COLUMNS = {
    "Historical": "historical_var_99",
    "Normal": "normal_var_99",
    "EWMA": "ewma_var_99"
}

diagnostic_records = []

for model_name, var_column in (
    DIAGNOSTIC_MODEL_COLUMNS.items()
):
    var_series = backtest_results[var_column]

    diagnostic_records.append({
        "model": model_name,
        "mean_var": var_series.mean(),
        "median_var": var_series.median(),
        "maximum_var": var_series.max(),
        "var_volatility": var_series.std(),
        "correlation_with_20d_volatility":
            var_series.corr(
                backtest_results[
                    "realized_volatility_20d"
                ]
            ),
        "mean_absolute_daily_var_change":
            var_series.diff().abs().mean(),
        "maximum_daily_var_increase":
            var_series.diff().max()
    })

diagnostic_summary = (
    pd.DataFrame(diagnostic_records)
    .set_index("model")
)

print("\nModel responsiveness diagnostics:")
print(diagnostic_summary.round(4))

DIAGNOSTIC_FILE = (
    TABLES_DIR
    / "diagnostic_summary.csv"
)

# ============================================================
# 21. Construct model-performance ranking
# ============================================================

model_ranking = statistical_tests.copy()

model_ranking["exception_rate_error"] = (
    model_ranking["exception_rate"]
    - ALPHA
).abs()

model_ranking["all_tests_pass"] = (
    model_ranking["kupiec_pass"]
    & model_ranking["independence_pass"]
    & model_ranking["conditional_coverage_pass"]
)

model_ranking = model_ranking.sort_values(
    by=[
        "all_tests_pass",
        "conditional_coverage_pvalue",
        "exception_rate_error"
    ],
    ascending=[
        False,
        False,
        True
    ]
)

model_ranking.insert(
    0,
    "rank",
    range(1, len(model_ranking) + 1)
)

RANKING_COLUMNS = [
    "rank",
    "exceptions",
    "exception_rate",
    "exception_rate_error",
    "kupiec_pvalue",
    "independence_pvalue",
    "conditional_coverage_pvalue",
    "all_tests_pass"
]

print("\nFinal model-performance ranking:")
print(
    model_ranking[RANKING_COLUMNS]
    .round(4)
)

RANKING_FILE = (
    TABLES_DIR
    / "model_ranking.csv"
)

model_ranking.to_csv(RANKING_FILE)

diagnostic_summary.to_csv(DIAGNOSTIC_FILE)