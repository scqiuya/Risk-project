# Multi-Asset Portfolio Market Risk Analysis

An end-to-end Python market risk framework for measuring, validating, and stress-testing the risk of a diversified multi-asset portfolio.

## Project Overview

This project evaluates the market risk of a hypothetical $10 million multi-asset portfolio using Value at Risk (VaR), Expected Shortfall (ES), rolling backtesting, and stress testing.

Four VaR and ES methodologies are compared:

- Historical Simulation
- Normal Parametric Method
- EWMA Parametric Method
- Monte Carlo Simulation

The project also evaluates the forecasting performance of selected VaR models and estimates portfolio losses under historical and hypothetical stress scenarios.

## Business Problem

Financial institutions need to estimate potential portfolio losses under both normal and extreme market conditions.

This project addresses four practical risk-management questions:

1. How much could the portfolio lose over one trading day at the 95% and 99% confidence levels?
2. How sensitive are the estimates to different VaR methodologies?
3. Are the VaR forecasts accurately calibrated based on realized portfolio losses?
4. How vulnerable is the portfolio to historical crises and hypothetical macroeconomic shocks?

## Portfolio and Data

The analysis uses a hypothetical portfolio with an initial value of **$10 million**.

| Asset | Description | Weight |
|---|---|---:|
| SPY | U.S. large-cap equities | 25% |
| QQQ | U.S. technology equities | 15% |
| IEF | Intermediate-term U.S. Treasuries | 15% |
| TLT | Long-term U.S. Treasuries | 10% |
| LQD | Investment-grade corporate bonds | 10% |
| GLD | Gold | 10% |
| USO | Oil | 5% |
| UUP | U.S. dollar | 10% |

The portfolio weights sum to 100%.

The dataset contains daily adjusted prices and returns from January 2018 through August 2026. A 500-trading-day estimation window is used for current risk estimates and rolling backtesting.

The portfolio is modeled as a fixed-weight, daily-rebalanced portfolio.

## Portfolio Analysis

![Cumulative portfolio performance](outputs/charts/cumulative_performance.png)

![Asset return correlation heatmap](outputs/charts/correlation_heatmap.png)

## Methodology

### Historical Simulation

Historical Simulation estimates risk directly from the empirical distribution of portfolio returns without assuming that returns follow a normal distribution.

### Normal Parametric Method

The Normal Parametric method estimates VaR and ES using the portfolio mean and standard deviation under a normal-distribution assumption.

### EWMA Parametric Method

The Exponentially Weighted Moving Average model assigns more weight to recent observations, allowing volatility estimates to respond more quickly to changing market conditions.

### Monte Carlo Simulation

Monte Carlo Simulation generates 10,000 correlated asset-return scenarios using the estimated covariance matrix and Cholesky decomposition.

A fixed random seed is used to ensure that the simulation results are reproducible.

## Current VaR and Expected Shortfall Results

VaR estimates the portfolio loss threshold at a selected confidence level. Expected Shortfall estimates the average loss conditional on losses exceeding VaR.

All VaR and ES estimates are reported as positive dollar loss amounts.

![VaR model comparison](outputs/charts/var_model_comparison.png)

![Expected Shortfall model comparison](outputs/charts/es_model_comparison.png)

Detailed numerical results are available in:

- `outputs/tables/current_var_es_comparison.csv`
- `outputs/tables/historical_var_es.csv`
- `outputs/tables/normal_parametric_var_es.csv`
- `outputs/tables/ewma_parametric_var_es.csv`

## Current VaR and Expected Shortfall Results

VaR estimates the portfolio loss threshold at a selected confidence level. Expected Shortfall estimates the average loss conditional on losses exceeding VaR.

All VaR and ES estimates are reported as positive dollar loss amounts.

![VaR model comparison](outputs/charts/var_model_comparison.png)

![Expected Shortfall model comparison](outputs/charts/es_model_comparison.png)

![Monte Carlo P&L distribution](outputs/charts/monte_carlo_pnl_distribution.png)

Detailed results are available in:

- `outputs/tables/current_var_es_comparison.csv`
- `outputs/tables/historical_var_es.csv`
- `outputs/tables/normal_parametric_var_es.csv`
- `outputs/tables/ewma_parametric_var_es.csv`


## Backtesting Design

The project conducts one-day-ahead rolling backtesting of 99% VaR using a 500-trading-day estimation window.

For each forecast date:

1. Only information available before the forecast date is used.
2. A VaR forecast is calculated from the preceding 500 observations.
3. The forecast is compared with the next realized portfolio return.
4. A VaR exception is recorded when the realized loss exceeds the forecast VaR.

This design avoids look-ahead bias because the realized return is never included in the window used to forecast its own risk.

The following tests are used:

- Exception rate
- Kupiec Unconditional Coverage Test
- Christoffersen Independence Test
- Christoffersen Conditional Coverage Test
- Exception clustering diagnostics

![Rolling VaR backtesting](outputs/charts/var_backtesting.png)

![Exception rates](outputs/charts/exception_rates.png)

![Breach timeline](outputs/charts/breach_timeline.png)

Detailed results are available in:

- `outputs/tables/backtesting_results.csv`
- `outputs/tables/statistical_tests.csv`
- `outputs/tables/breach_diagnostics.csv`
- `outputs/tables/model_ranking.csv`

## Stress Testing

The stress-testing framework evaluates portfolio performance under historical and hypothetical market shocks.

### Historical Scenarios

- COVID-19 market shock
- 2022 inflation and interest-rate shock
- Worst historical five-day portfolio period

### Hypothetical Scenarios

- Traditional recession
- Inflationary recession

The analysis also decomposes portfolio risk by asset to identify which positions contribute most to volatility and scenario losses.

![Asset loss contribution](outputs/charts/asset_loss_contribution.png)

![Volatility contribution](outputs/charts/volatility_contribution.png)

Detailed stress-testing results are available in:

- `outputs/tables/stress_scenario_table.csv`
- `outputs/tables/risk_contribution_table.csv`
- `outputs/tables/scenario_loss_contributions.csv`
- `outputs/tables/volatility_contribution.csv`
- `outputs/tables/asset_class_concentration.csv`


## Key Findings

1. **Model choice materially affects measured tail risk.** Models differ because they use different assumptions about return distributions, volatility dynamics, and extreme observations.

2. **Backtesting is necessary for evaluating forecast reliability.** A larger VaR estimate is not automatically a better estimate; an effective model should produce an exception frequency close to the selected confidence level without excessive clustering.

3. **Diversification changes across stress regimes.** Assets that provide diversification during normal periods may become more correlated during market stress, increasing portfolio losses.

> The model-specific numerical findings should be updated using the final results in `backtesting_results.csv`, `model_ranking.csv`, and `stress_scenario_table.csv`.

## Model Limitations

1. **Distributional assumptions:** The Normal, EWMA, and Monte Carlo implementations may underestimate skewness, fat tails, nonlinear exposure, and abrupt structural breaks.

2. **Simplified portfolio assumptions:** The analysis assumes fixed portfolio weights, daily rebalancing, liquid markets, and no transaction costs, bid-ask spreads, taxes, or liquidity constraints.

Additional limitations include dependence on historical data and the subjective specification of hypothetical stress scenarios.

## Remediation Recommendations

1. Extend the Monte Carlo model using Student-t distributions, filtered historical simulation, or copula-based dependence to better capture fat tails and nonlinear relationships.

2. Supplement statistical backtesting with additional rolling windows, volatility regimes, liquidity shocks, sensitivity analysis, and scenario-severity calibration.

## Dashboard

The Streamlit dashboard contains four sections:

- Portfolio Overview
- VaR and Expected Shortfall
- Backtesting
- Stress Testing

To launch the dashboard locally:

```bash
streamlit run app/dashboard.py