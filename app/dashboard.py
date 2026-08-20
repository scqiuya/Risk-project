from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ============================================================
# 1. Streamlit page configuration
# ============================================================

st.set_page_config(
    page_title="Portfolio Market Risk Dashboard",
    page_icon="📊",
    layout="wide",
)


# ============================================================
# 2. Project paths
# ============================================================

# dashboard.py is located in:
# portfolio-risk-project/app/dashboard.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]

CONFIG_DIR = PROJECT_ROOT / "config"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
CHARTS_DIR = PROJECT_ROOT / "outputs" / "charts"


# Portfolio data
PORTFOLIO_FILE = CONFIG_DIR / "portfolio.csv"

RETURNS_FILE = (
    PROCESSED_DIR / "daily_returns.csv"
)

PERFORMANCE_FILE = (
    PROCESSED_DIR / "portfolio_daily_results.csv"
)


# VaR and ES
VAR_ES_FILE = (
    TABLES_DIR / "current_var_es_comparison.csv"
)

BACKTEST_FILE = (
    TABLES_DIR / "backtesting_results.csv"
)


# Backtesting summaries
BREACH_DIAGNOSTICS_FILE = (
    TABLES_DIR / "breach_diagnostics.csv"
)

STATISTICAL_TESTS_FILE = (
    TABLES_DIR / "statistical_tests.csv"
)

DIAGNOSTIC_SUMMARY_FILE = (
    TABLES_DIR / "diagnostic_summary.csv"
)


# Stress-testing results
STRESS_SUMMARY_FILE = (
    TABLES_DIR / "stress_scenario_table.csv"
)

STRESS_CONTRIBUTIONS_FILE = (
    TABLES_DIR / "scenario_loss_contributions.csv"
)

RISK_CONTRIBUTION_FILE = (
    TABLES_DIR / "risk_contribution_table.csv"
)

ASSET_CLASS_CONCENTRATION_FILE = (
    TABLES_DIR / "asset_class_concentration.csv"
)

VOLATILITY_CONTRIBUTION_FILE = (
    TABLES_DIR / "volatility_contribution.csv"
)

CORRELATION_FILE = (
    TABLES_DIR / "return_correlations.csv"
)

# ============================================================
# 3. Data-loading helpers
# ============================================================

@st.cache_data
def load_csv(file_path, date_columns=None, required=True):
    """
    Load a CSV file safely.

    Parameters
    ----------
    file_path : Path
        Location of the CSV file.
    date_columns : list or None
        Columns that should be converted to dates.
    required : bool
        Whether a missing file should produce an error or warning.
    """

    if not file_path.exists():
        message = f"Missing file: {file_path.name}"

        if required:
            st.error(message)
        else:
            st.warning(message)

        return None

    try:
        df = pd.read_csv(file_path)

        # CSV files saved with an index sometimes create
        # an unnamed first column.
        unnamed_columns = [
            column
            for column in df.columns
            if str(column).startswith("Unnamed:")
        ]

        if unnamed_columns:
            first_unnamed = unnamed_columns[0]

            # Rename the first unnamed column to date when
            # it appears to contain dates.
            potential_dates = pd.to_datetime(
                df[first_unnamed],
                errors="coerce",
            )

            if potential_dates.notna().mean() > 0.80:
                df = df.rename(
                    columns={first_unnamed: "date"}
                )
            else:
                df = df.drop(
                    columns=unnamed_columns
                )

        if date_columns:
            for column in date_columns:
                if column in df.columns:
                    df[column] = pd.to_datetime(
                        df[column],
                        errors="coerce",
                    )

        return df

    except Exception as error:
        st.error(
            f"Could not read {file_path.name}: {error}"
        )
        return None


def format_dollars(value):
    """Format a numeric value as dollars."""

    if value is None or pd.isna(value):
        return "N/A"

    return f"${value:,.0f}"


def format_percent(value):
    """Format a decimal value as a percentage."""

    if value is None or pd.isna(value):
        return "N/A"

    return f"{value:.2%}"

def display_saved_chart(
    chart_filename,
    caption=None,
):
    """Display a saved chart with missing-file handling."""

    chart_path = CHARTS_DIR / chart_filename

    if chart_path.exists():

        st.image(
            str(chart_path),
            caption=caption,
            use_container_width=True,
        )

    else:

        st.warning(
            f"Chart unavailable: {chart_filename}. "
            "Run the corresponding analysis script first."
        )



# ============================================================
# 4. Load project data
# ============================================================

portfolio = load_csv(
    PORTFOLIO_FILE
)

returns = load_csv(
    RETURNS_FILE,
    date_columns=["date"],
)

performance = load_csv(
    PERFORMANCE_FILE,
    date_columns=["Date"],
)

var_es = load_csv(
    VAR_ES_FILE
)

backtesting = load_csv(
    BACKTEST_FILE,
    date_columns=["Date"],
)

breach_diagnostics = load_csv(
    BREACH_DIAGNOSTICS_FILE,
    required=False,
)

statistical_tests = load_csv(
    STATISTICAL_TESTS_FILE,
    required=False,
)

diagnostic_summary = load_csv(
    DIAGNOSTIC_SUMMARY_FILE,
    required=False,
)

stress_summary = load_csv(
    STRESS_SUMMARY_FILE
)

stress_contributions = load_csv(
    STRESS_CONTRIBUTIONS_FILE
)

risk_contributions = load_csv(
    RISK_CONTRIBUTION_FILE,
    required=False,
)

asset_class_concentration = load_csv(
    ASSET_CLASS_CONCENTRATION_FILE,
    required=False,
)

volatility_contributions = load_csv(
    VOLATILITY_CONTRIBUTION_FILE,
    required=False,
)

correlations = load_csv(
    CORRELATION_FILE,
    required=False,
)


# ============================================================
# 5. Dashboard header
# ============================================================

st.title("Trading Portfolio Market Risk Dashboard")

st.caption(
    "Hypothetical $10 million multi-asset ETF portfolio | "
    "One-day VaR and Expected Shortfall"
)


# ============================================================
# 6. Sidebar
# ============================================================

with st.sidebar:

    st.header("Dashboard Information")

    st.write("Initial portfolio value: **$10,000,000**")
    st.write("Risk horizon: **1 trading day**")
    st.write("Rolling window: **500 trading days**")
    st.write("Confidence levels: **95% and 99%**")

    st.divider()

    st.subheader("Risk Models")

    st.markdown(
        """
        - Historical Simulation
        - Normal Parametric
        - EWMA Parametric
        - Monte Carlo Simulation
        """
    )

    st.divider()

    st.caption(
        "This portfolio is hypothetical and is used for "
        "educational market-risk analysis."
    )


# ============================================================
# 7. Create dashboard tabs
# ============================================================

portfolio_tab, risk_tab, backtest_tab, stress_tab = st.tabs(
    [
        "Portfolio",
        "VaR and ES",
        "Backtesting",
        "Stress Testing",
    ]
)



# ============================================================
# TAB 1: PORTFOLIO
# ============================================================

with portfolio_tab:

    st.header("Portfolio Overview")

    st.markdown(
        """
        This page summarizes portfolio performance, current exposures,
        and diversification. Dollar exposures are calculated using the
        latest portfolio value and the fixed portfolio weights.
        """
    )

    if performance is None or performance.empty:

        st.warning(
            "Portfolio performance data are not available. "
            "Run the portfolio analysis script first."
        )

    else:

        # ----------------------------------------------------
        # Prepare performance data
        # ----------------------------------------------------

        performance = performance.copy()

        performance["Date"] = pd.to_datetime(
            performance["Date"],
            errors="coerce",
        )

        performance = (
            performance
            .dropna(subset=["Date"])
            .sort_values("Date")
            .reset_index(drop=True)
        )

        initial_value = 10_000_000

        latest_value = performance["portfolio_value"].iloc[-1]
        latest_date = performance["Date"].iloc[-1]

        cumulative_return = (
            performance["cumulative_return"].iloc[-1]
        )

        annualized_volatility = (
            performance["portfolio_return"].std(ddof=1)
            * (252 ** 0.5)
        )

        running_peak = (
            performance["portfolio_value"].cummax()
        )

        performance["drawdown"] = (
            performance["portfolio_value"] / running_peak - 1
        )

        maximum_drawdown = performance["drawdown"].min()

        # ----------------------------------------------------
        # Main metrics
        # ----------------------------------------------------

        st.subheader("Current Portfolio Metrics")

        metric1, metric2, metric3, metric4 = st.columns(4)

        metric1.metric(
            label="Current Portfolio Value",
            value=format_dollars(latest_value),
            delta=format_dollars(
                latest_value - initial_value
            ),
            help=(
                "Latest portfolio value. The change is measured "
                "relative to the initial $10 million portfolio."
            ),
        )

        metric2.metric(
            label="Cumulative Return",
            value=format_percent(cumulative_return),
            help=(
                "Total portfolio return since the beginning "
                "of the analysis."
            ),
        )

        metric3.metric(
            label="Annualized Volatility",
            value=format_percent(annualized_volatility),
            help=(
                "Daily portfolio-return volatility multiplied "
                "by the square root of 252."
            ),
        )

        metric4.metric(
            label="Maximum Drawdown",
            value=format_percent(maximum_drawdown),
            help=(
                "Largest peak-to-trough decline in portfolio "
                "value over the analysis period."
            ),
        )

        st.caption(
            f"Latest portfolio observation: "
            f"{latest_date:%B %d, %Y}"
        )

        st.markdown(
            """
            This dashboard monitors the market risk of a hypothetical
            multi-asset ETF portfolio with an initial value of **$10 million**.

            The analysis covers portfolio performance, Value at Risk,
            Expected Shortfall, statistical backtesting, and historical and
            hypothetical stress scenarios.
            """
        )

        with st.sidebar:

            st.header("Dashboard Information")

            st.write("Initial portfolio value: **$10,000,000**")
            st.write("Risk horizon: **1 trading day**")
            st.write("Rolling window: **500 trading days**")
            st.write("Confidence levels: **95% and 99%**")

            st.divider()

            st.subheader("Risk Models")

            st.markdown(
                """
                - Historical Simulation
                - Normal Parametric
                - EWMA Parametric
                - Monte Carlo Simulation
                """
            )

            st.divider()

            st.caption(
                "This portfolio is hypothetical and is used for "
                "educational market-risk analysis."
            )

        # ----------------------------------------------------
        # Portfolio-value chart
        # ----------------------------------------------------

        st.subheader("Portfolio Performance")

        st.write(
            "The chart tracks the value of the hypothetical "
            "$10 million portfolio over time."
        )

        performance_chart = px.line(
            performance,
            x="Date",
            y="portfolio_value",
            labels={
                "Date": "Date",
                "portfolio_value": "Portfolio Value ($)",
            },
        )

        performance_chart.update_traces(
            line={
                "color": "#1f77b4",
                "width": 2,
            }
        )

        performance_chart.update_layout(
            hovermode="x unified",
            showlegend=False,
        )

        performance_chart.update_yaxes(
            tickprefix="$",
            tickformat=",.0f",
        )

        st.plotly_chart(
            performance_chart,
            use_container_width=True,
        )

        # ----------------------------------------------------
        # Drawdown chart
        # ----------------------------------------------------

        st.subheader("Portfolio Drawdown")

        st.write(
            "Drawdown measures the percentage decline from the "
            "portfolio's previous historical peak. Larger negative "
            "values indicate more severe losses."
        )

        drawdown_chart = px.area(
            performance,
            x="Date",
            y="drawdown",
            labels={
                "Date": "Date",
                "drawdown": "Drawdown",
            },
        )

        drawdown_chart.update_traces(
            line_color="#d62728",
            fillcolor="rgba(214, 39, 40, 0.30)",
        )

        drawdown_chart.update_layout(
            hovermode="x unified",
            showlegend=False,
        )

        drawdown_chart.update_yaxes(
            tickformat=".1%",
        )

        st.plotly_chart(
            drawdown_chart,
            use_container_width=True,
        )

        # ----------------------------------------------------
        # Daily P&L chart
        # ----------------------------------------------------

        st.subheader("Daily Portfolio Profit and Loss")

        st.write(
            "Positive bars represent daily portfolio gains; "
            "negative bars represent daily portfolio losses."
        )

        performance["pnl_direction"] = performance[
            "dollar_pnl"
        ].apply(
            lambda value: "Gain" if value >= 0 else "Loss"
        )

        pnl_chart = px.bar(
            performance,
            x="Date",
            y="dollar_pnl",
            color="pnl_direction",
            color_discrete_map={
                "Gain": "#2ca02c",
                "Loss": "#d62728",
            },
            labels={
                "Date": "Date",
                "dollar_pnl": "Daily P&L ($)",
                "pnl_direction": "Result",
            },
        )

        pnl_chart.update_layout(
            hovermode="x unified",
        )

        pnl_chart.update_yaxes(
            tickprefix="$",
            tickformat=",.0f",
        )

        st.plotly_chart(
            pnl_chart,
            use_container_width=True,
        )


        # ----------------------------------------------------
        # Portfolio weights and dollar exposures
        # ----------------------------------------------------

        st.subheader("Current Portfolio Exposures")

        st.write(
            "Dollar exposure equals the latest portfolio value "
            "multiplied by each instrument's fixed portfolio weight."
        )

        if portfolio is None or portfolio.empty:

            st.warning(
                "Portfolio configuration data are unavailable."
            )

        else:

            exposure_table = portfolio.copy()

            # Normalize common column-name differences
            exposure_table.columns = [
                str(column).strip().lower()
                for column in exposure_table.columns
            ]

            if (
                "ticker" in exposure_table.columns
                and "weight" in exposure_table.columns
            ):

                exposure_table["exposure_dollars"] = (
                    exposure_table["weight"] * latest_value
                )

                weight_col, exposure_col = st.columns(2)

                with weight_col:

                    weight_chart = px.pie(
                        exposure_table,
                        names="ticker",
                        values="weight",
                        title="Portfolio Weights",
                        hole=0.40,
                    )

                    weight_chart.update_traces(
                        textposition="inside",
                        textinfo="label+percent",
                    )

                    st.plotly_chart(
                        weight_chart,
                        use_container_width=True,
                    )

                with exposure_col:

                    exposure_chart = px.bar(
                        exposure_table.sort_values(
                            "exposure_dollars",
                            ascending=False,
                        ),
                        x="ticker",
                        y="exposure_dollars",
                        title="Current Dollar Exposure",
                        labels={
                            "ticker": "Instrument",
                            "exposure_dollars": "Exposure ($)",
                        },
                    )

                    exposure_chart.update_yaxes(
                        tickprefix="$",
                        tickformat=",.0f",
                    )

                    st.plotly_chart(
                        exposure_chart,
                        use_container_width=True,
                    )

                display_exposure = exposure_table.copy()

                display_exposure["Weight"] = (
                    display_exposure["weight"].map(
                        lambda value: f"{value:.1%}"
                    )
                )

                display_exposure["Dollar Exposure"] = (
                    display_exposure[
                        "exposure_dollars"
                    ].map(
                        lambda value: f"${value:,.0f}"
                    )
                )

                with st.expander(
                    "View portfolio exposure table"
                ):

                    st.dataframe(
                        display_exposure[
                            [
                                "ticker",
                                "Weight",
                                "Dollar Exposure",
                            ]
                        ].rename(
                            columns={"ticker": "Instrument"}
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )

            else:

                st.warning(
                    "portfolio.csv must contain ticker and weight "
                    "columns to display portfolio exposures."
                )


        # ----------------------------------------------------
        # Correlation heatmap
        # ----------------------------------------------------

        st.subheader("Asset Return Correlations")

        st.write(
            "Correlation measures how closely asset returns move "
            "together. Values near 1 indicate similar movements, "
            "while values near -1 indicate opposing movements."
        )

        if returns is None or returns.empty:

            st.warning(
                "Daily return data are unavailable."
            )

        else:

            returns_for_correlation = returns.copy()

            # Remove date columns and retain only asset returns
            numeric_returns = (
                returns_for_correlation
                .select_dtypes(include="number")
            )

            if numeric_returns.shape[1] >= 2:

                correlation_matrix = (
                    numeric_returns.corr()
                )

                correlation_chart = px.imshow(
                    correlation_matrix,
                    text_auto=".2f",
                    aspect="auto",
                    color_continuous_scale="RdBu_r",
                    zmin=-1,
                    zmax=1,
                    labels={
                        "x": "Instrument",
                        "y": "Instrument",
                        "color": "Correlation",
                    },
                )

                correlation_chart.update_layout(
                    height=650,
                )

                st.plotly_chart(
                    correlation_chart,
                    use_container_width=True,
                )

                st.info(
                    "Risk interpretation: high positive correlation "
                    "reduces diversification benefits. Negative or "
                    "low correlations can help stabilize portfolio "
                    "performance during market shocks."
                )

            else:

                st.warning(
                    "At least two numeric return columns are "
                    "required for the correlation heatmap."
                )

            with st.expander("View underlying performance data"):

                display_performance = performance.copy()

                display_performance["portfolio_return"] = (
                    display_performance["portfolio_return"].map(
                        lambda value: f"{value:.3%}"
                    )
                )

                display_performance["dollar_pnl"] = (
                    display_performance["dollar_pnl"].map(
                        lambda value: f"${value:,.0f}"
                    )
                )

                display_performance["portfolio_value"] = (
                    display_performance["portfolio_value"].map(
                        lambda value: f"${value:,.0f}"
                    )
                )

                display_performance["cumulative_return"] = (
                    display_performance[
                        "cumulative_return"
                    ].map(
                        lambda value: f"{value:.2%}"
                    )
                )

                st.dataframe(
                    display_performance.tail(100),
                    use_container_width=True,
                    hide_index=True,
                )

# ============================================================
# TAB 2: VAR AND EXPECTED SHORTFALL
# ============================================================

with risk_tab:

    st.header("Value at Risk and Expected Shortfall")

    st.markdown(
        """
        **Value at Risk (VaR)** estimates the loss threshold that
        should not be exceeded at a selected confidence level over
        one trading day.

        **Expected Shortfall (ES)** estimates the average loss on
        days when the VaR threshold is exceeded. ES therefore provides
        information about the severity of tail losses.
        """
    )

    if var_es is not None and not var_es.empty:

        st.subheader("Current VaR and ES Estimates")

        st.dataframe(
            var_es,
            use_container_width=True,
            hide_index=True,
        )

    else:

        st.warning(
            "Current VaR and ES results are unavailable. "
            "Run 02_var_models.py first."
        )

    st.subheader("Model Comparisons")

    chart1, chart2 = st.columns(2)

    with chart1:

        display_saved_chart(
            "var_model_comparison.png",
            "Current VaR estimates across risk models",
        )

    with chart2:

        display_saved_chart(
            "es_model_comparison.png",
            "Current Expected Shortfall estimates across risk models",
        )

    st.subheader("Rolling Risk Estimates")

    st.write(
        "Rolling VaR shows how estimated portfolio risk changes "
        "as recent market conditions enter the estimation window."
    )

    display_saved_chart(
        "rolling_var_comparison.png",
        "Rolling one-day VaR comparison",
    )

    with st.expander(
        "View Monte Carlo profit-and-loss distribution"
    ):

        display_saved_chart(
            "monte_carlo_pnl_distribution.png",
            "Simulated one-day portfolio profit-and-loss distribution",
        )

    with st.expander(
        "View rolling EWMA volatility"
    ):

        display_saved_chart(
            "rolling_ewma_volatility.png",
            "EWMA portfolio volatility",
        )

    st.info(
        "Interpretation: a larger VaR or ES value indicates greater "
        "estimated portfolio downside risk. ES should normally be "
        "larger than VaR at the same confidence level."
    )

# ============================================================
# TAB 3: BACKTESTING
# ============================================================

with backtest_tab:

    st.header("VaR Backtesting")

    st.markdown(
        """
        Backtesting compares the estimated VaR threshold with the
        portfolio's realized daily profit and loss.

        A **VaR exception** occurs when the realized portfolio loss
        is larger than the estimated VaR loss threshold.
        """
    )

    st.subheader("Realized P&L versus VaR")

    display_saved_chart(
        "var_backtesting.png",
        "Realized portfolio P&L and estimated VaR thresholds",
    )

    st.subheader("VaR Exceptions")

    chart1, chart2 = st.columns(2)

    with chart1:

        display_saved_chart(
            "breach_timeline.png",
            "Timing of VaR exceptions",
        )

    with chart2:

        display_saved_chart(
            "exception_rates.png",
            "Observed exception rates by model",
        )

    st.subheader("Backtesting Results")

    result_tab, test_tab, diagnostic_tab = st.tabs(
        [
            "Daily Results",
            "Statistical Tests",
            "Breach Diagnostics",
        ]
    )

    with result_tab:

        if backtesting is not None and not backtesting.empty:

            st.dataframe(
                backtesting,
                use_container_width=True,
                hide_index=True,
            )

        else:

            st.warning(
                "Backtesting observations are unavailable."
            )

    with test_tab:

        st.markdown(
            """
            The **Kupiec test** evaluates whether the overall number
            of exceptions is consistent with the selected confidence
            level.

            The **Christoffersen test** evaluates whether exceptions
            occur independently rather than clustering over time.

            At a 5% significance level, a p-value below 0.05 indicates
            rejection of the tested model assumption.
            """
        )

        if (
            statistical_tests is not None
            and not statistical_tests.empty
        ):

            st.dataframe(
                statistical_tests,
                use_container_width=True,
                hide_index=True,
            )

        else:

            st.warning(
                "Statistical test results are unavailable."
            )

    with diagnostic_tab:

        if (
            breach_diagnostics is not None
            and not breach_diagnostics.empty
        ):

            st.dataframe(
                breach_diagnostics,
                use_container_width=True,
                hide_index=True,
            )

        if (
            diagnostic_summary is not None
            and not diagnostic_summary.empty
        ):

            st.subheader("Diagnostic Summary")

            st.dataframe(
                diagnostic_summary,
                use_container_width=True,
                hide_index=True,
            )


# ============================================================
# TAB 4: STRESS TESTING
# ============================================================

with stress_tab:

    st.header("Portfolio Stress Testing")

    st.markdown(
        """
        Stress testing measures potential portfolio losses under
        severe historical and hypothetical market conditions.

        Unlike VaR, stress testing does not rely on normal market
        conditions and can reveal vulnerabilities associated with
        extreme but plausible scenarios.
        """
    )

    if (
        stress_summary is not None
        and not stress_summary.empty
    ):

        st.subheader("Stress Scenario Comparison")

        st.dataframe(
            stress_summary,
            use_container_width=True,
            hide_index=True,
        )

    else:

        st.warning(
            "Stress scenario results are unavailable. "
            "Run 04_stress_testing.py first."
        )

    st.subheader("Loss Contribution by Instrument")

    display_saved_chart(
        "asset_loss_contribution.png",
        "Instrument contributions to stress losses",
    )

    with st.expander(
        "View scenario loss-contribution table",
        expanded=True,
    ):

        if (
            stress_contributions is not None
            and not stress_contributions.empty
        ):

            st.dataframe(
                stress_contributions,
                use_container_width=True,
                hide_index=True,
            )

    st.subheader("Portfolio Risk Concentrations")

    chart1, chart2 = st.columns(2)

    with chart1:

        display_saved_chart(
            "volatility_contribution.png",
            "Instrument contribution to portfolio volatility",
        )

    with chart2:

        display_saved_chart(
            "asset_loss_contribution.png",
            "Instrument contribution during the worst loss day",
        )

    with st.expander(
        "View risk-contribution analysis"
    ):

        if (
            risk_contributions is not None
            and not risk_contributions.empty
        ):

            st.dataframe(
                risk_contributions,
                use_container_width=True,
                hide_index=True,
            )

    with st.expander(
        "View asset-class concentration"
    ):

        if (
            asset_class_concentration is not None
            and not asset_class_concentration.empty
        ):

            st.dataframe(
                asset_class_concentration,
                use_container_width=True,
                hide_index=True,
            )

    st.subheader("Risk Management Interpretation")

    st.info(
        "Identify the instruments and asset classes responsible for "
        "the largest stress losses. Potential remediation includes "
        "reducing concentrated exposures, increasing allocations to "
        "low-correlation assets, applying position limits, or using "
        "appropriate hedging instruments."
    )







