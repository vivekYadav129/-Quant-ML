# QuantEdge ML - interactive dashboard (Phase 9).
#
# Run with:  streamlit run dashboard/app.py
#
# This file is only layout. Every number and every chart comes from src.dashboard,
# which imports nothing from Streamlit, so the whole page is covered by the test
# suite in tests/test_dashboard.py.

from __future__ import annotations

import sys
from pathlib import Path

# Streamlit puts dashboard/ on the path, not the project root, so the project's
# own entry points add it themselves.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src import dashboard as dash  # noqa: E402
from src.config import DEFAULT_START, RANDOM_STATE, STARTING_CAPITAL  # noqa: E402
from src.data.loader import load_market_data  # noqa: E402
from src.features import build_dataset  # noqa: E402
from src.utils.logging_config import setup_logging  # noqa: E402

PAGE_TITLE = "QuantEdge ML"
STOCK = "Stock"
START_DATE = "Start date"
END_DATE = "End date"
MODEL = "ML model"
CAPITAL = "Initial capital"

# The sidebar opens on the whole history; it has to, because the model needs
# years of data before it can predict anything, even though the charts below
# then show a shorter window.
HISTORY_YEARS = 5

# Random Forest refits twenty times over a long history and takes a few seconds.
# The walk-forward result is cached on exactly these inputs.
CACHE_TTL_SECONDS = 60 * 60

setup_logging(log_level="WARNING")


@st.cache_data(show_spinner=False, ttl=CACHE_TTL_SECONDS)
def cached_market_data(tickers: tuple[str, ...], start: str, end: str | None):
    """Load the price data, cached so switching a chart does not re-read the CSV.

    `start` is the earliest date the data may reach, which the caller sets to
    DEFAULT_START so the model always has the whole history to train on. The
    sidebar's own start date is applied later, to the charts only.

    Returns:
        A tuple of (dataframe, error message). The error is returned rather than
        raised, because a failed download should show a sentence in the page, not
        a stack trace.
    """
    try:
        data = load_market_data(list(tickers), start=start, end=end)
    except FileNotFoundError as error:
        return None, (
            "No data on disk for those dates. Widen the start date or run "
            f"scripts/download_data.py first. ({error})"
        )
    except Exception as error:  # a network or parsing failure, shown in the page
        return None, f"The price data could not be loaded: {error}"
    if data is None or data.empty:
        return None, "The price data came back empty."
    return data, None


@st.cache_data(show_spinner=False, ttl=CACHE_TTL_SECONDS)
def cached_features(data: pd.DataFrame):
    """Build the feature table once per price table.

    Returns:
        A tuple of (dataset, error message).
    """
    try:
        dataset = build_dataset(data)
    except ValueError as error:
        return None, f"The feature table could not be built: {error}"
    if dataset is None or len(dataset) < 60:
        return None, (
            "The feature table is too small to train a model. Widen the start "
            "date and try again."
        )
    return dataset, None


@st.cache_data(show_spinner=False, ttl=CACHE_TTL_SECONDS)
def cached_ml_section(
    dataset: pd.DataFrame, ticker: str, model: str, random_state: int
):
    """The ML prediction section, cached because refitting is the slow part."""
    return dash.ml_section(dataset, ticker, model, random_state)


@st.cache_data(show_spinner=False, ttl=CACHE_TTL_SECONDS)
def cached_backtest_section(
    dataset: pd.DataFrame,
    prices: pd.DataFrame,
    ticker: str,
    model: str,
    capital: float,
    random_state: int,
):
    """The backtest section, cached for the same reason."""
    return dash.backtest_section(dataset, prices, ticker, model, capital, random_state)


def read_sidebar() -> dash.DashboardInputs:
    """Draw the sidebar and return the validated choices."""
    tickers = dash.available_tickers()
    st.sidebar.title("QuantEdge ML")
    st.sidebar.caption(
        "Stock analysis for five Indian large caps, from the data already "
        "downloaded into this project."
    )

    with st.sidebar:
        st.markdown("### Settings")
        ticker = st.selectbox(STOCK, tickers)
        today = pd.Timestamp.today().normalize()
        earliest = pd.Timestamp(DEFAULT_START)

        columns = st.columns(2)
        with columns[0]:
            start = st.date_input(
                START_DATE,
                value=max(today - pd.DateOffset(years=HISTORY_YEARS), earliest),
                min_value=earliest,
                max_value=today,
            )
        with columns[1]:
            end = st.date_input(
                END_DATE, value=today, min_value=earliest, max_value=today
            )

        model = st.selectbox(
            MODEL, dash.MODEL_CHOICES, format_func=dash.MODEL_LABELS.get
        )
        capital = st.number_input(
            CAPITAL,
            min_value=1_000.0,
            max_value=100_000_000.0,
            value=float(STARTING_CAPITAL),
            step=10_000.0,
            format="%.0f",
        )

    return dash.build_inputs(
        ticker=ticker,
        start=str(start),
        end=str(end),
        model=model,
        capital=capital,
        allowed=tickers,
    )


def draw_kpi_cards(kpis: list[dash.Kpi]) -> None:
    """The six cards across the top, one per column."""
    columns = st.columns(len(kpis))
    for column, kpi in zip(columns, kpis):
        with column:
            st.metric(label=kpi.label, value=kpi.value, help=kpi.help)


def draw_section(section: dash.Section, tables_to_show: int = 2) -> None:
    """Render one section: heading, caption, charts, then its tables.

    Args:
        section: What src.dashboard.sections returned.
        tables_to_show: How many tables to show. Each one gets an expander, so
            the page stays readable when a section has several.
    """
    st.markdown(f"#### {section.title}")
    if section.caption:
        st.caption(section.caption)

    for figure in section.metrics.values():
        st.plotly_chart(figure, width="stretch")

    for figure in section.figures.values():
        st.plotly_chart(figure, width="stretch")

    for name, table in list(section.tables.items())[:tables_to_show]:
        with st.expander(name, expanded=False):
            st.dataframe(table, width="stretch")

    extra = list(section.tables)[tables_to_show:]
    if extra:
        st.caption("Also available: " + ", ".join(f"`{name}`" for name in extra) + ".")


def main() -> None:
    """Draw the whole page.

    The model and the backtest run before anything is drawn, because four of the
    six KPI cards come out of the backtest and those cards belong at the top of
    the page. Both are cached, so this costs one run per change of the sidebar.
    """
    st.set_page_config(page_title=PAGE_TITLE, page_icon="📈", layout="wide")

    inputs = read_sidebar()
    st.sidebar.markdown("---")
    st.sidebar.caption(
        "No broker is connected and no order is placed. Every figure is "
        "arithmetic on past prices."
    )

    st.title(PAGE_TITLE)
    st.markdown(
        "Market analysis, technical signals, machine learning predictions and a "
        "backtest, for one stock at a time."
    )

    tickers = (inputs.ticker,)
    # The load always starts at the project's first day. The sidebar dates decide
    # what the CHARTS show, but the model needs every earlier row it can get: the
    # walk-forward predicts from the 100th training row onward, so a later start
    # date would silently shrink the training history and could leave nothing
    # left to predict at all.
    with st.spinner("Loading price data..."):
        data, data_error = cached_market_data(tickers, DEFAULT_START, inputs.end)

    if data_error is not None:
        st.error(data_error)
        return

    prices = dash.filter_by_date(data, inputs.start, inputs.end, inputs.ticker)

    if len(prices) < dash.MINIMUM_DAYS:
        st.warning(
            f"{inputs.ticker} has only {len(prices)} trading day(s) between "
            f"{inputs.start} and {inputs.end}. Widen the date range to at least "
            f"{dash.MINIMUM_DAYS} days."
        )
        return

    # The feature table is built from the full history, not the filtered chart
    # window, so the model always trains on as much past as there is.
    with st.spinner("Building features..."):
        dataset, feature_error = cached_features(data)

    st.caption(
        f"Showing **{inputs.ticker}** from **{inputs.start}** to **{inputs.end}**, "
        f"{len(prices):,} trading days, model **{inputs.model_label}**, "
        f"starting capital **Rs {inputs.capital:,.0f}**."
    )

    # --- Everything the KPI cards need, computed before the cards are drawn ---
    ticker_dataset = None
    ml_section_result = None
    ml_numbers: dict = {}
    backtest_section_result = None
    backtest_report: dict = {}

    if dataset is not None:
        ticker_dataset = dataset[dataset["Ticker"] == inputs.ticker]
        with st.spinner(
            "Training the model and running the backtest. Both refit repeatedly."
        ):
            ml_section_result, ml_numbers = cached_ml_section(
                ticker_dataset, inputs.ticker, inputs.model, RANDOM_STATE
            )
            backtest_section_result, backtest_report = cached_backtest_section(
                ticker_dataset,
                data,
                inputs.ticker,
                inputs.model,
                inputs.capital,
                RANDOM_STATE,
            )

    summary: dict = {}
    if backtest_report:
        summary = backtest_report["ml"][inputs.ticker]["summary"]
    accuracy = ml_numbers.get("accuracy_pct")

    st.subheader("At a glance")
    kpis = dash.build_kpis(
        prices, summary=summary, accuracy_pct=accuracy, capital=inputs.capital
    )
    notice = dash.fallback_notice(kpis)
    if notice:
        st.warning(notice)
    draw_kpi_cards(kpis)
    if backtest_section_result is not None and backtest_section_result.caption:
        st.caption(backtest_section_result.caption)

    # --- The eight sections, in order ---
    draw_section(dash.overview_section(prices, inputs.ticker))
    draw_section(dash.price_section(prices, inputs.ticker))
    draw_section(dash.indicators_section(prices, inputs.ticker))
    draw_section(dash.quantitative_section(prices, inputs.ticker))
    draw_section(dash.statistical_section(prices, inputs.ticker))
    draw_section(dash.signals_section(prices, inputs.ticker))

    if ml_section_result is None:
        draw_section(
            dash.Section(
                key="ml",
                title="7. ML Prediction",
                caption="",
                figures={},
                tables={},
                metrics={},
            ),
            tables_to_show=0,
        )
        st.warning(feature_error or "The model could not be trained.")
    else:
        draw_section(ml_section_result)
        if accuracy is not None and accuracy == accuracy:
            st.caption(dash.accuracy_caption(accuracy))

    if backtest_section_result is None:
        draw_section(
            dash.Section(
                key="backtest",
                title="8. Backtest Results",
                caption="",
                figures={},
                tables={},
                metrics={},
            ),
            tables_to_show=0,
        )
        st.warning(
            "The backtest needs at least 100 feature rows and a usable history. "
            "Widen the start date and try again."
        )
    else:
        draw_section(backtest_section_result, tables_to_show=2)

    st.divider()
    st.caption(
        "Built on the earlier phases of this project: market data, ratios and "
        "returns, charts, statistics, technical signals, machine learning "
        "prediction and backtesting. No broker connection, no real trades."
    )


main()
