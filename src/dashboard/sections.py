"""The eight dashboard sections, as plain functions.

Nothing here imports Streamlit. Each function takes data and returns tables or
figures, so the whole dashboard can be exercised by the test suite, and
`dashboard/app.py` is left with nothing but layout and `st.*` calls.

The sections are ordered as they appear on screen. Every one of them either
returns something to draw, or a caption explaining why it cannot draw.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.analysis.performance import compute_return_metrics, daily_returns
from src.analysis.ratios import compute_ratios, ratio_target_summary
from src.analysis.signals import SignalError, generate_signals
from src.analysis.statistics import (
    ADF_SIGNIFICANCE_LEVEL,
    StatisticalError,
    adf_test,
    add_rolling_statistics,
)
from src.analysis.visualization import (
    cumulative_return_chart,
    daily_return_chart,
    ratio_distribution_chart,
    volume_chart,
)
from src.backtesting import comparison_table, run_backtests, verdict
from src.config import (
    DATE_COLUMN,
    DEFAULT_TEMPLATE,
    MODEL_RANDOM_FOREST,
    PALETTE,
    RANDOM_STATE,
    TICKER_COLUMN,
)
from src.features import add_features, build_dataset
from src.models import evaluate as evaluate_module
from src.models.trainer import MODEL_LABELS, train_and_evaluate
from src.models.walk_forward import accuracy_of, create_model, walk_forward_predictions

from . import figures as figs

__all__ = [
    "MIN_OBSERVATIONS_FOR_ADF",
    "Section",
    "backtest_section",
    "indicators_section",
    "ml_section",
    "overview_section",
    "price_section",
    "quantitative_section",
    "signals_section",
    "statistical_section",
]

# Fewer daily returns than this and an ADF test says nothing useful.
MIN_OBSERVATIONS_FOR_ADF = 30


@dataclass
class Section:
    """One section's result: tables, figures and the caption under the heading.

    Attributes:
        key: Stable identifier, used in tests.
        title: The heading shown on screen.
        caption: A sentence explaining what is on screen, or why nothing is.
        tables: Named DataFrames for st.dataframe.
        figures: Named Plotly figures for st.plotly_chart.
        metrics: Named figures that deserve the wider layout, such as the equity
            curve and the drawdown.
    """

    key: str
    title: str
    caption: str = ""
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    figures: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def is_empty(self) -> bool:
        """True when there is nothing at all to draw."""
        return not self.tables and not self.figures and not self.metrics


def _for_ticker(frame: pd.DataFrame | None, ticker: str) -> pd.DataFrame:
    """One ticker's rows, or the whole frame when it has no ticker column."""
    if frame is None:
        return pd.DataFrame()
    if TICKER_COLUMN in frame.columns:
        return frame[frame[TICKER_COLUMN] == ticker]
    return frame


# ---------------------------------------------------------------------------
# 1. Market Overview
# ---------------------------------------------------------------------------


def overview_section(prices: pd.DataFrame, ticker: str) -> Section:
    """Key figures for the selected range, plus the daily and cumulative return."""
    section = Section(key="overview", title="1. Market Overview")

    if prices is None or len(prices) < 2:
        section.caption = "Not enough price data for this date range."
        return section

    try:
        metrics = compute_return_metrics(prices)
    except ValueError as error:
        section.caption = f"These figures need more data: {error}"
        return section

    section.caption = (
        f"{ticker} over {metrics['Trading_Days']:,} trading days, "
        f"{pd.Timestamp(metrics['Start_Date']).date()} to "
        f"{pd.Timestamp(metrics['End_Date']).date()}."
    )
    section.tables["Return metrics"] = _metrics_table(metrics)
    section.figures["Cumulative return"] = cumulative_return_chart(
        prices, ticker=ticker, height=340
    )
    section.figures["Daily return"] = daily_return_chart(
        prices, ticker=ticker, height=320
    )
    return section


def _metrics_table(metrics: dict) -> pd.DataFrame:
    """The performance dict as a two-column table."""
    rows = [
        {"Metric": _pretty(key), "Value": _pretty_value(key, value)}
        for key, value in metrics.items()
    ]
    return pd.DataFrame(rows, columns=["Metric", "Value"])


def _pretty(key: str) -> str:
    """`Positive_Days` reads better as `Positive Days`."""
    return key.replace("_", " ").replace("%", " %").strip().title()


def _pretty_value(key: str, value: Any) -> str:
    """Format one metric value according to what it is."""
    if isinstance(value, pd.Timestamp):
        return value.date().isoformat()
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return "n/a"
        if "%" in key:
            return f"{float(value):,.2f}%"
        return f"{float(value):,.2f}"
    return str(value)


# ---------------------------------------------------------------------------
# 2. Price Chart
# ---------------------------------------------------------------------------


def price_section(prices: pd.DataFrame, ticker: str, ma_window: int = 20) -> Section:
    """Candlestick chart with a moving average, and the volume underneath."""
    section = Section(key="price", title="2. Price Chart")
    if prices is None or prices.empty:
        section.caption = "No price data for this date range."
        return section

    section.caption = (
        f"Candlesticks for {ticker}. The line is the {ma_window}-day moving average."
    )
    section.figures["Candlestick"] = figs.price_candlestick(
        prices, ticker=ticker, ma_window=ma_window
    )
    if "Volume" in prices.columns:
        section.figures["Volume"] = volume_chart(prices, ticker=ticker, height=260)
    return section


# ---------------------------------------------------------------------------
# 3. Technical Indicators
# ---------------------------------------------------------------------------


def indicators_section(prices: pd.DataFrame, ticker: str) -> Section:
    """Moving averages and RSI, from the same features the model is trained on."""
    section = Section(key="indicators", title="3. Technical Indicators")
    if prices is None or len(prices) < 5:
        section.caption = "Need at least 5 trading days for technical indicators."
        return section

    try:
        featured = add_features(prices)
    except ValueError as error:
        section.caption = (
            "Technical indicators need Open, High, Low, Close and Volume: " f"{error}"
        )
        return section

    section.caption = (
        "Moving averages over the close, and the Relative Strength Index. These "
        "are three of the twelve features the model is trained on."
    )
    section.figures["Moving averages"] = figs.moving_average_chart(
        featured, windows=(5, 20, 50), ticker=ticker
    )
    section.figures["RSI"] = figs.rsi_chart(featured, ticker=ticker, height=320)
    section.tables["Latest indicators"] = _latest_row(
        featured,
        [
            DATE_COLUMN,
            "Close",
            "MA_5",
            "MA_20",
            "MA_50",
            "RSI_14",
            "Volume_Change_%",
        ],
    )
    return section


def _latest_row(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """The most recent row, keeping only the columns that exist."""
    usable = [name for name in columns if name in frame.columns]
    if not usable or frame.empty:
        return pd.DataFrame(columns=usable)
    ordered = frame.sort_values(DATE_COLUMN)
    return ordered[usable].tail(1).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 4. Quantitative Analysis
# ---------------------------------------------------------------------------


def quantitative_section(prices: pd.DataFrame, ticker: str, bins: int = 20) -> Section:
    """OHLC ratio distributions and how often each ratio sits near its target."""
    section = Section(key="quantitative", title="4. Quantitative Analysis")
    if prices is None or len(prices) < 5:
        section.caption = "Need at least 5 trading days for ratio analysis."
        return section

    try:
        ratios = compute_ratios(prices)
        targets = ratio_target_summary(ratios)
    except ValueError as error:
        section.caption = f"Ratio analysis could not run: {error}"
        return section

    section.caption = (
        "How often each price ratio sits within 5% of its target of 1.0, and how "
        "the ratio is distributed."
    )
    section.tables["Ratio targets"] = targets
    section.figures["Ratio distributions"] = ratio_distribution_chart(
        ratios, ticker=ticker, bins=bins, height=380
    )
    return section


# ---------------------------------------------------------------------------
# 5. Statistical Analysis
# ---------------------------------------------------------------------------


def statistical_section(prices: pd.DataFrame, ticker: str, window: int = 20) -> Section:
    """Rolling mean, rolling deviation, Z-score, and an ADF stationarity test.

    The ADF test runs on the daily returns rather than on a price ratio, because
    a price series is almost never stationary, so that result would tell the
    reader nothing. Returns being well behaved is the question worth asking, and
    it needs only the one stock the sidebar selected.
    """
    section = Section(key="statistical", title="5. Statistical Analysis")
    if prices is None or len(prices) < window + 2:
        section.caption = (
            f"Need more than {window + 2} trading days for rolling statistics."
        )
        return section

    try:
        rolling = add_rolling_statistics(prices, window=window, column="Close")
    except ValueError as error:
        section.caption = f"Rolling statistics could not run: {error}"
        return section

    section.caption = (
        f"Rolling mean, rolling standard deviation and Z-score over {window} "
        "days, with a stationarity test on the daily returns."
    )
    section.figures["Rolling mean and deviation"] = _rolling_chart(
        rolling, ticker, window
    )

    z_column = "Rolling_Z_Score_Close"
    if z_column in rolling.columns:
        section.figures["Rolling Z-score"] = _zscore_chart(
            rolling[z_column], ticker, window
        )

    section.tables["ADF test on daily returns"] = _adf_table(prices, ticker)
    return section


def _rolling_chart(frame: pd.DataFrame, ticker: str, window: int) -> go.Figure:
    """Close against its rolling mean, with the rolling deviation on a right axis."""
    ordered = frame.sort_values(DATE_COLUMN).reset_index(drop=True)
    mean_column = "Rolling_Mean_Close"
    std_column = "Rolling_Std_Close"

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=ordered[DATE_COLUMN],
            y=ordered["Close"].astype(float),
            name="Close",
            mode="lines",
            line={"color": PALETTE[0], "width": 1.5},
            hovertemplate="%{x|%Y-%m-%d}<br>Close %{y:,.2f}<extra></extra>",
        )
    )
    if mean_column in ordered.columns:
        figure.add_trace(
            go.Scatter(
                x=ordered[DATE_COLUMN],
                y=ordered[mean_column].astype(float),
                name=f"Rolling mean ({window})",
                mode="lines",
                line={"color": PALETTE[1], "width": 2},
                hovertemplate="%{x|%Y-%m-%d}<br>Mean %{y:,.2f}<extra></extra>",
            )
        )
    if std_column in ordered.columns:
        figure.add_trace(
            go.Scatter(
                x=ordered[DATE_COLUMN],
                y=ordered[std_column].astype(float),
                name=f"Rolling std ({window})",
                mode="lines",
                yaxis="y2",
                line={"color": PALETTE[2], "width": 1.5, "dash": "dot"},
                hovertemplate="%{x|%Y-%m-%d}<br>Std %{y:,.2f}<extra></extra>",
            )
        )
        figure.update_yaxes(title="Std", overlaying="y", side="right", showgrid=False)

    figure.update_yaxes(title="Close")
    return figs.apply_style(
        figure,
        f"Rolling statistics ({window} days) - {ticker}",
        400,
        DEFAULT_TEMPLATE,
    )


def _zscore_chart(z_scores: pd.Series, ticker: str, window: int) -> go.Figure:
    """The rolling Z-score with the plus and minus two guide lines."""
    ordered = z_scores.sort_index()
    figure = go.Figure(
        go.Scatter(
            x=ordered.index,
            y=ordered.astype(float),
            name="Z-score",
            mode="lines",
            line={"color": PALETTE[0], "width": 1.5},
            hovertemplate="%{x|%Y-%m-%d}<br>Z %{y:.2f}<extra></extra>",
        )
    )
    for level in (2.0, -2.0):
        figure.add_hline(y=level, line={"color": PALETTE[1], "dash": "dot", "width": 1})
    figure.update_yaxes(title="Z-score")
    return figs.apply_style(
        figure,
        f"Rolling Z-score ({window} days) - {ticker}",
        320,
        DEFAULT_TEMPLATE,
        show_legend=False,
    )


def _adf_table(prices: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Run the ADF test on daily returns and report it as a small table."""
    columns = ["Test", "Value"]
    returns = daily_returns(prices).dropna()

    if len(returns) < MIN_OBSERVATIONS_FOR_ADF:
        return pd.DataFrame(
            [
                ["Observations used", f"{len(returns):,} (too few for a test)"],
                ["Result", f"Need at least {MIN_OBSERVATIONS_FOR_ADF} daily returns."],
            ],
            columns=columns,
        )

    try:
        result = adf_test(
            returns,
            significance_level=ADF_SIGNIFICANCE_LEVEL,
            label=ticker,
        )
    except (StatisticalError, ValueError) as error:
        return pd.DataFrame([["Result", str(error)]], columns=columns)

    rows = [
        ["Observations used", f"{len(returns):,}"],
        ["ADF statistic", f"{result.adf_statistic:,.4f}"],
        ["p-value", f"{result.p_value:.4f}"],
        ["Significance level", f"{result.significance_level:.2f}"],
        ["Stationary", "yes" if result.is_stationary else "no"],
        ["Interpretation", _stationary_sentence(result.is_stationary)],
    ]
    return pd.DataFrame(rows, columns=columns)


def _stationary_sentence(is_stationary: bool) -> str:
    """Say what the stationarity verdict means in plain words."""
    if is_stationary:
        return (
            "Daily returns behave like a random walk step, so a signal built on "
            "them is hard to beat by luck alone."
        )
    return (
        "Daily returns still show structure, which is the case where a model can "
        "find something to learn."
    )


# ---------------------------------------------------------------------------
# 6. Trading Signals
# ---------------------------------------------------------------------------


def signals_section(prices: pd.DataFrame, ticker: str) -> Section:
    """Phase 6 crossover and Z-score signals, drawn on the price."""
    section = Section(key="signals", title="6. Trading Signals")
    if prices is None or len(prices) < 5:
        section.caption = "Need at least 5 trading days for signals."
        return section

    try:
        generated = generate_signals(prices)
    except (ValueError, SignalError) as error:
        section.caption = f"Signals could not be generated: {error}"
        return section

    combined = generated.get("combined")
    crossovers = generated.get("crossovers")
    zscore = generated.get("zscore")

    section.caption = _signals_caption(crossovers, zscore)
    section.figures["Signals"] = figs.signals_chart(prices, combined, ticker=ticker)
    if combined is not None and not combined.empty:
        section.tables["All signals"] = combined
        section.tables["Counts"] = figs.signal_counts_table(combined)
    if crossovers is not None and not crossovers.empty:
        section.tables["Crossovers"] = crossovers
    return section


def _signals_caption(
    crossovers: pd.DataFrame | None, zscore: pd.DataFrame | None
) -> str:
    """Describe how many of each signal fired."""
    golden = _count_signal(crossovers, "Golden Cross")
    death = _count_signal(crossovers, "Death Cross")
    buys = _count_signal(zscore, "BUY")
    sells = _count_signal(zscore, "SELL")

    parts = []
    if golden or death:
        parts.append(f"{golden} golden cross, {death} death cross")
    if buys or sells:
        parts.append(f"{buys} Z-score buy days, {sells} Z-score sell days")
    if not parts:
        return "No signal fired in this date range. Widen it to see more."
    return "Signals fired: " + ", and ".join(parts) + "."


def _count_signal(frame: pd.DataFrame | None, value: str) -> int:
    """How many rows of `frame` hold `value` in the Event or Signal column."""
    if frame is None or frame.empty:
        return 0
    for column in ("Event", "Signal"):
        if column in frame.columns:
            return int((frame[column].astype(str) == value).sum())
    return 0


# ---------------------------------------------------------------------------
# 7. ML Prediction
# ---------------------------------------------------------------------------


def ml_section(
    dataset: pd.DataFrame,
    ticker: str,
    model_name: str = MODEL_RANDOM_FOREST,
    random_state: int = RANDOM_STATE,
) -> tuple[Section, dict]:
    """Walk-forward predictions and accuracy for one stock, plus a hold-out score.

    Two numbers are produced on purpose. The walk-forward accuracy is the honest
    one: the model is retrained on an expanding window and never sees the day it
    predicts. The single chronological hold-out score is what the Phase 7 script
    reports, and is easier to compare against its table of metrics.

    Returns:
        The section, and a dict of raw numbers for the KPI cards.
    """
    section = Section(key="ml", title="7. ML Prediction")
    numbers: dict[str, Any] = {
        "accuracy_pct": float("nan"),
        "holdout_accuracy_pct": float("nan"),
        "importance": pd.DataFrame(),
    }

    if dataset is None or len(dataset) < 60:
        section.caption = "Need more history before a model can be trained."
        return section, numbers

    try:
        predictions = _walk_forward_for(dataset, ticker, model_name, random_state)
    except ValueError as error:
        section.caption = f"The model could not be run: {error}"
        return section, numbers

    if predictions is None or predictions.empty:
        section.caption = "The model produced no predictions for this range."
        return section, numbers

    accuracy = accuracy_of(predictions)
    numbers["accuracy_pct"] = accuracy
    section.caption = (
        f"Walk-forward accuracy {accuracy:.1f}%. The model was trained only on "
        "days before the day it predicted; the Trained_Through column in the "
        "table below shows that date for every row."
    )
    section.figures["Position over time"] = figs.prediction_chart(
        predictions, ticker=ticker
    )
    section.figures["Accuracy"] = figs.accuracy_chart(predictions, ticker=ticker)
    section.tables["Predictions"] = predictions

    holdout = _holdout_score(dataset, model_name, random_state)
    if "error" in holdout:
        section.tables["Hold-out metrics"] = pd.DataFrame(
            [["Hold-out", holdout["error"]]], columns=["Test", "Value"]
        )
    else:
        numbers["holdout_accuracy_pct"] = holdout["metrics"]["Accuracy"] * 100
        numbers["importance"] = holdout["importance"]
        section.tables["Hold-out metrics"] = _holdout_table(holdout["metrics"])
        if holdout["importance"] is not None and not holdout["importance"].empty:
            section.figures["Feature importance"] = figs.feature_importance_chart(
                holdout["importance"]
            )
    return section, numbers


def _walk_forward_for(
    dataset: pd.DataFrame,
    ticker: str,
    model_name: str,
    random_state: int,
) -> pd.DataFrame:
    """Walk-forward predictions for one ticker, on its own history only."""
    single = _for_ticker(dataset, ticker)
    if single.empty:
        raise ValueError(f"No feature rows for {ticker}.")

    model = create_model(model_name, random_state=random_state)
    return walk_forward_predictions(single, model=model, random_state=random_state)


def _holdout_score(dataset: pd.DataFrame, model_name: str, random_state: int) -> dict:
    """Train once on the older rows and score the newest 20%.

    Reuses train_and_evaluate so the dashboard and the Phase 7 script score the
    model in exactly the same way.
    """
    if len(dataset) < 80:
        return {"error": "not enough rows for a hold-out split"}

    models = {model_name: create_model(model_name, random_state=random_state)}
    results = train_and_evaluate(dataset, models=models, random_state=random_state)

    label = MODEL_LABELS[model_name]
    metrics = evaluate_module.classification_metrics(
        results["test"]["Target"], results["predictions"][label]
    )
    return {
        "metrics": metrics,
        "importance": results["feature_importance"].get(label),
    }


def _holdout_table(metrics: dict) -> pd.DataFrame:
    """Accuracy, precision, recall and F1 as a small table."""
    rows = [
        [name, f"{float(value):.4f}"]
        for name, value in metrics.items()
        if isinstance(value, (int, float, np.integer, np.floating))
        and np.isfinite(float(value))
    ]
    return pd.DataFrame(rows, columns=["Metric", "Value"])


# ---------------------------------------------------------------------------
# 8. Backtest Results
# ---------------------------------------------------------------------------


def backtest_section(
    dataset: pd.DataFrame,
    prices: pd.DataFrame,
    ticker: str,
    model_name: str = MODEL_RANDOM_FOREST,
    capital: float = 100_000.0,
    random_state: int = RANDOM_STATE,
) -> tuple[Section, dict]:
    """Run the Phase 8 backtest for one stock and lay out its results.

    Returns:
        The section, and the run_backtests() report itself, so the KPI cards can
        read the summary without running the backtest a second time.
    """
    section = Section(key="backtest", title="8. Backtest Results")
    if dataset is None or len(dataset) < 100:
        section.caption = "Need at least 100 feature rows to run a backtest."
        return section, {}

    single = _for_ticker(dataset, ticker)
    single_prices = _for_ticker(prices, ticker)

    try:
        report = run_backtests(
            single,
            single_prices,
            model=create_model(model_name, random_state=random_state),
            model_name=model_name,
            capital=capital,
            random_state=random_state,
            tickers=[ticker],
        )
    except ValueError as error:
        section.caption = f"The backtest could not run: {error}"
        return section, {}

    ml_result = report["ml"][ticker]
    benchmark = report["buy_hold"][ticker]
    section.caption = _backtest_caption(report, ticker, capital)

    section.metrics["Equity curve"] = figs.equity_curve_chart(
        ml_result["history"],
        ticker=ticker,
        compare=benchmark["history"],
    )
    section.metrics["Drawdown"] = figs.drawdown_chart(
        ml_result["history"], ticker=ticker
    )
    section.figures["Actions"] = figs.action_chart(ml_result["history"], ticker=ticker)
    section.tables["Summary"] = comparison_table(
        {"ML Strategy": ml_result["summary"], "Buy & Hold": benchmark["summary"]}
    )
    section.tables["Trades"] = ml_result["trades"]
    section.tables["Window"] = pd.DataFrame(
        [
            ["Trading days", f"{report['days']:,}"],
            ["Start", report["start_date"].date().isoformat()],
            ["End", report["end_date"].date().isoformat()],
            ["Direction accuracy", f"{report['accuracy_pct']:.2f}%"],
            ["Model", model_name],
            ["Starting capital", f"Rs {capital:,.0f}"],
        ],
        columns=["Item", "Value"],
    )
    return section, report


def _backtest_caption(report: dict, ticker: str, capital: float) -> str:
    """One sentence saying what was tested and what it produced."""
    try:
        sentence = verdict(
            report["ml"][ticker]["summary"], report["buy_hold"][ticker]["summary"]
        )
    except (KeyError, TypeError, ValueError):
        sentence = "The comparison could not be summarised."
    return (
        f"{report['days']:,} trading days from {report['start_date'].date()} to "
        f"{report['end_date'].date()}, starting with Rs {capital:,.0f}. {sentence}"
    )


# The dataset is built once and reused by the ML and backtest sections, so the
# builder is re-exported here for the app layer.
build_feature_dataset = build_dataset
