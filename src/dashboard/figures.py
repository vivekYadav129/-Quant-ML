"""Plotly figures for the dashboard.

`src.analysis.visualization` already draws the candlestick, volume and ratio
charts, so those are reused as they are. This module adds the figures Phase 8
introduced, plus the overlays the dashboard needs: moving averages, buy and sell
markers, prediction history, the portfolio equity curve and the drawdown.

Every function returns a `go.Figure` and never raises on empty input. An empty
chart comes back as a placeholder carrying the reason, so a thin date range
shows a sentence instead of a blank box.
"""

from __future__ import annotations

from typing import Sequence

import pandas as pd
import plotly.graph_objects as go

from src.analysis.visualization import (
    candlestick_chart,
    daily_return_chart,
    empty_figure,
    ratio_distribution_chart,
)
from src.config import (
    CHART_HEIGHT,
    DATE_COLUMN,
    DEFAULT_TEMPLATE,
    DOWN_COLOR,
    PALETTE,
    SIGNAL_BUY,
    SIGNAL_SELL,
    STRATEGY_BUY,
    STRATEGY_EXIT,
    STRATEGY_HOLD_CASH,
    STRATEGY_HOLD_LONG,
    TARGET_COLUMN,
    UP_COLOR,
)

# The one-day gap in the equity curve is worth drawing on its own row.
EQUITY_HEIGHT = CHART_HEIGHT
DRAWDOWN_HEIGHT = 220


def apply_style(
    figure: go.Figure,
    title: str,
    height: int,
    template: str,
    show_legend: bool = True,
) -> go.Figure:
    """Apply the shared layout options, matching src.analysis.visualization."""
    figure.update_layout(
        template=template,
        title=title,
        height=height,
        showlegend=show_legend,
        hovermode="x unified",
        margin={"l": 60, "r": 30, "t": 60, "b": 50},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
        },
    )
    figure.update_xaxes(title=DATE_COLUMN, rangeslider={"visible": False})
    return figure


def _ordered(df: pd.DataFrame) -> pd.DataFrame:
    """A copy sorted by date with a clean index."""
    if df is None or df.empty:
        return pd.DataFrame() if df is None else df.copy()
    return df.sort_values(DATE_COLUMN).reset_index(drop=True)


def _reason(label: str, frame: pd.DataFrame, needed: Sequence[str]) -> str:
    """Build the sentence shown in place of a chart."""
    missing = [name for name in needed if name not in frame.columns]
    if missing:
        return f"{label}: no data, missing {', '.join(missing)}."
    return f"{label}: nothing to draw for this date range."


# ---------------------------------------------------------------------------
# Price
# ---------------------------------------------------------------------------


def price_candlestick(
    prices: pd.DataFrame,
    ticker: str | None = None,
    ma_window: int | None = 20,
    height: int = CHART_HEIGHT,
    template: str = DEFAULT_TEMPLATE,
) -> go.Figure:
    """Candlestick chart with one optional moving average on top.

    Delegates to src.analysis.visualization so the dashboard and the Phase 4
    scripts draw exactly the same chart.
    """
    if prices is None or prices.empty:
        return empty_figure(
            "No price data for this date range.", height=height, template=template
        )
    return candlestick_chart(
        prices,
        ticker=ticker,
        ma_window=ma_window,
        height=height,
        template=template,
    )


def moving_average_chart(
    prices: pd.DataFrame,
    windows: Sequence[int] = (5, 20, 50),
    column: str = "Close",
    ticker: str | None = None,
    height: int = CHART_HEIGHT,
    template: str = DEFAULT_TEMPLATE,
) -> go.Figure:
    """Close price with a moving average for each window in `windows`.

    The longest window decides how many days are needed, so the chart says so
    rather than drawing a stub.
    """
    frame = _ordered(prices)
    if frame.empty or column not in frame.columns:
        return empty_figure(
            _reason("Moving averages", frame, [column]),
            height=height,
            template=template,
        )

    longest = max(int(window) for window in windows)
    if len(frame) < longest:
        return empty_figure(
            f"Moving averages: need at least {longest} trading days for MA"
            f"{longest}, but this range has {len(frame)}.",
            height=height,
            template=template,
        )

    series = frame[column].astype(float)
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=frame[DATE_COLUMN],
            y=series,
            name=f"{column}",
            mode="lines",
            line={"color": PALETTE[0], "width": 2},
            hovertemplate="%{x|%Y-%m-%d}<br>" + column + " %{y:,.2f}<extra></extra>",
        )
    )
    for index, window in enumerate(windows, start=1):
        figure.add_trace(
            go.Scatter(
                x=frame[DATE_COLUMN],
                y=series.rolling(window=int(window), min_periods=int(window)).mean(),
                name=f"MA_{int(window)}",
                mode="lines",
                line={"color": color_at(index), "width": 1.5},
                hovertemplate=(
                    "%{x|%Y-%m-%d}<br>MA_"
                    + str(int(window))
                    + " %{y:,.2f}<extra></extra>"
                ),
            )
        )

    return apply_style(
        figure,
        f"Moving averages - {ticker or column}",
        height,
        template,
    )


def color_at(index: int) -> str:
    """The palette colour for the n-th series, wrapping around."""
    return PALETTE[index % len(PALETTE)]


# ---------------------------------------------------------------------------
# Technical indicators
# ---------------------------------------------------------------------------


def rsi_chart(
    frame: pd.DataFrame,
    ticker: str | None = None,
    height: int = CHART_HEIGHT,
    template: str = DEFAULT_TEMPLATE,
) -> go.Figure:
    """RSI with the usual 30 and 70 guide lines."""
    rsi_column = next((name for name in frame.columns if name.startswith("RSI_")), None)
    if frame.empty or rsi_column is None:
        return empty_figure(
            "Relative Strength Index: no RSI column in the features.",
            height=height,
            template=template,
        )

    ordered = _ordered(frame)
    values = ordered[rsi_column].astype(float)
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=ordered[DATE_COLUMN],
            y=values,
            name=rsi_column,
            mode="lines",
            line={"color": PALETTE[0], "width": 2},
            hovertemplate="%{x|%Y-%m-%d}<br>RSI %{y:.1f}<extra></extra>",
        )
    )
    for level, colour, label in (
        (70, DOWN_COLOR, "Overbought 70"),
        (30, UP_COLOR, "Oversold 30"),
    ):
        figure.add_hline(
            y=level,
            line={"color": colour, "dash": "dot", "width": 1},
            annotation_text=label,
            annotation_position="right",
        )
    figure.update_yaxes(range=[0, 100], title=rsi_column)
    return apply_style(figure, f"RSI - {ticker or 'data'}", height, template)


# ---------------------------------------------------------------------------
# Signals
# ---------------------------------------------------------------------------


def signals_chart(
    prices: pd.DataFrame,
    signals: pd.DataFrame,
    ticker: str | None = None,
    height: int = CHART_HEIGHT,
    template: str = DEFAULT_TEMPLATE,
) -> go.Figure:
    """Close price with a marker on every BUY and SELL day.

    Args:
        prices: Market data holding the close.
        signals: A signal frame from src.analysis.signals, with Date, Signal
            and optionally Indicator_Value.
        ticker: Ticker name used in the title.
        height: Figure height in pixels.
        template: Plotly template name.
    """
    frame = _ordered(prices)
    if frame.empty or "Close" not in frame.columns:
        return empty_figure(
            "Trading signals: no price data for this date range.",
            height=height,
            template=template,
        )
    if signals is None or signals.empty:
        return empty_figure(
            "Trading signals: no signal fired in this date range. Widen the "
            "range, or loosen the thresholds.",
            height=height,
            template=template,
        )

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=frame[DATE_COLUMN],
            y=frame["Close"].astype(float),
            name="Close",
            mode="lines",
            line={"color": PALETTE[0], "width": 2},
            hovertemplate="%{x|%Y-%m-%d}<br>Close %{y:,.2f}<extra></extra>",
        )
    )

    marked = _ordered(signals)
    # Signal frames carry no price, so join the close back on by date to place
    # each marker at the price it fired on.
    closes = frame.set_index(DATE_COLUMN)["Close"].astype(float)
    marked["Close"] = marked[DATE_COLUMN].map(closes)
    marked = marked[marked["Close"].notna()]
    if marked.empty:
        return empty_figure(
            "Trading signals: the signal dates fall outside the price data.",
            height=height,
            template=template,
        )

    labels = marked["Signal"].astype(str)
    for label, colour, symbol in (
        (SIGNAL_BUY, UP_COLOR, "triangle-up"),
        (SIGNAL_SELL, DOWN_COLOR, "triangle-down"),
    ):
        subset = marked[labels == label]
        if subset.empty:
            continue
        figure.add_trace(
            go.Scatter(
                x=subset[DATE_COLUMN],
                y=subset["Close"],
                name=label,
                mode="markers",
                marker={
                    "symbol": symbol,
                    "size": 13,
                    "color": colour,
                    "line": {"color": "white", "width": 1},
                },
                text=(
                    subset["Reason"].astype(str) if "Reason" in subset.columns else None
                ),
                hovertemplate="%{x|%Y-%m-%d}<br>" + label + ": %{text}<extra></extra>",
            )
        )

    return apply_style(
        figure, f"Technical signals - {ticker or 'data'}", height, template
    )


def signal_counts_table(signals: pd.DataFrame) -> pd.DataFrame:
    """One row per signal type with its count, ready for st.dataframe."""
    if signals is None or signals.empty:
        return pd.DataFrame(columns=["Signal", "Count"])
    counts = signals["Signal"].astype(str).value_counts()
    table = counts.rename_axis("Signal").reset_index(name="Count")
    return table.sort_values("Count", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# ML predictions
# ---------------------------------------------------------------------------


def prediction_chart(
    predictions: pd.DataFrame,
    column: str = "Prediction",
    ticker: str | None = None,
    height: int = CHART_HEIGHT,
    template: str = DEFAULT_TEMPLATE,
) -> go.Figure:
    """The model's position day by day, as a filled step chart.

    The y-axis is 0 or 1 rather than a price, so the chart answers one question:
    on which days was the model long, and which days was it in cash.
    """
    if predictions is None or predictions.empty:
        return empty_figure(
            "ML predictions: the model has not been run for this selection.",
            height=height,
            template=template,
        )
    if column not in predictions.columns:
        return empty_figure(
            f"ML predictions: no '{column}' column.",
            height=height,
            template=template,
        )

    ordered = _ordered(predictions)
    values = ordered[column].astype(float)
    labels = {1.0: "Long (prediction 1)", 0.0: "Cash (prediction 0)"}

    figure = go.Figure()
    for value in (0.0, 1.0):
        figure.add_trace(
            go.Scatter(
                x=ordered[DATE_COLUMN],
                y=values.where(values == value),
                name=labels[value],
                mode="lines",
                line={"shape": "hv", "width": 0},
                fill="tozeroy",
                fillcolor=_fill_for(value),
                hovertemplate=labels[value] + "%{x|%Y-%m-%d}<extra></extra>",
            )
        )

    figure.update_yaxes(tickvals=[0, 1], ticktext=["Cash", "Long"], range=[0, 1.2])
    return apply_style(
        figure, f"ML position over time - {ticker or 'data'}", height, template
    )


def _rgba(hex_colour: str, alpha: float = 0.25) -> str:
    """Turn #RRGGBB into an rgba() string at the given transparency."""
    clean = hex_colour.lstrip("#")
    if len(clean) != 6:
        return hex_colour
    red = int(clean[0:2], 16)
    green = int(clean[2:4], 16)
    blue = int(clean[4:6], 16)
    return f"rgba({red}, {green}, {blue}, {alpha})"


def _fill_for(value: float) -> str:
    """A translucent fill for the long or cash band."""
    return _rgba(UP_COLOR if value == 1.0 else "#8C8C8C", 0.25)


def accuracy_chart(
    predictions: pd.DataFrame,
    ticker: str | None = None,
    height: int = 320,
    template: str = DEFAULT_TEMPLATE,
) -> go.Figure:
    """How often the model was right, and how the wrong calls were spread."""
    needed = [TARGET_COLUMN, "Prediction"]
    if predictions is None or predictions.empty:
        return empty_figure(
            "Model accuracy: nothing has been scored yet.",
            height=height,
            template=template,
        )
    missing = [name for name in needed if name not in predictions.columns]
    if missing:
        return empty_figure(
            f"Model accuracy: missing {', '.join(missing)}.",
            height=height,
            template=template,
        )

    ordered = _ordered(predictions)
    actual = ordered[TARGET_COLUMN].astype(float)
    guess = ordered["Prediction"].astype(float)
    correct = float((actual == guess).mean() * 100)

    pairs = (
        pd.DataFrame({"Actual": actual, "Predicted": guess})
        .groupby(["Actual", "Predicted"])
        .size()
    )

    names = {
        (0.0, 0.0): "Down called down",
        (0.0, 1.0): "Down called up",
        (1.0, 0.0): "Up called down",
        (1.0, 1.0): "Up called up",
    }
    colours = {
        "Down called down": UP_COLOR,
        "Down called up": DOWN_COLOR,
        "Up called down": DOWN_COLOR,
        "Up called up": UP_COLOR,
    }

    # The grouped Series keeps a (actual, predicted) MultiIndex, so it is read
    # before any reset_index flattens the pair apart.
    figure = go.Figure()
    for (real, predicted), days in pairs.items():
        label = names.get((float(real), float(predicted)), f"{real} -> {predicted}")
        figure.add_trace(
            go.Bar(
                x=[label],
                y=[int(days)],
                name=label,
                marker_color=colours.get(label, PALETTE[0]),
                hovertemplate=label + "<br>%{y} day(s)<extra></extra>",
            )
        )

    figure.update_layout(barmode="group", showlegend=False)
    figure.update_yaxes(title="Trading days")
    return apply_style(
        figure,
        f"Model accuracy {correct:.1f}% - {ticker or 'data'}",
        height,
        template,
        show_legend=False,
    )


def feature_importance_chart(
    importance: pd.DataFrame,
    height: int = 380,
    template: str = DEFAULT_TEMPLATE,
) -> go.Figure:
    """Horizontal bars of feature importance, biggest at the top."""
    if importance is None or importance.empty:
        return empty_figure(
            "No feature importance to show.", height=height, template=template
        )
    table = importance.sort_values("Importance")
    figure = go.Figure(
        go.Bar(
            x=table["Importance"],
            y=table["Feature"],
            orientation="h",
            marker_color=PALETTE[0],
            hovertemplate="%{y}<br>Importance %{x:.4f}<extra></extra>",
        )
    )
    figure.update_xaxes(title="Importance")
    figure.update_layout(showlegend=False)
    return apply_style(
        figure, "Feature importance", height, template, show_legend=False
    )


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------


def equity_curve_chart(
    history: pd.DataFrame,
    ticker: str | None = None,
    height: int = EQUITY_HEIGHT,
    template: str = DEFAULT_TEMPLATE,
    compare: pd.DataFrame | None = None,
) -> go.Figure:
    """Portfolio value day by day, with the starting capital as a flat line.

    Args:
        history: The ML strategy history from src.backtesting, holding
            Portfolio_Value.
        ticker: Ticker name used in the title.
        height: Figure height in pixels.
        template: Plotly template name.
        compare: Optional Buy & Hold history with the same columns, drawn as a
            second line so the two can be compared on one axis.
    """
    needed = ["Portfolio_Value"]
    if history is None or history.empty:
        return empty_figure(
            "Equity curve: the backtest has not run yet.",
            height=height,
            template=template,
        )
    missing = [name for name in needed if name not in history.columns]
    if missing:
        return empty_figure(
            f"Equity curve: missing {', '.join(missing)}.",
            height=height,
            template=template,
        )

    ordered = _ordered(history)
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=ordered[DATE_COLUMN],
            y=ordered["Portfolio_Value"].astype(float),
            name="ML Strategy",
            mode="lines",
            line={"color": PALETTE[0], "width": 2},
            hovertemplate="%{x|%Y-%m-%d}<br>Value %{y:,.0f}<extra></extra>",
        )
    )

    if compare is not None and not compare.empty and "Portfolio_Value" in compare:
        other = _ordered(compare)
        figure.add_trace(
            go.Scatter(
                x=other[DATE_COLUMN],
                y=other["Portfolio_Value"].astype(float),
                name="Buy & Hold",
                mode="lines",
                line={"color": PALETTE[1], "width": 2, "dash": "dash"},
                hovertemplate="%{x|%Y-%m-%d}<br>Value %{y:,.0f}<extra></extra>",
            )
        )

    starting = ordered["Portfolio_Value"].iloc[0]
    figure.add_hline(
        y=float(starting),
        line={"color": "#8C8C8C", "dash": "dot", "width": 1},
        annotation_text=f"Start {float(starting):,.0f}",
        annotation_position="right",
    )
    figure.update_yaxes(title="Portfolio value (INR)", tickformat=",.0f")
    return apply_style(
        figure, f"Portfolio equity curve - {ticker or 'data'}", height, template
    )


def drawdown_chart(
    history: pd.DataFrame,
    ticker: str | None = None,
    height: int = DRAWDOWN_HEIGHT,
    template: str = DEFAULT_TEMPLATE,
) -> go.Figure:
    """Drawdown below the running peak, as a filled red area."""
    if history is None or history.empty or "Drawdown_%" not in history.columns:
        return empty_figure(
            "Drawdown: the backtest has not run yet.", height=height, template=template
        )

    ordered = _ordered(history)
    values = ordered["Drawdown_%"].astype(float)
    worst = float(values.min()) if values.notna().any() else float("nan")

    figure = go.Figure(
        go.Scatter(
            x=ordered[DATE_COLUMN],
            y=values,
            name="Drawdown",
            mode="lines",
            line={"color": DOWN_COLOR, "width": 1.5},
            fill="tozeroy",
            fillcolor=_rgba(DOWN_COLOR, 0.3),
            hovertemplate="%{x|%Y-%m-%d}<br>Drawdown %{y:.2f}%<extra></extra>",
        )
    )
    title = f"Drawdown - {ticker or 'data'}"
    if worst == worst:
        title = f"{title} (worst {worst:.2f}%)"
    figure.update_yaxes(title="Drawdown %", ticksuffix="%")
    return apply_style(figure, title, height, template, show_legend=False)


def action_chart(
    history: pd.DataFrame,
    ticker: str | None = None,
    height: int = 240,
    template: str = DEFAULT_TEMPLATE,
) -> go.Figure:
    """Which action the strategy took each day: buy, hold, exit or cash."""
    needed = ["Action", "Position"]
    if history is None or history.empty:
        return empty_figure(
            "Strategy actions: the backtest has not run yet.",
            height=height,
            template=template,
        )
    missing = [name for name in needed if name not in history.columns]
    if missing:
        return empty_figure(
            f"Strategy actions: missing {', '.join(missing)}.",
            height=height,
            template=template,
        )

    ordered = _ordered(history)
    colours = {
        STRATEGY_BUY: UP_COLOR,
        STRATEGY_EXIT: DOWN_COLOR,
        STRATEGY_HOLD_LONG: PALETTE[0],
        STRATEGY_HOLD_CASH: "#8C8C8C",
    }

    figure = go.Figure()
    for action, colour in colours.items():
        subset = ordered[ordered["Action"].astype(str) == action]
        if subset.empty:
            continue
        figure.add_trace(
            go.Scatter(
                x=subset[DATE_COLUMN],
                y=subset["Position"].astype(float),
                name=action,
                mode="markers",
                marker={"size": 6, "color": colour, "symbol": "circle"},
                hovertemplate="%{x|%Y-%m-%d}<br>" + action + "<extra></extra>",
            )
        )
    figure.update_yaxes(tickvals=[0, 1], ticktext=["Cash", "Long"], range=[-0.3, 1.3])
    return apply_style(
        figure, f"Strategy actions - {ticker or 'data'}", height, template
    )


# ---------------------------------------------------------------------------
# Re-exports
# ---------------------------------------------------------------------------

__all__ = [
    "DRAWDOWN_HEIGHT",
    "EQUITY_HEIGHT",
    "action_chart",
    "accuracy_chart",
    "apply_style",
    "color_at",
    "daily_return_chart",
    "drawdown_chart",
    "equity_curve_chart",
    "feature_importance_chart",
    "moving_average_chart",
    "prediction_chart",
    "price_candlestick",
    "ratio_distribution_chart",
    "rsi_chart",
    "signal_counts_table",
    "signals_chart",
]
