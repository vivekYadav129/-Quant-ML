"""Interactive Plotly charts for the market data.

Every function takes a DataFrame plus a few options and returns a
`plotly.graph_objects.Figure`, which is exactly what Streamlit expects:

    import streamlit as st
    from src.analysis.visualization import candlestick_chart

    st.plotly_chart(candlestick_chart(df, ticker="TCS.NS"), use_container_width=True)

The DataFrame is the one produced by Phase 2 (Date, Open, High, Low, Close,
Volume, Ticker). Return and ratio columns are calculated on the fly when they
are missing, so a freshly downloaded CSV works as well.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.analysis.performance import add_returns
from src.analysis.ratios import compute_ratios, resolve_targets
from src.config import (
    CHART_HEIGHT,
    CUMULATIVE_RETURN_COLUMN,
    DAILY_RETURN_COLUMN,
    DATE_COLUMN,
    DEFAULT_MA_WINDOW,
    DEFAULT_RATIO_TOLERANCE,
    DEFAULT_ROLLING_WINDOW,
    DEFAULT_TEMPLATE,
    DOWN_COLOR,
    PALETTE,
    RATIO_DEFINITIONS,
    RATIO_HISTOGRAM_BINS,
    TICKER_COLUMN,
    UP_COLOR,
)
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

TITLE_SUFFIX = "QuantEdge ML"

# The four price columns needed by the candlestick and ratio charts.
OHLC_COLUMNS = ["Open", "High", "Low", "Close"]


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def empty_figure(
    message: str, height: int = CHART_HEIGHT, template: str = DEFAULT_TEMPLATE
) -> go.Figure:
    """Return an empty figure that shows a message instead of data."""
    figure = go.Figure()
    figure.update_layout(
        template=template,
        height=height,
        title=message,
        xaxis={"visible": False},
        yaxis={"visible": False},
    )
    figure.add_annotation(
        text=message, showarrow=False, xref="paper", yref="paper", x=0.5, y=0.5
    )
    return figure


def color_for(index: int) -> str:
    """Return the palette colour of the n-th ticker."""
    return PALETTE[index % len(PALETTE)]


def _require_columns(df: pd.DataFrame, columns: Sequence[str]) -> None:
    """Raise a clear error when a needed column is missing."""
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(
            f"The data is missing column(s): {', '.join(missing)}. "
            "Use src.data.loader.load_market_data() to load it."
        )


def _name_of(df: pd.DataFrame, ticker: str | None) -> str:
    """Ticker name of a frame, used inside chart titles."""
    if not df.empty and TICKER_COLUMN in df.columns:
        return str(df[TICKER_COLUMN].iloc[0])
    return ticker or ""


def _select_ticker(df: pd.DataFrame, ticker: str | None) -> pd.DataFrame:
    """Keep the rows of one ticker.

    When the frame holds several tickers and none is asked for, the first one
    is used so the chart still shows something useful.
    """
    if TICKER_COLUMN not in df.columns:
        return df.reset_index(drop=True)

    available = df[TICKER_COLUMN].astype(str).unique().tolist()
    if ticker is None:
        chosen = available[0]
        if len(available) > 1:
            logger.warning(
                "The frame holds %d tickers, showing %s only. "
                "Pass ticker= to choose one.",
                len(available),
                chosen,
            )
        ticker = chosen

    return df[df[TICKER_COLUMN].astype(str) == str(ticker)].reset_index(drop=True)


def _series_by_ticker(df: pd.DataFrame, column: str) -> dict[str, pd.Series]:
    """Split one column into one Series per ticker."""
    if TICKER_COLUMN in df.columns:
        return {
            str(ticker): group.set_index(DATE_COLUMN)[column]
            for ticker, group in df.groupby(TICKER_COLUMN)
        }
    return {"": df.set_index(DATE_COLUMN)[column]}


def _ensure_return_column(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Add the daily or cumulative return column when it is not there yet."""
    if column in df.columns:
        return df
    logger.debug("Column %s missing, calculating it.", column)
    return add_returns(df)


def _moving_average(values: pd.Series, window: int) -> pd.Series:
    """Simple moving average; the first values are missing on purpose."""
    if window < 1:
        raise ValueError("The moving average window must be at least 1.")
    return values.rolling(window=window, min_periods=window).mean()


def _up_down_colors(df: pd.DataFrame) -> list[str]:
    """Green for a day that closed up, red for a day that closed down."""
    return [
        UP_COLOR if close >= open_ else DOWN_COLOR
        for open_, close in zip(df["Open"], df["Close"])
    ]


def _finish(
    figure: go.Figure,
    title: str,
    height: int,
    template: str,
    show_legend: bool,
) -> go.Figure:
    """Apply the shared layout options."""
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


def _date_range_text(df: pd.DataFrame) -> str:
    """Readable first and last date used inside chart titles."""
    if DATE_COLUMN not in df.columns or df.empty:
        return ""
    return (
        f"({df[DATE_COLUMN].iloc[0]:%Y-%m-%d} to {df[DATE_COLUMN].iloc[-1]:%Y-%m-%d})"
    )


# ---------------------------------------------------------------------------
# 1. Candlestick chart
# ---------------------------------------------------------------------------


def candlestick_chart(
    df: pd.DataFrame,
    ticker: str | None = None,
    ma_window: int | None = None,
    title: str | None = None,
    height: int = CHART_HEIGHT,
    template: str = DEFAULT_TEMPLATE,
    show_range_slider: bool = True,
) -> go.Figure:
    """Open, high, low and close candles for one ticker.

    Args:
        df: Market data, one or many tickers.
        ticker: Which ticker to show. The first one is used when omitted.
        ma_window: Also draw a simple moving average of this many days.
        title: Chart title. Built from the ticker and date range by default.
        height: Height in pixels.
        template: Plotly layout template.
        show_range_slider: Keep the little range slider under the candles.

    Returns:
        A Plotly figure with a candlestick trace and a volume subplot.
    """
    _require_columns(df, [DATE_COLUMN, *OHLC_COLUMNS, "Volume"])
    data = _select_ticker(df, ticker)
    name = _name_of(data, ticker)
    if data.empty:
        return empty_figure(
            f"No data for {ticker or 'the selected ticker'}", height, template
        )

    figure = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.75, 0.25],
        subplot_titles=(f"{name} price", f"{name} volume"),
    )

    figure.add_trace(
        go.Candlestick(
            x=data[DATE_COLUMN],
            open=data["Open"],
            high=data["High"],
            low=data["Low"],
            close=data["Close"],
            name="OHLC",
            increasing_line_color=UP_COLOR,
            decreasing_line_color=DOWN_COLOR,
        ),
        row=1,
        col=1,
    )

    if ma_window:
        figure.add_trace(
            go.Scatter(
                x=data[DATE_COLUMN],
                y=_moving_average(data["Close"], ma_window),
                name=f"MA({ma_window})",
                mode="lines",
                line={"color": "#F2A900", "width": 1.6},
            ),
            row=1,
            col=1,
        )

    figure.add_trace(
        go.Bar(
            x=data[DATE_COLUMN],
            y=data["Volume"],
            name="Volume",
            marker_color=_up_down_colors(data),
        ),
        row=2,
        col=1,
    )

    heading = title or f"{name} candlestick chart {_date_range_text(data)}"
    _finish(figure, heading, height, template, show_legend=bool(ma_window))
    figure.update_yaxes(title_text="Price", row=1, col=1)
    figure.update_yaxes(title_text="Volume", row=2, col=1)
    figure.update_layout(xaxis_rangeslider_visible=show_range_slider)
    return figure


# ---------------------------------------------------------------------------
# 2. Closing price chart
# ---------------------------------------------------------------------------


def closing_price_chart(
    df: pd.DataFrame,
    ticker: str | None = None,
    ma_window: int | None = None,
    title: str | None = None,
    height: int = CHART_HEIGHT,
    template: str = DEFAULT_TEMPLATE,
) -> go.Figure:
    """Line chart of the closing price, optionally with a moving average.

    Args:
        df: Market data, one or many tickers.
        ticker: Which ticker to show. All tickers get a line when None and the
            frame holds several.
        ma_window: Also draw a simple moving average of this many days. It is
            only added for a single ticker.
        title: Chart title.
        height: Height in pixels.
        template: Plotly layout template.

    Returns:
        A Plotly figure with one line per ticker.
    """
    _require_columns(df, [DATE_COLUMN, "Close"])
    data = _select_ticker(df, ticker) if ticker is not None else df
    if data.empty:
        return empty_figure(
            f"No data for {ticker or 'the selected ticker'}", height, template
        )

    figure = go.Figure()
    single = len(_series_by_ticker(data, "Close")) == 1

    for index, (name, series) in enumerate(_series_by_ticker(data, "Close").items()):
        label = name or ticker or "Close"
        figure.add_trace(
            go.Scatter(
                x=series.index,
                y=series,
                name=label,
                mode="lines",
                line={"color": color_for(index), "width": 1.8},
            )
        )
        if ma_window and single:
            figure.add_trace(
                go.Scatter(
                    x=series.index,
                    y=_moving_average(series, ma_window),
                    name=f"{label} MA({ma_window})",
                    mode="lines",
                    line={"color": "#F2A900", "width": 1.4, "dash": "dot"},
                )
            )

    heading = title or f"Closing price {_date_range_text(data)}"
    _finish(figure, heading, height, template, show_legend=True)
    figure.update_yaxes(title_text="Close")
    return figure


# ---------------------------------------------------------------------------
# 3. Volume chart
# ---------------------------------------------------------------------------


def volume_chart(
    df: pd.DataFrame,
    ticker: str | None = None,
    title: str | None = None,
    height: int = CHART_HEIGHT,
    template: str = DEFAULT_TEMPLATE,
    moving_average_window: int | None = None,
) -> go.Figure:
    """Daily trading volume as bars, coloured by the direction of the day.

    Args:
        df: Market data, one or many tickers.
        ticker: Which ticker to show.
        title: Chart title.
        height: Height in pixels.
        template: Plotly layout template.
        moving_average_window: Add a dashed line with the average volume of
            this many days.

    Returns:
        A Plotly figure with a bar trace.
    """
    _require_columns(df, [DATE_COLUMN, "Open", "Close", "Volume"])
    data = _select_ticker(df, ticker)
    name = _name_of(data, ticker)
    if data.empty:
        return empty_figure(
            f"No data for {ticker or 'the selected ticker'}", height, template
        )

    figure = go.Figure()
    figure.add_trace(
        go.Bar(
            x=data[DATE_COLUMN],
            y=data["Volume"],
            name="Volume",
            marker_color=_up_down_colors(data),
            hovertemplate="%{x|%Y-%m-%d}<br>Volume %{y:,}<extra></extra>",
        )
    )

    if moving_average_window:
        figure.add_trace(
            go.Scatter(
                x=data[DATE_COLUMN],
                y=_moving_average(data["Volume"], moving_average_window),
                name=f"Volume MA({moving_average_window})",
                mode="lines",
                line={"color": "#F2A900", "width": 1.6, "dash": "dot"},
            )
        )

    heading = title or f"{name} volume {_date_range_text(data)}"
    _finish(figure, heading, height, template, show_legend=bool(moving_average_window))
    figure.update_yaxes(title_text="Volume")
    return figure


# ---------------------------------------------------------------------------
# 4. Daily return chart
# ---------------------------------------------------------------------------


def daily_return_chart(
    df: pd.DataFrame,
    ticker: str | None = None,
    title: str | None = None,
    height: int = CHART_HEIGHT,
    template: str = DEFAULT_TEMPLATE,
    show_average: bool = True,
) -> go.Figure:
    """Daily percentage returns as green and red bars.

    Args:
        df: Market data, one or many tickers.
        ticker: Which ticker to show.
        title: Chart title.
        height: Height in pixels.
        template: Plotly layout template.
        show_average: Draw a dashed line at the average daily return.

    Returns:
        A Plotly figure with a bar trace.
    """
    _require_columns(df, [DATE_COLUMN, "Open", "Close"])
    data = _select_ticker(df, ticker)
    name = _name_of(data, ticker)
    if data.empty:
        return empty_figure(
            f"No data for {ticker or 'the selected ticker'}", height, template
        )

    data = _ensure_return_column(data, DAILY_RETURN_COLUMN)
    colors = [
        UP_COLOR if value >= 0 else DOWN_COLOR
        for value in data[DAILY_RETURN_COLUMN].fillna(0)
    ]

    figure = go.Figure()
    figure.add_trace(
        go.Bar(
            x=data[DATE_COLUMN],
            y=data[DAILY_RETURN_COLUMN],
            name="Daily return",
            marker_color=colors,
            hovertemplate="%{x|%Y-%m-%d}<br>%{y:.2f}%<extra></extra>",
        )
    )

    if show_average:
        average = data[DAILY_RETURN_COLUMN].mean()
        figure.add_hline(
            y=average,
            line_dash="dot",
            line_color="#555555",
            annotation_text=f"average {average:.2f}%",
            annotation_position="top left",
        )

    heading = title or f"{name} daily return {_date_range_text(data)}"
    _finish(figure, heading, height, template, show_legend=False)
    figure.update_yaxes(title_text="Return %")
    figure.add_hline(y=0, line_width=0.8, line_color="#888888")
    return figure


# ---------------------------------------------------------------------------
# 5. Cumulative return chart
# ---------------------------------------------------------------------------


def cumulative_return_chart(
    df: pd.DataFrame,
    ticker: str | None = None,
    title: str | None = None,
    height: int = CHART_HEIGHT,
    template: str = DEFAULT_TEMPLATE,
) -> go.Figure:
    """Growth of the price compared with the first day, in percent.

    Args:
        df: Market data, one or many tickers.
        ticker: Which ticker to show. Every ticker gets a line when None and
            the frame holds several.
        title: Chart title.
        height: Height in pixels.
        template: Plotly layout template.

    Returns:
        A Plotly figure with one filled line per ticker.
    """
    _require_columns(df, [DATE_COLUMN, "Close"])
    data = _ensure_return_column(df, CUMULATIVE_RETURN_COLUMN)

    if ticker is not None:
        data = _select_ticker(data, ticker)
    if data.empty:
        return empty_figure(
            f"No data for {ticker or 'the selected ticker'}", height, template
        )

    figure = go.Figure()
    series_by_ticker = _series_by_ticker(data, CUMULATIVE_RETURN_COLUMN)
    single = len(series_by_ticker) == 1

    for index, (name, series) in enumerate(series_by_ticker.items()):
        figure.add_trace(
            go.Scatter(
                x=series.index,
                y=series,
                name=name or ticker or "Cumulative return",
                mode="lines",
                line={"color": color_for(index), "width": 1.8},
                fill="tozeroy" if single else None,
                fillcolor="rgba(76, 114, 176, 0.15)",
            )
        )

    heading = title or f"Cumulative return {_date_range_text(data)}"
    _finish(figure, heading, height, template, show_legend=True)
    figure.update_yaxes(title_text="Cumulative return %")
    figure.add_hline(y=0, line_width=0.8, line_color="#888888")
    return figure


# ---------------------------------------------------------------------------
# 6. Stock comparison chart
# ---------------------------------------------------------------------------


def stock_comparison_chart(
    df: pd.DataFrame,
    tickers: Sequence[str] | None = None,
    column: str = "Close",
    normalize: bool = True,
    title: str | None = None,
    height: int = CHART_HEIGHT,
    template: str = DEFAULT_TEMPLATE,
) -> go.Figure:
    """Compare several stocks on one axis.

    Args:
        df: Market data holding a Ticker column.
        tickers: Tickers to include. All of them when None.
        column: Column to compare, "Close" by default. Return columns such as
            "Cumulative_Return_%" work too.
        normalize: Divide each series by its own first value and multiply by
            100, so stocks with very different prices can be compared.
        title: Chart title.
        height: Height in pixels.
        template: Plotly layout template.

    Returns:
        A Plotly figure with one line per ticker.

    Raises:
        ValueError: If the frame has no Ticker column or the column is unknown.
    """
    if TICKER_COLUMN not in df.columns:
        raise ValueError("stock_comparison_chart needs a Ticker column.")
    _require_columns(df, [DATE_COLUMN, column])

    data = (
        df[df[TICKER_COLUMN].astype(str).isin([str(t) for t in tickers])]
        if tickers
        else df
    )
    if data.empty:
        return empty_figure("No data for the selected tickers", height, template)

    figure = go.Figure()
    for index, (name, group) in enumerate(data.groupby(TICKER_COLUMN, sort=True)):
        series = group.set_index(DATE_COLUMN)[column].sort_index()
        if normalize:
            first = series.iloc[0]
            series = series / first * 100 if first else series
        figure.add_trace(
            go.Scatter(
                x=series.index,
                y=series,
                name=str(name),
                mode="lines",
                line={"color": color_for(index), "width": 1.8},
            )
        )

    heading = (
        title
        or f"{column} comparison ({'rebased to 100' if normalize else 'raw values'})"
    )
    _finish(figure, heading, height, template, show_legend=True)
    figure.update_yaxes(title_text="rebased to 100" if normalize else column)
    return figure


# ---------------------------------------------------------------------------
# 7. Ratio distributions
# ---------------------------------------------------------------------------


def ratio_distribution_chart(
    df: pd.DataFrame,
    ratio: str | None = None,
    ratios: Sequence[str] | None = None,
    bins: int = RATIO_HISTOGRAM_BINS,
    targets: Sequence[float] | dict | None = None,
    tolerance: float = DEFAULT_RATIO_TOLERANCE,
    ticker: str | None = None,
    title: str | None = None,
    height: int = CHART_HEIGHT,
    template: str = DEFAULT_TEMPLATE,
) -> go.Figure:
    """Histogram of the OHLC ratios with the target areas marked.

    Args:
        df: Market data, one or many tickers.
        ratio: A single ratio to show. Defaults to the first configured ratio.
        ratios: Several ratios, drawn side by side. Overrides `ratio`.
        bins: Number of histogram bins.
        targets: Target values to mark, see
            src.analysis.ratios.resolve_targets().
        tolerance: Width of the marked area, as a fraction of the target.
        ticker: Which ticker to show.
        title: Chart title.
        height: Height in pixels.
        template: Plotly layout template.

    Returns:
        A Plotly figure with one histogram per ratio.
    """
    _require_columns(df, [DATE_COLUMN, *OHLC_COLUMNS])
    data = _select_ticker(df, ticker)
    name = _name_of(data, ticker)
    if data.empty:
        return empty_figure(
            f"No data for {ticker or 'the selected ticker'}", height, template
        )

    if ratios is None:
        ratios = [ratio or next(iter(RATIO_DEFINITIONS))]
    unknown = [item for item in ratios if item not in RATIO_DEFINITIONS]
    if unknown:
        raise ValueError(
            f"Unknown ratio(s): {', '.join(unknown)}. "
            f"Available: {', '.join(RATIO_DEFINITIONS)}"
        )

    data = compute_ratios(data, ratios)
    resolved = resolve_targets(ratios, targets)
    columns = min(len(ratios), 2)
    rows = (len(ratios) + columns - 1) // columns
    figure = make_subplots(rows=rows, cols=columns, subplot_titles=list(ratios))

    for position, item in enumerate(ratios):
        row = position // columns + 1
        col = position % columns + 1
        values = data[item].dropna()
        figure.add_trace(
            go.Histogram(
                x=values,
                name=item,
                nbinsx=bins,
                marker_color="#4C72B0",
                opacity=0.8,
                hovertemplate="%{x:.3f}<br>%{y} days<extra></extra>",
            ),
            row=row,
            col=col,
        )
        for target in resolved[item]:
            limit = tolerance * abs(target)
            figure.add_vrect(
                x0=target - limit,
                x1=target + limit,
                fillcolor=DOWN_COLOR,
                opacity=0.15,
                line_width=0,
                row=row,
                col=col,
            )
            figure.add_vline(
                x=target,
                line_dash="dash",
                line_color=DOWN_COLOR,
                annotation_text=f"target {target:g}",
                annotation_position="top",
                row=row,
                col=col,
            )

    for empty in range(len(ratios), rows * columns):
        figure.update_xaxes(
            visible=False, row=empty // columns + 1, col=empty % columns + 1
        )
        figure.update_yaxes(
            visible=False, row=empty // columns + 1, col=empty % columns + 1
        )

    heading = title or f"{name} ratio distributions {_date_range_text(data)}"
    _finish(figure, heading, height, template, show_legend=len(ratios) > 1)
    return figure


def ratio_chart(
    ratio: pd.Series,
    window: int = DEFAULT_ROLLING_WINDOW,
    title: str | None = None,
    height: int = CHART_HEIGHT,
    template: str = DEFAULT_TEMPLATE,
) -> go.Figure:
    """Show a price ratio with its rolling statistics.

    The top panel draws the ratio, its rolling mean and a band of plus and
    minus two rolling standard deviations. The bottom panel draws the rolling
    Z-score, which shows how unusual each value is compared to the recent past.

    Args:
        ratio: Price ratio indexed by date, see
            src.analysis.statistics.price_ratio().
        window: Days used for the rolling mean, standard deviation and Z-score.
        title: Chart title.
        height: Chart height in pixels.
        template: Plotly template name.

    Returns:
        A Plotly figure with the ratio on top and the Z-score below it.
    """
    values = (
        ratio if isinstance(ratio, pd.Series) else pd.Series(ratio, dtype="float64")
    )
    values = values.dropna().sort_index()
    if values.empty:
        return empty_figure("No ratio data to show", height, template)

    mean = values.rolling(window=window, min_periods=window).mean()
    deviation = values.rolling(window=window, min_periods=window).std(ddof=1)
    z_scores = ((values - mean) / deviation.replace(0, np.nan)).dropna()

    figure = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.62, 0.38],
        vertical_spacing=0.08,
    )
    band = "rgba(76, 114, 176, 0.16)"

    figure.add_trace(
        go.Scatter(
            x=mean.index,
            y=(mean + 2 * deviation),
            mode="lines",
            name=f"Rolling mean {window} +/- 2 std",
            line={"width": 0},
            hoverinfo="skip",
            legendgroup="band",
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=mean.index,
            y=(mean - 2 * deviation),
            mode="lines",
            name=f"Rolling mean {window} +/- 2 std",
            line={"width": 0},
            fill="tonexty",
            fillcolor=band,
            hoverinfo="skip",
            legendgroup="band",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=mean.index,
            y=mean,
            mode="lines",
            name=f"Rolling mean {window}",
            line={"color": PALETTE[0], "dash": "dash", "width": 1.5},
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=values.index,
            y=values,
            mode="lines",
            name="Price ratio",
            line={"color": PALETTE[1], "width": 2},
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Bar(
            x=z_scores.index,
            y=z_scores,
            name=f"Rolling Z-score {window}",
            marker_color=[UP_COLOR if value >= 0 else DOWN_COLOR for value in z_scores],
            opacity=0.7,
        ),
        row=2,
        col=1,
    )
    figure.add_hline(y=0, line_dash="dot", line_color="#888888", row=2, col=1)

    figure.update_yaxes(title_text="Price ratio", row=1, col=1)
    figure.update_yaxes(title_text=f"Z-score ({window} days)", row=2, col=1)

    heading = title or "Price ratio with rolling statistics"
    _finish(figure, heading, height, template, show_legend=True)
    return figure


# ---------------------------------------------------------------------------
# Dashboard helper
# ---------------------------------------------------------------------------


def build_dashboard_figures(
    df: pd.DataFrame,
    ticker: str | None = None,
    ma_window: int | None = DEFAULT_MA_WINDOW,
    bins: int = RATIO_HISTOGRAM_BINS,
    targets: Sequence[float] | dict | None = None,
    tolerance: float = DEFAULT_RATIO_TOLERANCE,
    height: int = CHART_HEIGHT,
    template: str = DEFAULT_TEMPLATE,
) -> dict[str, go.Figure]:
    """Build every chart of one ticker, ready for st.plotly_chart().

    Args:
        df: Market data, one or many tickers.
        ticker: Ticker to show on the single stock charts.
        ma_window: Moving average window, or None to leave it out.
        bins: Number of bins for the ratio histograms.
        targets: Target values for the ratio histograms.
        tolerance: Target tolerance for the ratio histograms.
        height: Height in pixels for every chart.
        template: Plotly layout template.

    Returns:
        A dictionary of chart name -> figure, in display order.
    """
    return {
        "Candlestick": candlestick_chart(
            df, ticker=ticker, ma_window=ma_window, height=height, template=template
        ),
        "Closing price": closing_price_chart(
            df, ticker=ticker, ma_window=ma_window, height=height, template=template
        ),
        "Volume": volume_chart(df, ticker=ticker, height=height, template=template),
        "Daily return": daily_return_chart(
            df, ticker=ticker, height=height, template=template
        ),
        "Cumulative return": cumulative_return_chart(
            df, ticker=ticker, height=height, template=template
        ),
        "Stock comparison": stock_comparison_chart(
            df, height=height, template=template
        ),
        "Ratio distributions": ratio_distribution_chart(
            df,
            ratios=list(RATIO_DEFINITIONS),
            bins=bins,
            targets=targets,
            tolerance=tolerance,
            ticker=ticker,
            height=height,
        ),
    }


def available_tickers(df: pd.DataFrame) -> list[str]:
    """List the tickers found in a market data frame."""
    if TICKER_COLUMN not in df.columns:
        return []
    return sorted(df[TICKER_COLUMN].astype(str).unique().tolist())


def date_bounds(df: pd.DataFrame) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
    """First and last date of a market data frame, used by date pickers."""
    if DATE_COLUMN not in df.columns or df.empty:
        return None, None
    return df[DATE_COLUMN].min(), df[DATE_COLUMN].max()
