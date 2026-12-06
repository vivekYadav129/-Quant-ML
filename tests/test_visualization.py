"""Unit tests for the Plotly charts."""

import pandas as pd
import plotly.graph_objects as go
import pytest

from src.analysis.visualization import (
    available_tickers,
    build_dashboard_figures,
    candlestick_chart,
    closing_price_chart,
    color_for,
    cumulative_return_chart,
    daily_return_chart,
    date_bounds,
    empty_figure,
    ratio_distribution_chart,
    ratio_chart,
    stock_comparison_chart,
    volume_chart,
)
from src.config import (
    CUMULATIVE_RETURN_COLUMN,
    DAILY_RETURN_COLUMN,
    DATE_COLUMN,
    DOWN_COLOR,
    PALETTE,
    RATIO_DEFINITIONS,
    TICKER_COLUMN,
    UP_COLOR,
)

CLOSES = [100.0 + index for index in range(30)]


def make_frame(ticker="TCS.NS", closes=None):
    """Build a small market data frame like the one the downloader produces."""
    closes = CLOSES if closes is None else closes
    return pd.DataFrame(
        {
            DATE_COLUMN: pd.date_range("2024-01-01", periods=len(closes), freq="D"),
            "Open": [value - 0.5 for value in closes],
            "High": [value + 1.5 for value in closes],
            "Low": [value - 1.5 for value in closes],
            "Close": closes,
            "Volume": [1_000_000 + index for index in range(len(closes))],
            TICKER_COLUMN: ticker,
        }
    )


@pytest.fixture
def df():
    return make_frame()


@pytest.fixture
def two_tickers():
    return pd.concat(
        [make_frame("TCS.NS"), make_frame("INFY.NS", [v * 2 for v in CLOSES])]
    )


def trace_types(figure):
    """The type of every trace, for example 'bar' or 'candlestick'."""
    return [trace.type for trace in figure.data]


def trace_names(figure):
    """The name of every trace."""
    return [trace.name for trace in figure.data]


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def test_empty_figure_shows_a_message():
    figure = empty_figure("No data")
    assert isinstance(figure, go.Figure)
    assert figure.layout.title.text == "No data"
    assert len(figure.data) == 0
    assert figure.layout.annotations[0].text == "No data"


def test_color_for_cycles_through_the_palette():
    assert color_for(0) != color_for(1)
    assert color_for(0) == color_for(len(PALETTE))


def test_available_tickers_and_date_bounds(df, two_tickers):
    assert available_tickers(df) == ["TCS.NS"]
    assert available_tickers(two_tickers) == ["INFY.NS", "TCS.NS"]
    assert available_tickers(df.drop(columns=[TICKER_COLUMN])) == []

    start, end = date_bounds(df)
    assert start == pd.Timestamp("2024-01-01")
    assert end == pd.Timestamp("2024-01-30")
    assert date_bounds(df.head(0)) == (None, None)


# ---------------------------------------------------------------------------
# 1. Candlestick chart
# ---------------------------------------------------------------------------


def test_candlestick_chart_has_candles_and_volume(df):
    figure = candlestick_chart(df)
    assert isinstance(figure, go.Figure)
    assert trace_types(figure) == ["candlestick", "bar"]
    assert len(figure.data[0].x) == len(CLOSES)
    assert figure.data[0].increasing.line.color == UP_COLOR
    assert figure.data[0].decreasing.line.color == DOWN_COLOR
    assert figure.data[1].name == "Volume"


def test_candlestick_chart_adds_a_moving_average(df):
    figure = candlestick_chart(df, ma_window=5)
    assert len(figure.data) == 3
    assert figure.data[1].name == "MA(5)"
    # The first four values have no average yet.
    assert pd.isna(list(figure.data[1].y[:4])).all()
    assert figure.data[1].y[4] == pytest.approx((100 + 101 + 102 + 103 + 104) / 5)


def test_candlestick_chart_accepts_height_and_template(df):
    figure = candlestick_chart(df, height=700, template="plotly_dark")
    assert figure.layout.height == 700
    assert figure.layout.template.layout.plot_bgcolor is not None


def test_candlestick_chart_picks_one_ticker(two_tickers):
    figure = candlestick_chart(two_tickers, ticker="INFY.NS")
    assert len(figure.data[0].x) == len(CLOSES)
    assert figure.data[0].close[0] == pytest.approx(200.0)


def test_candlestick_chart_uses_the_first_ticker_by_default(two_tickers):
    assert "TCS.NS" in candlestick_chart(two_tickers).layout.title.text


def test_charts_show_a_message_when_the_ticker_is_unknown(two_tickers):
    figure = candlestick_chart(two_tickers, ticker="NOPE.NS")
    assert len(figure.data) == 0
    assert "NOPE.NS" in figure.layout.title.text


def test_charts_reject_missing_columns(df):
    with pytest.raises(ValueError, match="missing column"):
        candlestick_chart(df.drop(columns=["High"]))
    with pytest.raises(ValueError, match="missing column"):
        closing_price_chart(df.drop(columns=["Close"]))
    with pytest.raises(ValueError, match="missing column"):
        volume_chart(df.drop(columns=["Volume"]))


# ---------------------------------------------------------------------------
# 2. Closing price chart
# ---------------------------------------------------------------------------


def test_closing_price_chart_draws_one_line_per_ticker(two_tickers):
    figure = closing_price_chart(two_tickers)
    assert trace_types(figure) == ["scatter", "scatter"]
    assert sorted(trace_names(figure)) == ["INFY.NS", "TCS.NS"]
    by_name = dict(zip(trace_names(figure), figure.data))
    assert list(by_name["TCS.NS"].y[:3]) == pytest.approx([100.0, 101.0, 102.0])
    assert list(by_name["INFY.NS"].y[:3]) == pytest.approx([200.0, 202.0, 204.0])


def test_closing_price_chart_adds_a_moving_average_for_one_ticker(two_tickers):
    figure = closing_price_chart(two_tickers, ticker="TCS.NS", ma_window=5)
    assert len(figure.data) == 2
    assert trace_names(figure)[1] == "TCS.NS MA(5)"


def test_closing_price_chart_skips_the_moving_average_when_comparing(two_tickers):
    figure = closing_price_chart(two_tickers, ma_window=5)
    assert len(figure.data) == 2  # only the two price lines


# ---------------------------------------------------------------------------
# 3. Volume chart
# ---------------------------------------------------------------------------


def test_volume_chart_colours_up_and_down_days():
    frame = make_frame(closes=[100.0, 100.0, 100.0])
    frame.loc[0, "Open"] = 99.0  # closed up
    frame.loc[1, "Open"] = 101.0  # closed down
    frame.loc[2, "Open"] = 100.0  # unchanged, treated as up
    figure = volume_chart(frame)
    assert trace_types(figure) == ["bar"]
    assert list(figure.data[0].marker.color) == [UP_COLOR, DOWN_COLOR, UP_COLOR]


def test_volume_chart_adds_an_average_line(df):
    figure = volume_chart(df, moving_average_window=10)
    assert trace_types(figure) == ["bar", "scatter"]
    assert trace_names(figure)[1] == "Volume MA(10)"


# ---------------------------------------------------------------------------
# 4. Daily return chart
# ---------------------------------------------------------------------------


def test_daily_return_chart_calculates_the_column_when_missing(df):
    figure = daily_return_chart(df)
    assert trace_types(figure) == ["bar"]
    returns = list(figure.data[0].y)
    assert pd.isna(returns[0])  # the first day has no previous close
    assert returns[1] == pytest.approx((101 / 100 - 1) * 100)


def test_daily_return_chart_uses_an_existing_column(df):
    frame = df.copy()
    frame[DAILY_RETURN_COLUMN] = 0.5
    figure = daily_return_chart(frame)
    assert figure.data[0].y[0] == 0.5


def test_daily_return_chart_marks_the_average(df):
    with_average = daily_return_chart(df, show_average=True)
    without = daily_return_chart(df, show_average=False)
    assert len(with_average.layout.shapes) > len(without.layout.shapes)


# ---------------------------------------------------------------------------
# 5. Cumulative return chart
# ---------------------------------------------------------------------------


def test_cumulative_return_chart_starts_at_zero_and_ends_at_the_total(df):
    figure = cumulative_return_chart(df)
    assert trace_types(figure) == ["scatter"]
    values = list(figure.data[0].y)
    assert values[0] == pytest.approx(0.0)
    assert values[-1] == pytest.approx((129 / 100 - 1) * 100)
    assert figure.data[0].fill == "tozeroy"


def test_cumulative_return_chart_draws_one_line_per_ticker(two_tickers):
    figure = cumulative_return_chart(two_tickers)
    assert sorted(trace_names(figure)) == ["INFY.NS", "TCS.NS"]
    assert figure.data[0].fill is None


def test_cumulative_return_chart_can_show_one_ticker(two_tickers):
    figure = cumulative_return_chart(two_tickers, ticker="INFY.NS")
    assert trace_names(figure) == ["INFY.NS"]


# ---------------------------------------------------------------------------
# 6. Stock comparison chart
# ---------------------------------------------------------------------------


def test_stock_comparison_chart_rebases_to_100(two_tickers):
    figure = stock_comparison_chart(two_tickers)
    assert trace_types(figure) == ["scatter", "scatter"]
    for trace in figure.data:
        assert trace.y[0] == pytest.approx(100.0)
    assert "rebased to 100" in figure.layout.yaxis.title.text


def test_stock_comparison_chart_can_keep_raw_values(two_tickers):
    figure = stock_comparison_chart(two_tickers, normalize=False)
    by_name = dict(zip(trace_names(figure), figure.data))
    assert by_name["TCS.NS"].y[0] == pytest.approx(100.0)
    assert by_name["INFY.NS"].y[0] == pytest.approx(200.0)
    assert figure.layout.yaxis.title.text == "Close"


def test_stock_comparison_chart_accepts_a_ticker_list(two_tickers):
    figure = stock_comparison_chart(two_tickers, tickers=["INFY.NS"])
    assert trace_names(figure) == ["INFY.NS"]


def test_stock_comparison_chart_can_compare_a_return_column(df):
    frame = df.copy()
    frame[CUMULATIVE_RETURN_COLUMN] = 5.0
    figure = stock_comparison_chart(frame, column=CUMULATIVE_RETURN_COLUMN)
    assert trace_names(figure) == ["TCS.NS"]
    assert "Cumulative_Return_%" in figure.layout.title.text


def test_stock_comparison_chart_needs_a_ticker_column(df):
    with pytest.raises(ValueError, match="Ticker"):
        stock_comparison_chart(df.drop(columns=[TICKER_COLUMN]))


def test_stock_comparison_chart_rejects_an_unknown_column(df):
    with pytest.raises(ValueError, match="missing column"):
        stock_comparison_chart(df, column="NotAColumn")


def test_stock_comparison_chart_with_no_match_shows_a_message(df):
    figure = stock_comparison_chart(df, tickers=["NOPE.NS"])
    assert len(figure.data) == 0


# ---------------------------------------------------------------------------
# 7. Ratio distributions
# ---------------------------------------------------------------------------


def test_ratio_distribution_chart_draws_a_histogram(df):
    figure = ratio_distribution_chart(
        df, ratio="Open/Close", targets=[1.0], tolerance=0.05
    )
    assert trace_types(figure) == ["histogram"]
    assert figure.data[0].nbinsx == 20


def test_ratio_distribution_chart_marks_the_target_area(df):
    figure = ratio_distribution_chart(
        df, ratio="Open/Close", targets=[1.0], tolerance=0.05
    )
    rects = [shape for shape in figure.layout.shapes if shape.type == "rect"]
    lines = [shape for shape in figure.layout.shapes if shape.type == "line"]
    assert len(rects) == 1
    assert (rects[0].x0, rects[0].x1) == pytest.approx((0.95, 1.05))
    assert lines[0].x0 == pytest.approx(1.0)
    assert lines[0].line.dash == "dash"


def test_ratio_distribution_chart_accepts_several_ratios(df):
    figure = ratio_distribution_chart(df, ratios=list(RATIO_DEFINITIONS), bins=10)
    assert len(figure.data) == len(RATIO_DEFINITIONS)
    assert all(trace.nbinsx == 10 for trace in figure.data)


def test_ratio_distribution_chart_accepts_per_ratio_targets(df):
    figure = ratio_distribution_chart(
        df, ratios=["Open/Close", "High/Low"], targets={"High/Low": [1.1, 1.2]}
    )
    rects = [shape for shape in figure.layout.shapes if shape.type == "rect"]
    # One target for Open/Close and two for High/Low.
    assert len(rects) == 3


def test_ratio_distribution_chart_rejects_unknown_ratios(df):
    with pytest.raises(ValueError, match="Unknown ratio"):
        ratio_distribution_chart(df, ratio="Close/Open")


# ---------------------------------------------------------------------------
# Ratio chart
# ---------------------------------------------------------------------------


@pytest.fixture
def ratio_series():
    """A price ratio that wobbles around 2.0."""
    import numpy as np

    dates = pd.date_range("2024-01-01", periods=60, freq="D")
    values = 2.0 + np.sin(np.arange(60) / 4) * 0.2
    return pd.Series(values, index=dates, name="Price_Ratio")


def test_ratio_chart_draws_the_ratio_the_mean_and_the_z_score(ratio_series):
    figure = ratio_chart(ratio_series, window=20)
    assert isinstance(figure, go.Figure)
    assert trace_types(figure) == ["scatter", "scatter", "scatter", "scatter", "bar"]
    assert "Price ratio" in trace_names(figure)
    assert "Rolling mean 20" in trace_names(figure)
    assert "Rolling Z-score 20" in trace_names(figure)


def test_ratio_chart_fills_the_band_between_plus_and_minus_two_std(ratio_series):
    figure = ratio_chart(ratio_series, window=20)
    upper, lower = pd.Series(figure.data[0].y), pd.Series(figure.data[1].y)
    assert figure.data[0].line.width == 0
    assert figure.data[1].fill == "tonexty"
    assert figure.data[1].fillcolor
    spread = upper - lower
    expected = 4 * ratio_series.rolling(window=20).std().dropna().min()
    assert spread[spread.notna()].min() == pytest.approx(expected)


def test_ratio_chart_band_is_centred_on_the_rolling_mean(ratio_series):
    figure = ratio_chart(ratio_series, window=20)
    centre = (pd.Series(figure.data[0].y) + pd.Series(figure.data[1].y)) / 2
    mean = pd.Series(figure.data[2].y)
    valid = centre.notna()
    assert (centre[valid] - mean[valid]).abs().max() < 1e-9


def test_ratio_chart_colors_a_high_z_score_green():
    dates = pd.date_range("2024-01-01", periods=21, freq="D")
    values = [2.0] * 20 + [4.0]
    figure = ratio_chart(pd.Series(values, index=dates), window=20)
    assert list(figure.data[4].marker.color)[-1] == UP_COLOR


def test_ratio_chart_colors_a_low_z_score_red():
    dates = pd.date_range("2024-01-01", periods=21, freq="D")
    values = [2.0] * 20 + [0.5]
    figure = ratio_chart(pd.Series(values, index=dates), window=20)
    assert list(figure.data[4].marker.color)[-1] == DOWN_COLOR


def test_ratio_chart_has_a_zero_line_for_the_z_score(ratio_series):
    figure = ratio_chart(ratio_series, window=20)
    assert figure.layout.yaxis2.title.text == "Z-score (20 days)"
    assert figure.layout.yaxis.title.text == "Price ratio"


def test_ratio_chart_uses_a_custom_title(ratio_series):
    figure = ratio_chart(ratio_series, title="TCS.NS / INFY.NS price ratio")
    assert figure.layout.title.text == "TCS.NS / INFY.NS price ratio"


def test_ratio_chart_handles_an_empty_series():
    figure = ratio_chart(pd.Series([], dtype="float64"))
    assert len(figure.data) == 0
    assert "No ratio data" in figure.layout.annotations[0].text


def test_ratio_chart_renders_to_html(ratio_series):
    html = ratio_chart(ratio_series).to_html()
    assert "plotly" in html.lower()
    assert "Price ratio" in html


# ---------------------------------------------------------------------------
# Dashboard helper
# ---------------------------------------------------------------------------


def test_build_dashboard_figures_returns_every_chart(two_tickers):
    figures = build_dashboard_figures(two_tickers, ticker="TCS.NS")

    assert list(figures) == [
        "Candlestick",
        "Closing price",
        "Volume",
        "Daily return",
        "Cumulative return",
        "Stock comparison",
        "Ratio distributions",
    ]
    assert all(isinstance(figure, go.Figure) for figure in figures.values())


def test_build_dashboard_figures_without_a_moving_average(two_tickers):
    figures = build_dashboard_figures(two_tickers, ticker="TCS.NS", ma_window=None)
    assert len(figures["Candlestick"].data) == 2
