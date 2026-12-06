"""Unit tests for the return and risk metrics.

The fixture price series is hand picked so every expected number is known:

    close   100  110   99  120   96  130
    return    -   +10% -10% +21.2% -20% +35.4%
    drawdown   0    0   -10%     0   -20%     0
"""

import math

import pandas as pd
import pytest

from src.analysis.performance import (
    add_drawdown,
    add_returns,
    average_return,
    cumulative_return,
    cumulative_returns,
    daily_returns,
    drawdown_series,
    highest_daily_gain,
    highest_daily_loss,
    max_drawdown,
    volatility,
    compute_return_metrics,
)
from src.config import CUMULATIVE_RETURN_COLUMN, DAILY_RETURN_COLUMN, DRAWDOWN_COLUMN

CLOSES = [100.0, 110.0, 99.0, 120.0, 96.0, 130.0]


@pytest.fixture
def df():
    """A six day frame with Close prices from CLOSES."""
    return pd.DataFrame(
        {
            "Date": pd.date_range("2024-01-01", periods=len(CLOSES), freq="D"),
            "Open": [value - 1 for value in CLOSES],
            "High": [value + 2 for value in CLOSES],
            "Low": [value - 2 for value in CLOSES],
            "Close": CLOSES,
            "Volume": [1000] * len(CLOSES),
            "Ticker": ["TCS.NS"] * len(CLOSES),
        }
    )


def expected_returns():
    """The daily percentage returns of CLOSES, first value excluded."""
    values = CLOSES[1:]
    return [(value / previous - 1) * 100 for previous, value in zip(CLOSES, values)]


# ---------------------------------------------------------------------------
# Returns
# ---------------------------------------------------------------------------


def test_daily_returns_are_percentages_with_no_first_value(df):
    returns = daily_returns(df)
    assert math.isnan(returns.iloc[0])
    assert returns.iloc[1] == pytest.approx(10.0)
    assert returns.iloc[2] == pytest.approx(-10.0)
    assert returns.dropna().tolist() == pytest.approx(expected_returns())


def test_cumulative_returns_are_measured_from_the_first_close(df):
    cumulative = cumulative_returns(df)
    assert cumulative.iloc[0] == pytest.approx(0.0)
    assert cumulative.tolist() == pytest.approx([0.0, 10.0, -1.0, 20.0, -4.0, 30.0])


def test_cumulative_return_is_the_total_change(df):
    assert cumulative_return(df) == pytest.approx(30.0)


def test_average_return_is_the_mean_daily_return(df):
    assert average_return(df) == pytest.approx(sum(expected_returns()) / 5)


def test_volatility_is_the_standard_deviation_of_daily_returns(df):
    assert volatility(df) == pytest.approx(pd.Series(expected_returns()).std(ddof=1))


def test_highest_daily_gain_and_loss(df):
    assert highest_daily_gain(df) == pytest.approx(35.416666666666664)
    assert highest_daily_loss(df) == pytest.approx(-20.0)


def test_returns_ignore_the_date_column_type(df):
    df["Date"] = ["2024-01-01"] * len(df)
    assert average_return(df) == pytest.approx(sum(expected_returns()) / 5)


# ---------------------------------------------------------------------------
# Drawdown
# ---------------------------------------------------------------------------


def test_drawdown_is_measured_from_the_running_peak(df):
    drawdown = drawdown_series(df)
    assert drawdown.tolist() == pytest.approx([0.0, 0.0, -10.0, 0.0, -20.0, 0.0])


def test_max_drawdown_is_the_deepest_fall(df):
    assert max_drawdown(df) == pytest.approx(-20.0)


def test_max_drawdown_of_a_rising_series_is_zero():
    rising = pd.DataFrame({"Close": [10.0, 11.0, 12.0]})
    assert max_drawdown(rising) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Column helpers
# ---------------------------------------------------------------------------


def test_add_returns_adds_both_return_columns(df):
    result = add_returns(df)
    assert DAILY_RETURN_COLUMN in result.columns
    assert CUMULATIVE_RETURN_COLUMN in result.columns
    assert len(result) == len(df)
    assert DAILY_RETURN_COLUMN not in df.columns  # the input is untouched


def test_add_drawdown_adds_the_drawdown_column(df):
    result = add_drawdown(df)
    assert result[DRAWDOWN_COLUMN].min() == pytest.approx(-20.0)


# ---------------------------------------------------------------------------
# compute_return_metrics
# ---------------------------------------------------------------------------


def test_compute_return_metrics_has_every_required_metric(df):
    metrics = compute_return_metrics(df)
    required = {
        "Trading_Days",
        "Start_Date",
        "End_Date",
        "Start_Close",
        "End_Close",
        "Average_Return_%",
        "Volatility_%",
        "Cumulative_Return_%",
        "Max_Drawdown_%",
        "Max_Drawdown_Date",
        "Highest_Daily_Gain_%",
        "Highest_Gain_Date",
        "Highest_Daily_Loss_%",
        "Highest_Loss_Date",
    }
    assert required.issubset(metrics)


def test_compute_return_metrics_values(df):
    metrics = compute_return_metrics(df)
    assert metrics["Trading_Days"] == 6
    assert metrics["Return_Observations"] == 5
    assert metrics["Start_Close"] == 100.0
    assert metrics["End_Close"] == 130.0
    assert metrics["Cumulative_Return_%"] == pytest.approx(30.0)
    assert metrics["Max_Drawdown_%"] == pytest.approx(-20.0)
    assert metrics["Highest_Daily_Gain_%"] == pytest.approx(35.416666666666664)
    assert metrics["Highest_Daily_Loss_%"] == pytest.approx(-20.0)
    assert metrics["Volatility_%"] == pytest.approx(volatility(df))
    assert metrics["Average_Return_%"] == pytest.approx(average_return(df))


def test_compute_return_metrics_reports_the_right_dates(df):
    metrics = compute_return_metrics(df)
    assert metrics["Start_Date"] == pd.Timestamp("2024-01-01")
    assert metrics["End_Date"] == pd.Timestamp("2024-01-06")
    assert metrics["Max_Drawdown_Date"] == pd.Timestamp("2024-01-05")
    assert metrics["Highest_Gain_Date"] == pd.Timestamp("2024-01-06")
    assert metrics["Highest_Loss_Date"] == pd.Timestamp("2024-01-05")


def test_compute_return_metrics_counts_up_and_down_days(df):
    metrics = compute_return_metrics(df)
    assert metrics["Positive_Days"] == 3
    assert metrics["Negative_Days"] == 2
    assert metrics["Zero_Return_Days"] == 0


def test_compute_return_metrics_without_date_column(df):
    metrics = compute_return_metrics(df.drop(columns=["Date"]))
    assert metrics["Cumulative_Return_%"] == pytest.approx(30.0)


def test_metrics_reject_missing_close_column(df):
    with pytest.raises(ValueError, match="Close"):
        compute_return_metrics(df.drop(columns=["Close"]))


def test_metrics_reject_a_single_row():
    with pytest.raises(ValueError, match="two rows"):
        compute_return_metrics(pd.DataFrame({"Close": [100.0]}))


def test_volatility_needs_three_prices():
    with pytest.raises(ValueError, match="three closing prices"):
        volatility(pd.DataFrame({"Close": [100.0, 101.0]}))


def test_metrics_ignore_missing_close_values(df):
    df.loc[2, "Close"] = None
    metrics = compute_return_metrics(df)
    assert metrics["Trading_Days"] == 6
    # Day 2 has no previous close and day 3 has no previous value either.
    assert metrics["Return_Observations"] == 3
    assert metrics["Highest_Daily_Loss_%"] == pytest.approx(-20.0)
