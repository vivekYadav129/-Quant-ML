"""Unit tests for src/analysis/statistics.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analysis.statistics import (
    ADFResult,
    StatisticalError,
    adf_test,
    add_rolling_statistics,
    align_prices,
    pairs_ratio_analysis,
    price_ratio,
    rolling_mean,
    rolling_std,
    z_score,
    z_score_window,
)
from src.config import ADF_MIN_OBSERVATIONS, DEFAULT_ROLLING_WINDOW

# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


def make_prices(
    ticker: str,
    closes: list[float],
    start: str = "2024-01-01",
) -> pd.DataFrame:
    """Build a small market data frame with one ticker."""
    dates = pd.bdate_range(start=start, periods=len(closes))
    return pd.DataFrame(
        {
            "Date": dates,
            "Open": [value * 0.99 for value in closes],
            "High": [value * 1.02 for value in closes],
            "Low": [value * 0.98 for value in closes],
            "Close": closes,
            "Volume": np.arange(len(closes)) + 1000,
            "Ticker": ticker,
        }
    )


def make_two_ticker_frame(seed: int = 0, days: int = 400) -> pd.DataFrame:
    """Two stocks whose price ratio stays around a fixed mean."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 0.01, days)
    base = 2.0 + np.cumsum(noise * 0.2)
    closes_a = 100 * base
    closes_b = 50 * base + rng.normal(0, 0.4, days)
    return pd.concat(
        [make_prices("AAA.NS", closes_a), make_prices("BBB.NS", closes_b)],
        ignore_index=True,
    )


@pytest.fixture
def two_ticker_df() -> pd.DataFrame:
    return make_two_ticker_frame()


@pytest.fixture
def simple_series() -> pd.Series:
    """Ten values with an easy mean and standard deviation."""
    return pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])


# ---------------------------------------------------------------------------
# Rolling statistics
# ---------------------------------------------------------------------------


def test_rolling_mean_ignores_values_before_the_window_is_full(simple_series):
    result = rolling_mean(simple_series, window=3)
    assert np.isnan(result.iloc[0])
    assert np.isnan(result.iloc[1])
    assert result.iloc[2] == pytest.approx(2.0)
    assert result.iloc[3] == pytest.approx(3.0)
    assert result.iloc[9] == pytest.approx(9.0)


def test_rolling_mean_window_one_returns_the_values(simple_series):
    result = rolling_mean(simple_series, window=1)
    pd.testing.assert_series_equal(result, simple_series)


def test_rolling_mean_default_window_is_used(simple_series):
    assert len(rolling_mean(simple_series)) == len(simple_series)


def test_rolling_std_matches_the_manual_value(simple_series):
    result = rolling_std(simple_series, window=3)
    assert np.isnan(result.iloc[1])
    # Standard deviation of 1, 2, 3 with ddof=1.
    assert result.iloc[2] == pytest.approx(np.std([1, 2, 3], ddof=1))


def test_rolling_std_is_positive_for_moving_data(simple_series):
    result = rolling_std(simple_series, window=3).dropna()
    assert (result > 0).all()


def test_rolling_std_rejects_a_bad_window(simple_series):
    with pytest.raises(ValueError, match="window"):
        rolling_std(simple_series, window=0)


def test_rolling_mean_rejects_a_non_integer_window(simple_series):
    with pytest.raises(ValueError, match="whole number"):
        rolling_mean(simple_series, window=2.5)


def test_z_score_centres_the_values_on_zero(simple_series):
    result = z_score(simple_series)
    assert result.mean() == pytest.approx(0.0, abs=1e-12)
    assert result.iloc[0] < 0
    assert result.iloc[-1] > 0


def test_z_score_uses_the_sample_standard_deviation():
    values = pd.Series([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0])
    expected = (values - values.mean()) / values.std(ddof=1)
    pd.testing.assert_series_equal(z_score(values), expected)


def test_z_score_needs_varying_values():
    with pytest.raises(StatisticalError, match="different values"):
        z_score(pd.Series([5.0] * 10))


def test_rolling_z_score_uses_only_the_window(simple_series):
    result = z_score_window(simple_series, window=3)
    assert np.isnan(result.iloc[1])
    # The last value of the window 8, 9, 10 sits two steps above its mean.
    assert result.iloc[2] == pytest.approx((10.0 - 9.0) / np.std([8, 9, 10], ddof=1))


def test_add_rolling_statistics_adds_the_expected_columns(two_ticker_df):
    result = add_rolling_statistics(two_ticker_df, window=20)
    for column in [
        "Rolling_Mean_Close",
        "Rolling_Std_Close",
        "Rolling_Z_Score_Close",
        "Z_Score_Close",
    ]:
        assert column in result.columns
    assert len(result) == len(two_ticker_df)


def test_add_rolling_statistics_does_not_change_the_input(two_ticker_df):
    original_columns = list(two_ticker_df.columns)
    add_rolling_statistics(two_ticker_df, window=20)
    assert list(two_ticker_df.columns) == original_columns


def test_add_rolling_statistics_rejects_a_missing_column(two_ticker_df):
    with pytest.raises(ValueError, match="Volume"):
        add_rolling_statistics(two_ticker_df, column="Volume_missing")


def test_add_rolling_statistics_default_window(two_ticker_df):
    result = add_rolling_statistics(two_ticker_df)
    assert result["Rolling_Mean_Close"].isna().sum() == DEFAULT_ROLLING_WINDOW - 1


# ---------------------------------------------------------------------------
# Price ratio
# ---------------------------------------------------------------------------


def test_align_prices_keeps_one_column_per_ticker(two_ticker_df):
    aligned = align_prices(two_ticker_df, "AAA.NS", "BBB.NS")
    assert list(aligned.columns) == ["AAA.NS", "BBB.NS"]
    assert len(aligned) > 0
    assert aligned.index.is_monotonic_increasing


def test_align_prices_uses_only_shared_dates():
    left = make_prices("AAA.NS", [10.0, 11.0, 12.0])
    right = make_prices("BBB.NS", [5.0, 6.0, 7.0], start="2024-01-02")
    aligned = align_prices(
        pd.concat([left, right], ignore_index=True), "AAA.NS", "BBB.NS"
    )
    assert len(aligned) == 2
    assert aligned["AAA.NS"].tolist() == [11.0, 12.0]


def test_align_prices_raises_for_an_unknown_ticker(two_ticker_df):
    with pytest.raises(ValueError, match="Available"):
        align_prices(two_ticker_df, "AAA.NS", "ZZZ.NS")


def test_align_prices_raises_without_a_ticker_column(two_ticker_df):
    frame = two_ticker_df.drop(columns=["Ticker"])
    with pytest.raises(ValueError, match="Ticker"):
        align_prices(frame, "AAA.NS", "BBB.NS")


def test_align_prices_raises_without_shared_dates():
    left = make_prices("AAA.NS", [10.0, 11.0], start="2020-01-01")
    right = make_prices("BBB.NS", [5.0, 6.0], start="2021-01-01")
    frame = pd.concat([left, right], ignore_index=True)
    with pytest.raises(ValueError, match="no date in common"):
        align_prices(frame, "AAA.NS", "BBB.NS")


def test_price_ratio_divides_the_first_price_by_the_second():
    frame = pd.concat(
        [
            make_prices("AAA.NS", [10.0, 20.0, 30.0]),
            make_prices("BBB.NS", [2.0, 4.0, 5.0]),
        ],
        ignore_index=True,
    )
    ratio = price_ratio(frame, "AAA.NS", "BBB.NS")
    assert ratio.tolist() == pytest.approx([5.0, 5.0, 6.0])
    assert ratio.name == "Price_Ratio"


def test_price_ratio_flips_when_the_stocks_are_swapped(two_ticker_df):
    forward = price_ratio(two_ticker_df, "AAA.NS", "BBB.NS")
    backward = price_ratio(two_ticker_df, "BBB.NS", "AAA.NS")
    np.testing.assert_allclose(forward.to_numpy(), 1 / backward.to_numpy())


def test_price_ratio_uses_the_requested_column():
    frame = pd.concat(
        [
            make_prices("AAA.NS", [10.0, 20.0]),
            make_prices("BBB.NS", [2.0, 4.0]),
        ],
        ignore_index=True,
    )
    ratio = price_ratio(frame, "AAA.NS", "BBB.NS", column="Open")
    assert ratio.tolist() == pytest.approx(
        [10 * 0.99 / (2 * 0.99), 20 * 0.99 / (4 * 0.99)]
    )


def test_price_ratio_ignores_zero_denominators():
    frame = pd.concat(
        [
            make_prices("AAA.NS", [10.0, 10.0, 10.0]),
            make_prices("BBB.NS", [2.0, 0.0, 4.0]),
        ],
        ignore_index=True,
    )
    ratio = price_ratio(frame, "AAA.NS", "BBB.NS")
    assert len(ratio) == 2


# ---------------------------------------------------------------------------
# The ADF test
# ---------------------------------------------------------------------------


def test_adf_test_reports_all_required_numbers(two_ticker_df):
    ratio = price_ratio(two_ticker_df, "AAA.NS", "BBB.NS")
    result = adf_test(ratio)
    assert isinstance(result, ADFResult)
    assert np.isfinite(result.adf_statistic)
    assert 0.0 <= result.p_value <= 1.0
    assert result.used_lag >= 0
    assert result.observations > 0


def test_adf_test_reports_the_critical_values(two_ticker_df):
    ratio = price_ratio(two_ticker_df, "AAA.NS", "BBB.NS")
    result = adf_test(ratio)
    assert set(result.critical_values) == {"1%", "5%", "10%"}
    # The more confidence we want, the more negative the critical value is.
    assert (
        result.critical_values["1%"]
        < result.critical_values["5%"]
        < result.critical_values["10%"]
    )
    assert result.critical_value("5%") == pytest.approx(result.critical_values["5%"])


def test_adf_test_finds_a_stationary_series():
    rng = np.random.default_rng(11)
    values = rng.normal(0, 1, 500)
    result = adf_test(values)
    assert result.is_stationary


def test_adf_test_finds_a_random_walk():
    rng = np.random.default_rng(3)
    values = np.cumsum(rng.normal(0, 1, 500))
    result = adf_test(values)
    assert not result.is_stationary


def test_adf_test_agrees_with_the_p_value_and_the_critical_value():
    rng = np.random.default_rng(5)
    result = adf_test(rng.normal(0, 1, 400))
    # A very small p-value must also mean the statistic is past the 1% value.
    if result.is_stationary:
        assert result.adf_statistic < result.critical_values["5%"]


def test_adf_test_decision_follows_the_significance_level():
    rng = np.random.default_rng(21)
    values = rng.normal(0, 1, 400)
    lenient = adf_test(values, significance_level=0.99)
    # A significance level of 0 can never be beaten, so nothing is stationary.
    impossible = adf_test(values, significance_level=0.0)
    assert lenient.is_stationary
    assert not impossible.is_stationary
    assert lenient.p_value == pytest.approx(impossible.p_value)


def test_adf_test_matches_a_hand_written_ratio():
    # A constant ratio bouncing around 2.0 is stationary; a ratio that climbs
    # without bound is not.
    ratio = pd.Series([2.0 + 0.1 * np.sin(index / 3) for index in range(200)])
    assert adf_test(ratio).is_stationary
    trending = pd.Series(2.0 + np.arange(200) * 0.05)
    assert not adf_test(trending).is_stationary


def test_adf_test_ignores_missing_values(two_ticker_df):
    ratio = price_ratio(two_ticker_df, "AAA.NS", "BBB.NS")
    with_gaps = ratio.copy()
    with_gaps.iloc[:5] = np.nan
    result = adf_test(with_gaps)
    assert np.isfinite(result.adf_statistic)
    # statsmodels drops the gaps and one observation per lag.
    assert result.observations == len(ratio) - 5 - result.used_lag - 1


def test_adf_test_accepts_a_plain_list():
    rng = np.random.default_rng(9)
    result = adf_test(list(rng.normal(0, 1, 300)))
    assert result.is_stationary


def test_adf_test_rejects_a_constant_series():
    with pytest.raises(StatisticalError, match="does not change"):
        adf_test(pd.Series([7.0] * 200))


def test_adf_test_rejects_short_series():
    rng = np.random.default_rng(4)
    short = rng.normal(0, 1, ADF_MIN_OBSERVATIONS - 1)
    with pytest.raises(StatisticalError, match="at least"):
        adf_test(short)


def test_adf_test_rejects_an_empty_series():
    with pytest.raises(StatisticalError, match="no data"):
        adf_test(pd.Series([], dtype="float64"))


def test_adf_test_rejects_a_window_without_data(two_ticker_df):
    ratio = price_ratio(two_ticker_df, "AAA.NS", "BBB.NS")
    ratio[:] = np.nan
    with pytest.raises(StatisticalError, match="no data"):
        adf_test(ratio)


def test_adf_test_uses_the_requested_regression():
    rng = np.random.default_rng(13)
    values = rng.normal(0, 1, 400)
    without_trend = adf_test(values, regression="c")
    with_trend = adf_test(values, regression="ct")
    assert without_trend.regression == "c"
    assert with_trend.regression == "ct"
    assert np.isfinite(with_trend.adf_statistic)


def test_adf_test_uses_the_requested_maxlag():
    rng = np.random.default_rng(17)
    values = rng.normal(0, 1, 400)
    result = adf_test(values, maxlag=5)
    assert result.used_lag <= 5


def test_critical_value_rejects_an_unknown_level(two_ticker_df):
    ratio = price_ratio(two_ticker_df, "AAA.NS", "BBB.NS")
    result = adf_test(ratio)
    with pytest.raises(KeyError, match="Known levels"):
        result.critical_value("7%")


# ---------------------------------------------------------------------------
# Explaining the result
# ---------------------------------------------------------------------------


def test_stationary_summary_says_stationary():
    result = ADFResult(
        adf_statistic=-3.9,
        p_value=0.002,
        used_lag=2,
        observations=300,
        critical_values={"1%": -3.46, "5%": -2.88, "10%": -2.57},
    )
    assert result.is_stationary
    assert "STATIONARY" in result.summary()
    assert "NOT" not in result.summary()


def test_non_stationary_summary_says_not_stationary():
    result = ADFResult(
        adf_statistic=-1.2,
        p_value=0.31,
        used_lag=1,
        observations=300,
        critical_values={"1%": -3.46, "5%": -2.88, "10%": -2.57},
    )
    assert not result.is_stationary
    assert "NOT STATIONARY" in result.summary()


def test_summary_includes_the_label_and_the_numbers():
    result = ADFResult(
        adf_statistic=-3.9,
        p_value=0.002,
        used_lag=0,
        observations=100,
        critical_values={"1%": -3.46, "5%": -2.88, "10%": -2.57},
        label="The AAA.NS / BBB.NS price ratio",
    )
    text = result.summary()
    assert "AAA.NS / BBB.NS" in text
    assert "-3.900" in text
    assert "0.0020" in text


def test_stationary_explains_itself_in_simple_words():
    result = ADFResult(
        adf_statistic=-3.9,
        p_value=0.002,
        used_lag=0,
        observations=100,
        critical_values={"1%": -3.46, "5%": -2.88, "10%": -2.57},
        label="The ratio",
    )
    text = result.explanation()
    assert "0.0020" in text
    assert "smaller than" in text
    assert "reject" in text
    assert "does not mean a trading strategy will be profitable" in text


def test_non_stationary_explanation_says_the_mean_drifts():
    result = ADFResult(
        adf_statistic=-1.2,
        p_value=0.31,
        used_lag=0,
        observations=100,
        critical_values={"1%": -3.46, "5%": -2.88, "10%": -2.57},
        label="The ratio",
    )
    text = result.explanation()
    assert "greater than or equal to" in text
    assert "cannot reject" in text
    assert "drifts" in text


def test_explanation_reads_naturally_without_a_label():
    result = ADFResult(
        adf_statistic=-1.2,
        p_value=0.4,
        used_lag=0,
        observations=100,
        critical_values={"1%": -3.46, "5%": -2.88, "10%": -2.57},
    )
    text = result.explanation()
    assert "The series: the p-value" in text
    assert "for the series" not in text


def test_explanation_keeps_the_ticker_case_of_the_label():
    result = ADFResult(
        adf_statistic=-1.2,
        p_value=0.31,
        used_lag=0,
        observations=100,
        critical_values={"1%": -3.46, "5%": -2.88, "10%": -2.57},
        label="The RELIANCE.NS / TCS.NS price ratio",
    )
    text = result.explanation()
    assert "The RELIANCE.NS / TCS.NS price ratio: the p-value" in text
    assert "reliance.ns" not in text


def test_to_dict_adds_the_verdict_and_keeps_the_numbers():
    result = ADFResult(
        adf_statistic=-3.9,
        p_value=0.002,
        used_lag=3,
        observations=120,
        critical_values={"1%": -3.46, "5%": -2.88, "10%": -2.57},
    )
    data = result.to_dict()
    assert data["is_stationary"] is True
    assert data["adf_statistic"] == pytest.approx(-3.9)
    assert data["critical_values"]["5%"] == pytest.approx(-2.88)
    assert "summary" in data


def test_to_dict_converts_numpy_numbers_to_plain_floats():
    result = ADFResult(
        adf_statistic=np.float64(-3.9),
        p_value=np.float64(0.002),
        used_lag=np.int64(3),
        observations=np.int64(120),
        critical_values={"5%": np.float64(-2.88)},
    )
    assert isinstance(result.adf_statistic, float)
    assert isinstance(result.p_value, float)
    assert isinstance(result.critical_values["5%"], float)


# ---------------------------------------------------------------------------
# The complete pairs analysis
# ---------------------------------------------------------------------------


def test_pairs_analysis_returns_every_part(two_ticker_df):
    analysis = pairs_ratio_analysis(two_ticker_df, "AAA.NS", "BBB.NS", window=20)
    for key in [
        "ticker_a",
        "ticker_b",
        "label",
        "prices",
        "ratio",
        "rolling_mean",
        "rolling_std",
        "z_score",
        "adf",
        "summary",
        "explanation",
    ]:
        assert key in analysis
    assert analysis["ticker_a"] == "AAA.NS"
    assert analysis["ticker_b"] == "BBB.NS"
    assert isinstance(analysis["adf"], ADFResult)


def test_pairs_analysis_rolling_statistics_have_the_requested_window(two_ticker_df):
    analysis = pairs_ratio_analysis(two_ticker_df, "AAA.NS", "BBB.NS", window=10)
    assert analysis["rolling_mean"].isna().sum() == 9
    assert analysis["rolling_std"].isna().sum() == 9
    assert analysis["z_score"].isna().sum() == 9
    expected = analysis["ratio"].rolling(window=10).mean().iloc[-1]
    assert analysis["rolling_mean"].iloc[-1] == pytest.approx(expected)


def test_pairs_analysis_labels_the_ratio(two_ticker_df):
    analysis = pairs_ratio_analysis(two_ticker_df, "AAA.NS", "BBB.NS")
    assert "AAA.NS" in analysis["label"] and "BBB.NS" in analysis["label"]
    assert analysis["adf"].label == analysis["label"]


def test_pairs_analysis_detects_a_stationary_ratio(two_ticker_df):
    analysis = pairs_ratio_analysis(two_ticker_df, "AAA.NS", "BBB.NS")
    assert analysis["adf"].is_stationary
    assert "STATIONARY" in analysis["summary"]


def test_pairs_analysis_detects_a_drifting_ratio():
    frame = pd.concat(
        [
            make_prices("AAA.NS", list(np.linspace(100, 300, 200))),
            make_prices("BBB.NS", list(np.full(200, 50.0))),
        ],
        ignore_index=True,
    )
    analysis = pairs_ratio_analysis(frame, "AAA.NS", "BBB.NS")
    assert not analysis["adf"].is_stationary
    assert "NOT STATIONARY" in analysis["summary"]
    assert "drifts" in analysis["explanation"]


def test_pairs_analysis_passes_the_significance_level(two_ticker_df):
    lenient = pairs_ratio_analysis(
        two_ticker_df, "AAA.NS", "BBB.NS", significance_level=0.9
    )
    assert lenient["adf"].is_stationary
    assert lenient["adf"].significance_level == pytest.approx(0.9)


def test_pairs_analysis_uses_the_requested_column():
    frame = pd.concat(
        [
            make_prices("AAA.NS", list(np.linspace(100, 300, 200))),
            make_prices("BBB.NS", list(np.full(200, 50.0))),
        ],
        ignore_index=True,
    )
    # Give AAA.NS an unusually wide range so the columns tell different stories.
    frame.loc[frame["Ticker"] == "AAA.NS", "High"] *= 3
    closing = pairs_ratio_analysis(frame, "AAA.NS", "BBB.NS", column="Close")
    highs = pairs_ratio_analysis(frame, "AAA.NS", "BBB.NS", column="High")
    assert closing["ratio"].iloc[-1] == pytest.approx(6.0)
    assert highs["ratio"].iloc[-1] == pytest.approx(18.0)


def test_pairs_analysis_rejects_a_bad_window(two_ticker_df):
    with pytest.raises(ValueError, match="window"):
        pairs_ratio_analysis(two_ticker_df, "AAA.NS", "BBB.NS", window=0)


def test_pairs_analysis_rejects_an_unknown_ticker(two_ticker_df):
    with pytest.raises(ValueError, match="Available"):
        pairs_ratio_analysis(two_ticker_df, "AAA.NS", "ZZZ.NS")
