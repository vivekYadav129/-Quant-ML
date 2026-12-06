"""Unit tests for src/features/.

The most important tests in this file are the ones that prove no future
information leaks into the features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import (
    DATE_COLUMN,
    DAILY_RETURN_COLUMN,
    FEATURE_COLUMNS,
    MA_WINDOWS,
    RETURN_WINDOWS,
    RSI_WINDOW,
    TARGET_COLUMN,
    TARGET_DOWN,
    TARGET_UP,
    TICKER_COLUMN,
    VOLATILITY_WINDOWS,
)
from src.features import (
    add_features,
    add_target,
    build_dataset,
    features_and_target,
    ma_column,
    return_column,
    rsi,
    rsi_column,
    volatility_column,
)

CLOSES = [
    100.0,
    102.0,
    101.5,
    104.0,
    103.0,
    106.0,
    105.5,
    108.0,
    107.0,
    110.0,
    109.0,
    112.0,
    111.0,
    114.0,
    113.0,
    116.0,
    115.0,
    118.0,
    117.0,
    120.0,
    119.0,
    122.0,
    121.0,
    124.0,
    123.0,
    126.0,
    125.0,
    128.0,
    127.0,
    130.0,
]


def make_frame(closes=None, ticker="TCS.NS", volumes=None):
    """Build a market data frame like the downloader produces."""
    closes = CLOSES if closes is None else closes
    volumes = (
        [1_000_000 + 10 * index for index in range(len(closes))]
        if volumes is None
        else volumes
    )
    return pd.DataFrame(
        {
            DATE_COLUMN: pd.bdate_range("2024-01-01", periods=len(closes)),
            "Open": [value - 0.5 for value in closes],
            "High": [value + 1.0 for value in closes],
            "Low": [value - 1.0 for value in closes],
            "Close": list(closes),
            "Volume": volumes,
            TICKER_COLUMN: ticker,
        }
    )


def two_tickers():
    return pd.concat(
        [
            make_frame(CLOSES, "AAA.NS"),
            make_frame([value * 2 for value in CLOSES], "BBB.NS"),
        ],
        ignore_index=True,
    )


# ---------------------------------------------------------------------------
# Column naming
# ---------------------------------------------------------------------------


def test_column_names_follow_the_windows():
    assert return_column(5) == "Return_5d_%"
    assert ma_column(20) == "MA_20"
    assert volatility_column(5) == "Volatility_5d_%"
    assert rsi_column() == f"RSI_{RSI_WINDOW}"


def test_configured_windows_are_used():
    assert RETURN_WINDOWS == [5, 10, 20]
    assert MA_WINDOWS == [5, 10, 20]
    assert VOLATILITY_WINDOWS == [5, 20]
    assert RSI_WINDOW == 14


# ---------------------------------------------------------------------------
# The target
# ---------------------------------------------------------------------------


def test_target_is_one_when_tomorrow_is_higher():
    frame = add_target(make_frame([10.0, 11.0, 9.0, 12.0]))
    assert list(frame[TARGET_COLUMN].dropna().astype(int)) == [
        TARGET_UP,
        TARGET_DOWN,
        TARGET_UP,
    ]


def test_target_is_zero_when_tomorrow_is_lower_or_equal():
    frame = add_target(make_frame([10.0, 9.0, 9.0]))
    assert list(frame[TARGET_COLUMN].dropna().astype(int)) == [0, 0]


def test_the_last_day_has_no_target():
    frame = add_target(make_frame())
    assert pd.isna(frame[TARGET_COLUMN].iloc[-1])
    assert frame[TARGET_COLUMN].notna().sum() == len(CLOSES) - 1


def test_target_does_not_change_the_prices():
    frame = make_frame()
    before = frame.copy()
    add_target(frame)
    pd.testing.assert_frame_equal(frame, before)


def test_target_needs_a_close_column():
    with pytest.raises(ValueError, match="Close"):
        add_target(make_frame().drop(columns=["Close"]))


# ---------------------------------------------------------------------------
# The features
# ---------------------------------------------------------------------------


def test_every_configured_feature_is_produced():
    result = add_features(make_frame())
    for column in FEATURE_COLUMNS:
        assert column in result.columns


def test_daily_return_matches_the_price_change():
    result = add_features(make_frame())
    expected = make_frame()["Close"].pct_change() * 100
    pd.testing.assert_series_equal(
        result[DAILY_RETURN_COLUMN], expected, check_names=False
    )


def test_previous_return_is_yesterdays_return():
    result = add_features(make_frame())
    expected = result[DAILY_RETURN_COLUMN].shift(1)
    pd.testing.assert_series_equal(
        result["Previous_Daily_Return_%"], expected, check_names=False
    )


def test_multi_day_returns_match_the_price_change():
    result = add_features(make_frame())
    for days in RETURN_WINDOWS:
        expected = make_frame()["Close"].pct_change(days) * 100
        pd.testing.assert_series_equal(
            result[return_column(days)], expected, check_names=False
        )


def test_moving_averages_match_pandas():
    result = add_features(make_frame())
    for days in MA_WINDOWS:
        expected = make_frame()["Close"].rolling(window=days, min_periods=days).mean()
        pd.testing.assert_series_equal(
            result[ma_column(days)], expected, check_names=False
        )


def test_volatility_matches_the_standard_deviation_of_returns():
    result = add_features(make_frame())
    for days in VOLATILITY_WINDOWS:
        expected = (
            result[DAILY_RETURN_COLUMN]
            .rolling(window=days, min_periods=days)
            .std(ddof=1)
        )
        pd.testing.assert_series_equal(
            result[volatility_column(days)], expected, check_names=False
        )


def test_volume_change_matches_the_price_change():
    result = add_features(make_frame())
    expected = make_frame()["Volume"].pct_change() * 100
    pd.testing.assert_series_equal(
        result["Volume_Change_%"], expected, check_names=False
    )


def test_features_start_empty_and_then_fill_up():
    result = add_features(make_frame())
    # The slowest feature needs 20 days of history.
    assert result["Return_20d_%"].isna().sum() == 20
    assert result["MA_20"].isna().sum() == 19
    assert result[FEATURE_COLUMNS].iloc[-1].notna().all()


def test_features_do_not_change_the_input():
    frame = make_frame()
    before = frame.copy()
    add_features(frame)
    pd.testing.assert_frame_equal(frame, before)


def test_features_need_close_and_volume():
    with pytest.raises(ValueError, match="Volume"):
        add_features(make_frame().drop(columns=["Volume"]))


def test_features_work_on_a_single_ticker_frame():
    frame = make_frame().drop(columns=[TICKER_COLUMN])
    assert add_features(frame)["MA_5"].notna().sum() == len(CLOSES) - 4


# ---------------------------------------------------------------------------
# The RSI
# ---------------------------------------------------------------------------


def test_rsi_stays_between_zero_and_one_hundred():
    rng = np.random.default_rng(4)
    closes = pd.Series(100 + np.cumsum(rng.normal(0, 1, 200)))
    values = rsi(closes)
    valid = values.dropna()
    assert valid.between(0, 100).all()


def test_rsi_is_one_hundred_when_the_price_only_rises():
    values = rsi(pd.Series([100.0 + index for index in range(40)]))
    assert values.iloc[-1] == pytest.approx(100.0)


def test_rsi_is_zero_when_the_price_only_falls():
    values = rsi(pd.Series([200.0 - index for index in range(40)]))
    assert values.iloc[-1] == pytest.approx(0.0)


def test_rsi_reacts_to_a_sudden_drop():
    up = rsi(pd.Series([100.0] * 30))
    crashed = rsi(pd.Series([100.0] * 30 + [70.0]))
    assert crashed.iloc[-1] < up.iloc[-1]


def test_rsi_is_purely_backwards_looking():
    """Changing tomorrow's price must not change today's RSI."""
    rng = np.random.default_rng(6)
    closes = 100 + np.cumsum(rng.normal(0, 1, 120))
    original = rsi(pd.Series(closes))
    changed = list(closes)
    changed[60:] = changed[60:] * 3
    after = rsi(pd.Series(changed))
    np.testing.assert_allclose(
        original.iloc[:60].to_numpy(), after.iloc[:60].to_numpy()
    )


def test_rsi_warm_up_is_empty_rather_than_confidently_extreme():
    """The first `window` rows have no RSI yet.

    An unknown average must not be reported as a strong reading: 100 or 0 during
    the warm-up would look like a real overbought or oversold signal.
    """
    values = rsi(pd.Series([100.0 + index for index in range(40)]))
    assert values.iloc[:RSI_WINDOW].isna().all()
    assert values.iloc[RSI_WINDOW:].notna().all()


def test_rsi_warm_up_stays_empty_on_a_falling_series_too():
    """The warm-up bug hid behind "no losses means 100", so check both shapes."""
    rising = rsi(pd.Series([100.0 + index for index in range(40)]))
    falling = rsi(pd.Series([200.0 - index for index in range(40)]))
    assert rising.iloc[:RSI_WINDOW].isna().all()
    assert falling.iloc[:RSI_WINDOW].isna().all()


@pytest.mark.parametrize("window", [0, 1, -3, 2.5, True])
def test_rsi_rejects_an_unusable_window(window):
    with pytest.raises(ValueError):
        rsi(pd.Series([100.0, 101.0, 102.0]), window=window)


# ---------------------------------------------------------------------------
# Data leakage: the most important part
# ---------------------------------------------------------------------------


def test_features_ignore_tomorrows_price():
    """Row t must not change when only row t+1 is edited."""
    frame = make_frame()
    baseline = add_features(frame)

    edited = frame.copy()
    edited.loc[5, "Close"] = 5000.0
    edited.loc[5, "Volume"] = 99
    after = add_features(edited)

    # Every feature of day 4 (the day before the edit) must be untouched.
    pd.testing.assert_frame_equal(
        baseline.iloc[:5][FEATURE_COLUMNS], after.iloc[:5][FEATURE_COLUMNS]
    )


def test_features_ignore_the_whole_future():
    """Editing everything from day 50 on must not change days before it."""
    frame = make_frame()
    baseline = add_features(frame)

    edited = frame.copy()
    edited.loc[50:, ["Open", "High", "Low", "Close", "Volume"]] *= 7
    after = add_features(edited)

    pd.testing.assert_frame_equal(
        baseline.iloc[:50][FEATURE_COLUMNS], after.iloc[:50][FEATURE_COLUMNS]
    )


def test_features_ignore_appended_future_rows():
    frame = make_frame()
    baseline = add_features(frame)

    future = make_frame(CLOSES + [200.0, 210.0, 220.0])
    longer = add_features(future)

    pd.testing.assert_frame_equal(
        baseline[FEATURE_COLUMNS], longer.iloc[: len(CLOSES)][FEATURE_COLUMNS]
    )


def test_dataset_features_ignore_future_tickers():
    """A second ticker must not change the first ticker's rows."""
    one = build_dataset(make_frame(CLOSES, "AAA.NS"))
    two = build_dataset(two_tickers())
    first = two[two[TICKER_COLUMN] == "AAA.NS"].reset_index(drop=True)
    pd.testing.assert_frame_equal(one.reset_index(drop=True), first, check_dtype=False)


def test_only_the_target_knows_about_tomorrow():
    """The target is the single column that changes with tomorrow's price."""
    frame = make_frame()
    baseline = add_target(add_features(frame))
    edited = frame.copy()
    edited.loc[4, "Close"] = 9999.0
    after = add_target(add_features(edited))

    # The row before the edit keeps its features...
    pd.testing.assert_frame_equal(
        baseline.iloc[:4][FEATURE_COLUMNS], after.iloc[:4][FEATURE_COLUMNS]
    )
    # ...but its target changes, which is exactly the point of the target.
    assert baseline[TARGET_COLUMN].iloc[3] != after[TARGET_COLUMN].iloc[3]


def test_features_do_not_include_the_target_column():
    result = add_features(make_frame())
    assert TARGET_COLUMN not in result.columns


# ---------------------------------------------------------------------------
# The full dataset
# ---------------------------------------------------------------------------


def test_build_dataset_has_the_expected_columns():
    dataset = build_dataset(two_tickers())
    assert list(dataset.columns) == [
        DATE_COLUMN,
        TICKER_COLUMN,
        *FEATURE_COLUMNS,
        TARGET_COLUMN,
    ]


def test_build_dataset_has_no_empty_values():
    dataset = build_dataset(two_tickers())
    assert dataset.isna().sum().sum() == 0


def test_build_dataset_drops_the_warm_up_period():
    single = build_dataset(make_frame())
    two = build_dataset(two_tickers())
    # 20 rows need history and the last day has no target: 30 - 20 - 1.
    assert len(single) == len(CLOSES) - 20 - 1
    assert len(two) == 2 * (len(CLOSES) - 20 - 1)


def test_build_dataset_is_sorted_by_date():
    dataset = build_dataset(two_tickers())
    assert list(dataset[DATE_COLUMN]) == sorted(dataset[DATE_COLUMN])


def test_build_dataset_keeps_both_tickers():
    dataset = build_dataset(two_tickers())
    assert set(dataset[TICKER_COLUMN]) == {"AAA.NS", "BBB.NS"}


def test_build_dataset_works_without_a_ticker_column():
    dataset = build_dataset(make_frame().drop(columns=[TICKER_COLUMN]))
    assert len(dataset) == len(CLOSES) - 20 - 1
    assert dataset[TICKER_COLUMN].isna().all()


def test_build_dataset_drops_rows_with_infinite_features():
    """A zero volume day makes the percentage change infinite, so it is dropped.

    This is the real 2025-03-19 case from the downloaded market data.
    """
    volumes = [1_000_000 + 10 * index for index in range(len(CLOSES))]
    volumes[25] = 0.0
    frame = make_frame(volumes=volumes)

    dataset = build_dataset(frame)
    features = dataset[FEATURE_COLUMNS].to_numpy(dtype=float)

    assert np.isfinite(features).all()
    assert len(dataset) == len(CLOSES) - 20 - 1 - 1


def test_build_dataset_target_matches_the_prices():
    """The target is exactly 'tomorrow's close above today's close'."""
    frame = make_frame()
    dataset = build_dataset(frame)

    ordered = frame.sort_values(DATE_COLUMN).reset_index(drop=True)
    tomorrow = ordered["Close"].shift(-1)
    expected = pd.Series(
        np.where(tomorrow > ordered["Close"], TARGET_UP, TARGET_DOWN),
        index=ordered[DATE_COLUMN],
    )

    actual = dataset.set_index(DATE_COLUMN)[TARGET_COLUMN].sort_index()
    assert list(actual.astype(int)) == list(expected[actual.index].astype(int))


def test_build_dataset_needs_dates():
    with pytest.raises(ValueError, match=DATE_COLUMN):
        build_dataset(make_frame().drop(columns=[DATE_COLUMN]))


def test_build_dataset_needs_prices():
    with pytest.raises(ValueError, match="Close"):
        build_dataset(make_frame().drop(columns=["Close"]))


# ---------------------------------------------------------------------------
# Splitting X and y
# ---------------------------------------------------------------------------


def test_features_and_target_splits_the_table():
    dataset = build_dataset(two_tickers())
    X, y = features_and_target(dataset)
    assert list(X.columns) == FEATURE_COLUMNS
    assert len(X) == len(y) == len(dataset)
    assert set(y) <= {TARGET_DOWN, TARGET_UP}
    assert y.dtype.kind == "i"


def test_features_and_target_reports_a_missing_column():
    dataset = build_dataset(make_frame())
    with pytest.raises(ValueError, match="Missing feature column"):
        features_and_target(dataset, ["Not_A_Column"])


def test_features_and_target_reports_a_missing_target():
    dataset = build_dataset(make_frame()).drop(columns=[TARGET_COLUMN])
    with pytest.raises(ValueError, match=TARGET_COLUMN):
        features_and_target(dataset)
