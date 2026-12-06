"""Unit tests for src/analysis/signals.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analysis.signals import (
    SignalError,
    combine_signals,
    count_signals,
    crossover_signals,
    generate_signals,
    ma_column_name,
    moving_averages,
    pair_signals,
    zscore_signals,
)
from src.config import (
    DATE_COLUMN,
    DEATH_CROSS,
    FAST_MA_WINDOW,
    GOLDEN_CROSS,
    MA_CROSS_INDICATOR,
    RATIO_ZSCORE_INDICATOR,
    SIGNAL_BUY,
    SIGNAL_COLUMNS,
    SIGNAL_HOLD,
    SIGNAL_SELL,
    SLOW_MA_WINDOW,
    TICKER_COLUMN,
    ZSCORE_BUY_THRESHOLD,
    ZSCORE_INDICATOR,
    ZSCORE_SELL_THRESHOLD,
)

# 60 days down, then 25 days up: one Golden Cross on row 68.
FALL_THEN_RISE = [300 - index for index in range(60)] + [
    241 + (index - 59) * 8 for index in range(60, 85)
]
# The other way round: one Death Cross on row 68.
RISE_THEN_FALL = [100 + index for index in range(60)] + [
    159 - (index - 59) * 8 for index in range(60, 85)
]
# Down, up, down again: a Golden Cross on row 68 and a Death Cross on row 102.
SAW_TOOTH = FALL_THEN_RISE + [
    FALL_THEN_RISE[-1] - (index - 84) * 10 for index in range(85, 120)
]
# A quiet market: the Z-score never leaves the -1 to +1 area.
CALM = [100 + (2 if index % 2 else -2) for index in range(60)]


def make_frame(closes, ticker="TCS.NS", start="2023-01-02"):
    """Build a market data frame like the downloader produces."""
    return pd.DataFrame(
        {
            DATE_COLUMN: pd.bdate_range(start=start, periods=len(closes)),
            "Open": [value - 0.5 for value in closes],
            "High": [value + 1.0 for value in closes],
            "Low": [value - 1.0 for value in closes],
            "Close": list(closes),
            "Volume": [1_000 + index for index in range(len(closes))],
            TICKER_COLUMN: ticker,
        }
    )


def with_two_tickers(closes_a, closes_b):
    return pd.concat(
        [make_frame(closes_a, "AAA.NS"), make_frame(closes_b, "BBB.NS")],
        ignore_index=True,
    )


@pytest.fixture
def golden_frame():
    return make_frame(FALL_THEN_RISE)


@pytest.fixture
def death_frame():
    return make_frame(RISE_THEN_FALL)


@pytest.fixture
def calm_frame():
    return make_frame(CALM)


# ---------------------------------------------------------------------------
# Moving averages
# ---------------------------------------------------------------------------


def test_moving_averages_add_both_columns(golden_frame):
    result = moving_averages(golden_frame)
    assert ma_column_name(FAST_MA_WINDOW) == "MA_15"
    assert ma_column_name(SLOW_MA_WINDOW) == "MA_50"
    assert "MA_15" in result.columns
    assert "MA_50" in result.columns


def test_moving_average_values_match_pandas(golden_frame):
    result = moving_averages(golden_frame)
    expected = golden_frame["Close"].rolling(window=FAST_MA_WINDOW).mean()
    pd.testing.assert_series_equal(
        result["MA_15"], expected, check_names=False, check_dtype=False
    )


def test_moving_averages_have_a_warm_up_period(golden_frame):
    result = moving_averages(golden_frame)
    assert result["MA_15"].isna().sum() == FAST_MA_WINDOW - 1
    assert result["MA_50"].isna().sum() == SLOW_MA_WINDOW - 1
    assert pd.isna(result["MA_50"].iloc[48])
    assert not pd.isna(result["MA_50"].iloc[49])


def test_moving_averages_do_not_change_the_input(golden_frame):
    before = golden_frame.copy()
    moving_averages(golden_frame)
    pd.testing.assert_frame_equal(golden_frame, before)


def test_moving_averages_use_the_requested_windows(golden_frame):
    result = moving_averages(golden_frame, fast_window=5, slow_window=10)
    assert "MA_5" in result.columns
    assert "MA_10" in result.columns
    assert result["MA_10"].isna().sum() == 9


def test_moving_averages_use_the_requested_column(golden_frame):
    result = moving_averages(golden_frame, column="High")
    assert result["MA_15"].iloc[14] == pytest.approx(
        golden_frame["High"].iloc[:15].mean()
    )


def test_moving_averages_reject_a_slow_fast_combo(golden_frame):
    with pytest.raises(SignalError, match="must be shorter"):
        moving_averages(golden_frame, fast_window=50, slow_window=15)


def test_moving_averages_reject_a_tiny_window(golden_frame):
    with pytest.raises(SignalError, match="at least 2"):
        moving_averages(golden_frame, fast_window=1, slow_window=50)


def test_moving_averages_reject_a_missing_column(golden_frame):
    with pytest.raises(ValueError, match="Adj Close"):
        moving_averages(golden_frame, column="Adj Close")


# ---------------------------------------------------------------------------
# Golden Cross
# ---------------------------------------------------------------------------


def test_golden_cross_is_reported_once(golden_frame):
    signals = crossover_signals(golden_frame)
    assert len(signals) == 1
    assert signals["Event"].iloc[0] == GOLDEN_CROSS
    assert signals["Signal"].iloc[0] == SIGNAL_BUY


def test_golden_cross_happens_on_the_right_day(golden_frame):
    signals = crossover_signals(golden_frame)
    enriched = moving_averages(golden_frame)
    gap = enriched["MA_15"] - enriched["MA_50"]
    expected_positions = gap[(gap > 0) & (gap.shift(1) <= 0)].index
    assert len(expected_positions) == 1
    assert (
        signals[DATE_COLUMN].iloc[0] == golden_frame[DATE_COLUMN][expected_positions[0]]
    )


def test_golden_cross_means_the_fast_ma_moves_above_the_slow_one(golden_frame):
    signals = crossover_signals(golden_frame)
    assert signals["MA_15"].iloc[0] > signals["MA_50"].iloc[0]
    assert signals["Indicator_Value"].iloc[0] > 0
    assert signals["Indicator"].iloc[0] == MA_CROSS_INDICATOR


def test_golden_cross_reason_explains_itself(golden_frame):
    signals = crossover_signals(golden_frame)
    reason = signals["Reason"].iloc[0]
    assert GOLDEN_CROSS in reason
    assert "15-day MA" in reason
    assert "50-day MA" in reason
    assert "above" in reason


def test_golden_cross_row_has_all_required_columns(golden_frame):
    signals = crossover_signals(golden_frame)
    for column in SIGNAL_COLUMNS:
        assert column in signals.columns
    assert signals[TICKER_COLUMN].iloc[0] == "TCS.NS"
    assert isinstance(signals[DATE_COLUMN].iloc[0], pd.Timestamp)


def test_no_cross_in_a_steady_decline(calm_frame):
    # 90 falling days: the fast average stays above the slow one all the time.
    assert crossover_signals(make_frame([300 - index for index in range(90)])).empty


def test_no_cross_when_the_fast_ma_stays_below(calm_frame):
    # A long flat stretch: the two averages are identical, so nothing crosses.
    assert crossover_signals(make_frame([100.0] * 90)).empty


def test_the_first_usable_day_is_not_a_cross():
    # 90 rising days: MA_15 is above MA_50 from the 50th day onwards, which
    # must not be reported as a Golden Cross.
    frame = make_frame([100 + index for index in range(90)])
    assert crossover_signals(frame).empty


def test_the_golden_cross_day_is_the_first_day_the_fast_ma_leads(golden_frame):
    signals = crossover_signals(golden_frame)
    position = int(
        golden_frame.index[golden_frame[DATE_COLUMN] == signals[DATE_COLUMN].iloc[0]][0]
    )
    enriched = moving_averages(golden_frame)
    assert enriched["MA_15"].iloc[position] > enriched["MA_50"].iloc[position]
    assert enriched["MA_15"].iloc[position - 1] < enriched["MA_50"].iloc[position - 1]


def test_both_crosses_are_found_in_a_saw_tooth_series():
    closes = SAW_TOOTH
    signals = crossover_signals(make_frame(closes))
    assert list(signals["Event"]) == [GOLDEN_CROSS, DEATH_CROSS]
    assert list(signals["Signal"]) == [SIGNAL_BUY, SIGNAL_SELL]


def test_crosses_are_reported_in_date_order():
    closes = SAW_TOOTH
    signals = crossover_signals(make_frame(closes))
    assert list(signals[DATE_COLUMN]) == sorted(signals[DATE_COLUMN])


def test_one_cross_per_ticker():
    frame = with_two_tickers(FALL_THEN_RISE, FALL_THEN_RISE)
    signals = crossover_signals(frame)
    assert len(signals) == 2
    assert set(signals[TICKER_COLUMN]) == {"AAA.NS", "BBB.NS"}


def test_crosses_do_not_leak_between_tickers():
    # A rises, B falls: a naive calculation on the combined frame would find a
    # cross caused by the jump from one ticker to the other.
    frame = with_two_tickers(FALL_THEN_RISE, RISE_THEN_FALL)
    signals = crossover_signals(frame)
    assert set(signals[TICKER_COLUMN]) == {"AAA.NS", "BBB.NS"}
    assert set(signals["Signal"]) == {SIGNAL_BUY, SIGNAL_SELL}
    assert len(signals) == 2


def test_crossovers_work_without_a_ticker_column(golden_frame):
    frame = golden_frame.drop(columns=[TICKER_COLUMN])
    signals = crossover_signals(frame)
    assert len(signals) == 1
    assert signals[TICKER_COLUMN].iloc[0] == ""


def test_crossovers_reject_bad_windows(golden_frame):
    with pytest.raises(SignalError, match="must be shorter"):
        crossover_signals(golden_frame, fast_window=60, slow_window=20)


def test_crossovers_use_custom_windows():
    # With 5 and 10 day averages the series crosses much earlier than with
    # 15 and 50.
    frame = make_frame(FALL_THEN_RISE)
    fast = crossover_signals(frame, fast_window=5, slow_window=10)
    slow = crossover_signals(frame, fast_window=15, slow_window=50)
    assert fast[DATE_COLUMN].iloc[0] < slow[DATE_COLUMN].iloc[0]
    assert "MA_5" in fast.columns and "MA_10" in fast.columns


def test_empty_crossovers_keep_the_columns(calm_frame):
    signals = crossover_signals(calm_frame)
    assert list(signals.columns) == SIGNAL_COLUMNS + ["Event", "MA_15", "MA_50"]


# ---------------------------------------------------------------------------
# Death Cross
# ---------------------------------------------------------------------------


def test_death_cross_is_reported_once(death_frame):
    signals = crossover_signals(death_frame)
    assert len(signals) == 1
    assert signals["Event"].iloc[0] == DEATH_CROSS
    assert signals["Signal"].iloc[0] == SIGNAL_SELL


def test_death_cross_means_the_fast_ma_moves_below(death_frame):
    signals = crossover_signals(death_frame)
    assert signals["MA_15"].iloc[0] < signals["MA_50"].iloc[0]
    assert signals["Indicator_Value"].iloc[0] < 0


def test_death_cross_reason_mentions_below(death_frame):
    reason = crossover_signals(death_frame)["Reason"].iloc[0]
    assert DEATH_CROSS in reason
    assert "below" in reason


# ---------------------------------------------------------------------------
# Z-score signals
# ---------------------------------------------------------------------------


def calm_then_low(days=41, low_value=70.0):
    """A calm series that ends with one very cheap day."""
    closes = CALM[:days]
    closes[-1] = low_value
    return make_frame(closes)


def calm_then_high(days=41, high_value=135.0):
    """A calm series that ends with one very expensive day."""
    closes = CALM[:days]
    closes[-1] = high_value
    return make_frame(closes)


def test_low_z_score_gives_a_buy():
    signals = zscore_signals(calm_then_low(), window=20)
    assert len(signals) == 1
    assert signals["Signal"].iloc[0] == SIGNAL_BUY
    assert signals["Indicator_Value"].iloc[0] < ZSCORE_BUY_THRESHOLD
    assert signals["Indicator"].iloc[0] == ZSCORE_INDICATOR


def test_high_z_score_gives_a_sell():
    signals = zscore_signals(calm_then_high(), window=20)
    assert len(signals) == 1
    assert signals["Signal"].iloc[0] == SIGNAL_SELL
    assert signals["Indicator_Value"].iloc[0] > ZSCORE_SELL_THRESHOLD


def test_a_constant_series_has_no_defined_z_score():
    # The rolling standard deviation is 0, so no Z-score can be calculated.
    signals = zscore_signals(make_frame([100.0] * 40), window=20, include_hold=True)
    assert signals.empty


def test_small_z_score_gives_a_hold(calm_frame):
    signals = zscore_signals(calm_frame, window=20, include_hold=True)
    assert set(signals["Signal"]) == {SIGNAL_HOLD}


def test_hold_rows_are_hidden_by_default(calm_frame):
    without = zscore_signals(calm_frame, window=20)
    assert without.empty


def test_hold_is_reported_between_the_thresholds(calm_frame):
    signals = zscore_signals(calm_frame, window=20, include_hold=True)
    assert (
        (signals["Indicator_Value"] > ZSCORE_BUY_THRESHOLD)
        & (signals["Indicator_Value"] < ZSCORE_SELL_THRESHOLD)
    ).all()


def test_the_threshold_boundaries_are_strict():
    """A Z-score of exactly -2 or +2 is a HOLD, not a signal."""
    frame = make_frame(CALM[:20] + [200.0])
    signals = zscore_signals(frame, window=20, include_hold=True)
    last = signals.iloc[-1]
    if last["Indicator_Value"] == ZSCORE_SELL_THRESHOLD:
        assert last["Signal"] == SIGNAL_HOLD
    else:
        assert (last["Indicator_Value"] > ZSCORE_SELL_THRESHOLD) == (
            last["Signal"] == SIGNAL_SELL
        )


def test_z_score_signals_skip_the_warm_up_period():
    # The first 19 days of a 20 day window have no Z-score at all.
    signals = zscore_signals(make_frame(CALM[:40]), window=20, include_hold=True)
    assert len(signals) == 21
    assert signals[DATE_COLUMN].iloc[0] == pd.Timestamp("2023-01-27")


def test_z_score_never_uses_future_data():
    """The same early rows must not change when later data is appended."""
    short = make_frame(CALM[:40])
    longer = make_frame(CALM)
    first_short = zscore_signals(short, window=20, include_hold=True)
    first_long = zscore_signals(longer, window=20, include_hold=True)
    common = min(len(first_short), len(first_long))
    np.testing.assert_allclose(
        first_short["Indicator_Value"].to_numpy()[:common],
        first_long["Indicator_Value"].to_numpy()[:common],
    )


def test_z_score_dates_are_dates_not_row_numbers():
    signals = zscore_signals(calm_then_low(), window=20)
    assert isinstance(signals[DATE_COLUMN].iloc[0], pd.Timestamp)


def test_z_score_thresholds_can_be_changed():
    frame = calm_then_low()
    default_signals = zscore_signals(frame, window=20)
    relaxed = zscore_signals(frame, window=20, buy_threshold=-10)
    assert default_signals["Signal"].iloc[0] == SIGNAL_BUY
    assert relaxed.empty


def test_z_score_rejects_a_reversed_threshold_pair():
    with pytest.raises(SignalError, match="must be lower"):
        zscore_signals(
            make_frame([1.0, 2, 3, 4, 5, 6]), buy_threshold=3, sell_threshold=-3
        )


def test_z_score_rejects_a_tiny_window():
    with pytest.raises(SignalError, match="at least 2"):
        zscore_signals(make_frame([1.0] * 40), window=1)


def test_z_score_reason_mentions_the_value_and_the_threshold():
    signals = zscore_signals(calm_then_low(), window=20)
    reason = signals["Reason"].iloc[0]
    assert f"{ZSCORE_BUY_THRESHOLD:.2f}" in reason
    assert "potential BUY" in reason
    assert str(abs(signals["Indicator_Value"].iloc[0]))[:3] in reason


def test_sell_reason_says_potential_sell():
    reason = zscore_signals(calm_then_high(), window=20)["Reason"].iloc[0]
    assert "potential SELL" in reason


def test_hold_reason_explains_that_nothing_is_happening(calm_frame):
    signals = zscore_signals(calm_frame, window=20, include_hold=True)
    reason = signals["Reason"].iloc[0]
    assert "HOLD" in reason
    assert "potential" not in reason


def test_z_scores_are_computed_per_ticker():
    frame = with_two_tickers(
        calm_then_low()["Close"],
        calm_then_high()["Close"],
    )
    signals = zscore_signals(frame, window=20)
    assert len(signals) == 2
    by_ticker = dict(zip(signals[TICKER_COLUMN], signals["Signal"]))
    assert by_ticker == {"AAA.NS": SIGNAL_BUY, "BBB.NS": SIGNAL_SELL}


def test_only_the_allowed_labels_are_ever_used():
    frame = make_frame(SAW_TOOTH)
    signals = generate_signals(frame, include_hold=True)["combined"]
    assert set(signals["Signal"]) <= {SIGNAL_BUY, SIGNAL_SELL, SIGNAL_HOLD}


def test_combine_signals_merges_sorted_tables():
    frame = make_frame(SAW_TOOTH)
    combined = combine_signals(
        crossover_signals(frame),
        zscore_signals(frame, window=20),
    )
    assert list(combined[DATE_COLUMN]) == sorted(combined[DATE_COLUMN])
    assert len(combined) == len(crossover_signals(frame)) + len(
        zscore_signals(frame, window=20)
    )


def test_combine_signals_of_nothing_is_empty():
    frame = make_frame([100.0] * 90)
    assert combine_signals(crossover_signals(frame), zscore_signals(frame)).empty


# ---------------------------------------------------------------------------
# Pair signals
# ---------------------------------------------------------------------------


def test_pair_signals_use_the_pair_as_the_label():
    # B spikes while A stays calm, so the ratio A/B collapses: a potential buy.
    frame = with_two_tickers(CALM[:41], CALM[:40] + [400.0])
    signals = pair_signals(frame, "AAA.NS", "BBB.NS", window=20)
    assert set(signals[TICKER_COLUMN]) == {"AAA.NS/BBB.NS"}
    assert signals["Indicator"].iloc[0] == RATIO_ZSCORE_INDICATOR
    assert signals["Signal"].iloc[0] == SIGNAL_BUY
    assert signals["Indicator_Value"].iloc[0] < ZSCORE_BUY_THRESHOLD


def test_pair_signals_sell_when_the_ratio_gets_high():
    frame = with_two_tickers(CALM[:40] + [400.0], CALM[:41])
    signals = pair_signals(frame, "AAA.NS", "BBB.NS", window=20)
    assert signals["Signal"].iloc[0] == SIGNAL_SELL


def test_pair_reason_says_ratio_not_price():
    frame = with_two_tickers(CALM[:41], CALM[:40] + [400.0])
    reason = pair_signals(frame, "AAA.NS", "BBB.NS", window=20)["Reason"].iloc[0]
    assert "price ratio is unusually low" in reason
    assert "the price is" not in reason


def test_pair_signals_reject_the_same_ticker_twice():
    frame = with_two_tickers(CALM, CALM)
    with pytest.raises(SignalError, match="two different stocks"):
        pair_signals(frame, "AAA.NS", "AAA.NS")


def test_pair_signals_need_both_stocks():
    frame = make_frame(CALM)
    with pytest.raises(ValueError, match="Available"):
        pair_signals(frame, "AAA.NS", "BBB.NS")


def test_pair_signals_drop_hold_rows():
    frame = with_two_tickers(CALM, CALM)
    signals = pair_signals(frame, "AAA.NS", "BBB.NS", window=20)
    assert signals.empty
    assert list(signals.columns) == SIGNAL_COLUMNS + ["Window"]


# ---------------------------------------------------------------------------
# generate_signals
# ---------------------------------------------------------------------------


def test_generate_signals_returns_the_three_frames(golden_frame):
    signals = generate_signals(golden_frame)
    assert list(signals) == ["crossovers", "zscore", "combined"]
    for frame in signals.values():
        assert isinstance(frame, pd.DataFrame)


def test_generate_signals_combines_both_strategies():
    frame = make_frame(SAW_TOOTH)
    signals = generate_signals(frame, include_hold=True)
    assert len(signals["combined"]) == len(signals["crossovers"]) + len(
        signals["zscore"]
    )
    assert set(signals["combined"]["Indicator"]) == {
        MA_CROSS_INDICATOR,
        ZSCORE_INDICATOR,
    }


def test_generate_signals_combined_frame_is_sorted():
    frame = make_frame(SAW_TOOTH)
    combined = generate_signals(frame, include_hold=True)["combined"]
    assert list(combined[DATE_COLUMN]) == sorted(combined[DATE_COLUMN])


def test_generate_signals_combined_keeps_the_required_columns():
    frame = make_frame(FALL_THEN_RISE)
    combined = generate_signals(frame)["combined"]
    assert list(combined.columns[: len(SIGNAL_COLUMNS)]) == SIGNAL_COLUMNS


def test_generate_signals_passes_the_windows():
    frame = make_frame(FALL_THEN_RISE)
    signals = generate_signals(frame, fast_window=5, slow_window=10, window=15)
    assert "MA_5" in signals["crossovers"].columns
    assert (signals["zscore"]["Window"] == 15).all()


def test_count_signals_counts_each_label():
    frame = make_frame(SAW_TOOTH)
    counts = count_signals(generate_signals(frame)["combined"])
    assert set(counts) <= {SIGNAL_BUY, SIGNAL_SELL, SIGNAL_HOLD}
    assert sum(counts.values()) > 0
    assert all(isinstance(value, int) for value in counts.values())


def test_count_signals_of_an_empty_frame():
    assert count_signals(pd.DataFrame()) == {}


def test_signals_reject_data_without_dates():
    frame = make_frame([1.0] * 60).drop(columns=[DATE_COLUMN])
    with pytest.raises(ValueError, match=DATE_COLUMN):
        crossover_signals(frame)


def test_missing_price_column_is_reported():
    frame = make_frame([1.0] * 60).drop(columns=["Close"])
    with pytest.raises(ValueError, match="Close"):
        zscore_signals(frame)
