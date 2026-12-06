"""Unit tests for src/backtesting/ and the walk-forward predictions.

The engine is arithmetic, so the tests are arithmetic too: every expected number
is worked out by hand in the comment next to it. The most important ones are the
timing tests, which prove that a position decided today cannot earn today's move
and that every prediction was made by a model trained on earlier days only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtesting import (
    average_summary,
    compare_summaries,
    comparison_table,
    equity_curves,
    extract_trades,
    results_table,
    run_backtest,
    summarize,
    summary_table,
    trades_frame,
    verdict,
)
from src.backtesting.engine import build_action_labels
from src.backtesting.metrics import (
    annualized_return_pct,
    annualized_volatility_pct,
    max_drawdown_pct,
    sharpe_ratio,
    total_return_pct,
)
from src.backtesting.strategy import (
    BUY_AND_HOLD,
    attach_predictions,
    buy_and_hold,
    ml_strategy,
    run_backtests,
)
from src.config import (
    DATE_COLUMN,
    FEATURE_COLUMNS,
    POSITION_CASH,
    POSITION_LONG,
    RANDOM_STATE,
    STARTING_CAPITAL,
    STRATEGY_BUY,
    STRATEGY_EXIT,
    STRATEGY_HOLD_CASH,
    STRATEGY_HOLD_LONG,
    TARGET_COLUMN,
    TARGET_UP,
    TICKER_COLUMN,
    TRADE_FLAT,
    TRADE_LOSS,
    TRADE_WIN,
    TRANSACTION_COST,
)
from src.models.walk_forward import (
    PREDICTION_COLUMN,
    PROBABILITY_COLUMN,
    TRAINED_THROUGH_COLUMN,
    accuracy_of,
    create_model,
    walk_forward_predictions,
)

CAPITAL = 100_000.0


def make_prices(closes, ticker="TCS.NS", start="2024-01-01"):
    """A price frame for one ticker, one row per business day."""
    return pd.DataFrame(
        {
            DATE_COLUMN: pd.bdate_range(start, periods=len(closes)),
            "Close": list(closes),
            TICKER_COLUMN: ticker,
        }
    )


def make_predictions(dates, predictions, prices=None, ticker="TCS.NS"):
    """A prediction frame shaped like walk_forward_predictions() output."""
    return pd.DataFrame(
        {
            DATE_COLUMN: pd.to_datetime(list(dates)),
            TICKER_COLUMN: ticker,
            TARGET_COLUMN: [TARGET_UP] * len(dates),
            PREDICTION_COLUMN: list(predictions),
            PROBABILITY_COLUMN: [0.8 if value == 1 else 0.2 for value in predictions],
            TRAINED_THROUGH_COLUMN: pd.to_datetime(list(dates)) - pd.Timedelta(days=7),
        }
    )


def make_dataset(days=200, tickers=("AAA.NS",), seed=RANDOM_STATE):
    """A learnable dataset: the target is the sign of one feature.

    The Random Forest should reach a high accuracy on it, which lets the tests
    check that the prediction step really learns instead of guessing.
    """
    rng = np.random.default_rng(seed)
    rows = []
    dates = pd.bdate_range("2023-01-02", periods=days)
    for ticker in tickers:
        for date in dates:
            noise = rng.normal(0, 1, len(FEATURE_COLUMNS))
            features = dict(zip(FEATURE_COLUMNS, noise))
            features["Daily_Return_%"] = rng.normal(0, 1) * 3
            rows.append(
                {
                    DATE_COLUMN: date,
                    TICKER_COLUMN: ticker,
                    **features,
                    TARGET_COLUMN: int(features["Daily_Return_%"] > 0),
                }
            )
    return pd.DataFrame(rows)


def make_market_data(days=200, tickers=("AAA.NS",), seed=RANDOM_STATE):
    """Prices that match make_dataset(), so the two can be joined."""
    rng = np.random.default_rng(seed + 1)
    frames = []
    for ticker in tickers:
        dates = pd.bdate_range("2023-01-02", periods=days)
        moves = rng.normal(0.2, 1.5, days)
        closes = 1000 * np.cumprod(1 + moves / 100)
        frames.append(
            pd.DataFrame(
                {
                    DATE_COLUMN: dates,
                    "Open": closes,
                    "High": closes * 1.01,
                    "Low": closes * 0.99,
                    "Close": closes,
                    "Volume": rng.integers(100_000, 1_000_000, days),
                    TICKER_COLUMN: ticker,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# The metrics, worked out by hand
# ---------------------------------------------------------------------------


def test_total_return_is_measured_against_the_starting_capital():
    equity = pd.Series([100_000.0, 110_000.0])
    # (110000 / 100000 - 1) * 100
    assert total_return_pct(equity, 100_000) == pytest.approx(10.0)


def test_annualized_return_uses_calendar_days():
    equity = pd.Series([100_000.0, 200_000.0])
    dates = pd.Series(pd.to_datetime(["2023-01-01", "2024-01-01"]))
    days = (pd.Timestamp("2024-01-01") - pd.Timestamp("2023-01-01")).days
    # Doubling over 365 days: (2) ** (365.25/365) - 1
    expected = (2 ** (365.25 / days) - 1) * 100
    assert days == 365
    assert annualized_return_pct(equity, 100_000, dates) == pytest.approx(expected)
    assert annualized_return_pct(equity, 100_000, dates) == pytest.approx(
        100.0, abs=0.1
    )


def test_annualized_return_annualises_a_short_window():
    equity = pd.Series([100_000.0, 110_000.0])
    dates = pd.Series(pd.to_datetime(["2024-01-01", "2024-07-01"]))
    days = 182
    years = days / 365.25
    expected = ((1.1) ** (1 / years) - 1) * 100
    assert annualized_return_pct(equity, 100_000, dates) == pytest.approx(expected)


def test_annualized_return_is_nan_when_nothing_is_left():
    equity = pd.Series([100_000.0, 0.0])
    dates = pd.Series(pd.to_datetime(["2024-01-01", "2024-07-01"]))
    assert np.isnan(annualized_return_pct(equity, 100_000, dates))


def test_annualized_return_is_nan_on_a_single_day():
    equity = pd.Series([100_000.0])
    assert np.isnan(
        annualized_return_pct(equity, 100_000, pd.Series([pd.Timestamp("2024-01-01")]))
    )


def test_annualized_volatility_scales_the_daily_deviation():
    equity = pd.Series([100.0, 110.0, 100.0, 110.0])
    # Daily returns are +10%, -9.0909%, +10%; the sample deviation of those
    # percentages, times the square root of 252. Reported in percent, like the
    # other metrics, so the figure is large here.
    returns = equity.pct_change().dropna() * 100
    expected = returns.std(ddof=1) * np.sqrt(252)
    assert annualized_volatility_pct(equity) == pytest.approx(expected)
    assert annualized_volatility_pct(equity) > 100


def test_sharpe_is_the_excess_return_over_the_deviation():
    equity = pd.Series([100.0, 101.0, 102.5, 103.0, 105.0])
    returns = equity.pct_change().dropna()
    expected = returns.mean() / returns.std(ddof=1) * np.sqrt(252)
    assert sharpe_ratio(equity, risk_free_rate=0.0) == pytest.approx(expected)


def test_sharpe_drops_when_the_risk_free_rate_rises():
    equity = pd.Series([100.0, 101.0, 102.5, 103.0, 105.0])
    assert sharpe_ratio(equity, 0.05) < sharpe_ratio(equity, 0.0)


def test_the_risk_free_rate_is_treated_as_a_fraction_not_a_percent():
    """A 5% annual risk-free rate must remove a real amount of return.

    src.config.ANNUAL_RISK_FREE_RATE is a fraction, but the returns it is
    compared against are in percent. Subtracting the un-converted fraction would
    understate the deduction 100 times over and flatter every Sharpe ratio, so
    the size of the drop is pinned here rather than just its direction.
    """
    equity = pd.Series(
        100_000.0 * np.cumprod(1 + np.random.default_rng(4).normal(0.0005, 0.01, 300))
    )
    daily_percent = equity.pct_change().dropna() * 100
    expected_drop = (0.05 / 252 * 100) / daily_percent.std(ddof=1) * np.sqrt(252)

    actual_drop = sharpe_ratio(equity, 0.0) - sharpe_ratio(equity, 0.05)

    assert actual_drop == pytest.approx(expected_drop)
    assert actual_drop > 0.01, "the risk-free rate is being applied far too weakly"


def test_sharpe_is_nan_when_the_portfolio_never_moves():
    equity = pd.Series([100.0] * 5)
    assert np.isnan(sharpe_ratio(equity))


def test_max_drawdown_is_the_worst_fall_from_a_peak():
    equity = pd.Series([100.0, 120.0, 90.0, 110.0])
    # Peak 120, trough 90: 90/120 - 1 = -25%
    assert max_drawdown_pct(equity) == pytest.approx(-25.0)


def test_max_drawdown_is_zero_for_a_rising_line():
    assert max_drawdown_pct(pd.Series([100.0, 110.0, 120.0])) == 0.0


def test_summary_holds_every_number_the_assignment_asks_for():
    result = run_backtest(make_prices([100.0, 101.0, 102.0]), pd.Series([1, 1, 1]))
    summary = result["summary"]
    for key in (
        "Final_Portfolio_Value",
        "Total_Return_%",
        "Annualized_Return_%",
        "Annualized_Volatility_%",
        "Sharpe_Ratio",
        "Max_Drawdown_%",
        "Number_Of_Trades",
        "Winning_Trades",
        "Losing_Trades",
        "Win_Rate_%",
    ):
        assert key in summary


def test_summary_rejects_empty_equity():
    with pytest.raises(ValueError, match="equity"):
        summarize(pd.Series(dtype=float))


def test_summary_rejects_a_capital_of_zero():
    with pytest.raises(ValueError, match="capital"):
        summarize(pd.Series([100.0, 110.0]), capital=0)


def test_summary_table_is_one_row_per_metric():
    result = run_backtest(make_prices([100.0, 101.0, 102.0]), pd.Series([1, 1, 1]))
    table = summary_table(result["summary"])
    assert "Metric" in table.columns and "Value" in table.columns
    assert len(table) >= 10


# ---------------------------------------------------------------------------
# The engine, day by day
# ---------------------------------------------------------------------------


def test_always_long_matches_the_price_move():
    """Holding the whole time ends at the last price, minus the entry cost."""
    prices = make_prices([100.0, 110.0])
    result = run_backtest(
        prices, pd.Series([1, 1]), capital=CAPITAL, transaction_cost=0
    )
    # 100000 * 110/100 = 110000
    assert result["summary"]["Final_Portfolio_Value"] == pytest.approx(110_000.0)
    assert result["summary"]["Total_Return_%"] == pytest.approx(10.0)


def test_always_cash_never_moves():
    prices = make_prices([100.0, 500.0, 20.0])
    result = run_backtest(
        prices, pd.Series([0, 0, 0]), capital=CAPITAL, transaction_cost=0
    )
    assert result["summary"]["Final_Portfolio_Value"] == pytest.approx(CAPITAL)
    assert result["summary"]["Number_Of_Trades"] == 0


def test_a_position_cannot_earn_its_own_day():
    """The buy happens at today's close, so it earns tomorrow's move only.

    Prices 100 then 110. The position is set to 1 on day one, so the only
    return it can earn is the 10% from day one to day two, never a 10% gain
    that would need to have bought before day one.
    """
    prices = make_prices([100.0, 110.0])
    result = run_backtest(
        prices, pd.Series([1, 1]), capital=CAPITAL, transaction_cost=0
    )
    assert result["summary"]["Total_Return_%"] == pytest.approx(10.0)
    assert result["history"]["Strategy_Return_%"].iloc[0] == 0.0
    assert result["history"]["Strategy_Return_%"].iloc[1] == pytest.approx(10.0)


def test_a_position_held_through_every_day_matches_the_price():
    """Long from the first close to the last: 100000 * 121/100."""
    prices = make_prices([100.0, 110.0, 121.0])
    result = run_backtest(
        prices, pd.Series([1, 1, 1]), capital=CAPITAL, transaction_cost=0
    )
    assert result["summary"]["Final_Portfolio_Value"] == pytest.approx(121_000.0)


def test_the_last_day_cannot_earn_anything():
    """A position decided at the final close has no tomorrow to earn from.

    Prices 100, 110, 121 with positions 1, 0, 1: the first decision earns the
    100 -> 110 move, the second is already in cash, and the third has no next
    day at all, so the fall from 110 to 121 never touches the portfolio.
    """
    prices = make_prices([100.0, 110.0, 121.0])
    result = run_backtest(
        prices, pd.Series([1, 0, 1]), capital=CAPITAL, transaction_cost=0
    )
    assert result["history"]["Strategy_Return_%"].iloc[-1] == 0.0
    assert result["summary"]["Final_Portfolio_Value"] == pytest.approx(110_000.0)


def test_switching_to_cash_stops_the_money():
    """Sold at the close of day two, so the day-two drop is never suffered."""
    prices = make_prices([100.0, 110.0, 99.0, 50.0])
    result = run_backtest(
        prices, pd.Series([1, 0, 0, 0]), capital=CAPITAL, transaction_cost=0
    )
    assert result["summary"]["Final_Portfolio_Value"] == pytest.approx(110_000.0)


def test_a_position_still_held_earns_the_fall():
    """The mirror image: staying long through day two costs the 10% fall."""
    prices = make_prices([100.0, 110.0, 99.0])
    result = run_backtest(
        prices, pd.Series([1, 1, 0]), capital=CAPITAL, transaction_cost=0
    )
    assert result["summary"]["Final_Portfolio_Value"] == pytest.approx(99_000.0)


def test_costs_are_charged_on_every_change():
    """The entry is charged once; holding to the end is not a second charge.

    1% of 100000 is 1000, so the holding compounds from 99000: 99000 * 1.10.
    """
    prices = make_prices([100.0, 110.0])
    free = run_backtest(prices, pd.Series([1, 1]), capital=CAPITAL, transaction_cost=0)
    costly = run_backtest(
        prices, pd.Series([1, 1]), capital=CAPITAL, transaction_cost=0.01
    )
    assert free["summary"]["Final_Portfolio_Value"] == pytest.approx(110_000.0)
    assert costly["summary"]["Total_Costs"] == pytest.approx(1_000.0)
    assert costly["summary"]["Final_Portfolio_Value"] == pytest.approx(108_900.0)


def test_a_buy_and_a_sell_cost_twice():
    """Entry and exit each cost 1% of the value moved on that day.

    Entry costs 1000, leaving 99000, which grows to 118800 by the exit day.
    The exit pays 1% of 118800 = 1188, so the total paid is 2188.
    """
    prices = make_prices([100.0, 110.0, 120.0])
    result = run_backtest(
        prices, pd.Series([1, 1, 0]), capital=CAPITAL, transaction_cost=0.01
    )
    assert result["summary"]["Total_Costs"] == pytest.approx(2_188.0)
    assert result["summary"]["Final_Portfolio_Value"] == pytest.approx(117_612.0)


def test_starting_in_cash_costs_nothing():
    prices = make_prices([100.0, 110.0, 120.0])
    result = run_backtest(
        prices, pd.Series([0, 0, 0]), capital=CAPITAL, transaction_cost=0.01
    )
    assert result["summary"]["Total_Costs"] == pytest.approx(0.0)


def test_the_equity_curve_starts_at_the_capital():
    prices = make_prices([100.0, 110.0])
    result = run_backtest(
        prices, pd.Series([0, 1]), capital=CAPITAL, transaction_cost=0
    )
    assert result["history"]["Portfolio_Value"].iloc[0] == CAPITAL


def test_drawdown_column_is_zero_or_negative():
    prices = make_prices([100.0, 120.0, 90.0, 130.0])
    result = run_backtest(prices, pd.Series([1, 1, 1, 1]), capital=CAPITAL)
    assert (result["history"]["Drawdown_%"] <= 1e-9).all()


def test_cash_column_is_the_money_sitting_outside_the_market():
    prices = make_prices([100.0, 110.0, 121.0])
    result = run_backtest(
        prices, pd.Series([1, 0, 1]), capital=CAPITAL, transaction_cost=0
    )
    history = result["history"]
    assert history["Cash"].iloc[1] == pytest.approx(history["Portfolio_Value"].iloc[1])
    assert history["Cash"].iloc[0] == 0.0


def test_engine_refuses_to_short():
    prices = make_prices([100.0, 110.0])
    with pytest.raises(ValueError, match="does not short"):
        run_backtest(prices, pd.Series([1, -1]))


def test_engine_refuses_a_value_that_is_not_zero_or_one():
    prices = make_prices([100.0, 110.0])
    with pytest.raises(ValueError, match="0 \\(cash\\) or 1"):
        run_backtest(prices, pd.Series([1, 0.5]))


def test_engine_refuses_missing_values():
    prices = make_prices([100.0, 110.0])
    with pytest.raises(ValueError, match="missing"):
        run_backtest(prices, pd.Series([1, None]))


def test_engine_needs_a_close_column():
    with pytest.raises(ValueError, match="Close"):
        run_backtest(pd.DataFrame({DATE_COLUMN: [1, 2]}), pd.Series([1, 1]))


def test_engine_refuses_a_length_mismatch():
    with pytest.raises(ValueError, match="line up"):
        run_backtest(make_prices([100.0, 110.0]), pd.Series([1, 1, 1]))


def test_engine_needs_at_least_two_days():
    with pytest.raises(ValueError, match="two days"):
        run_backtest(make_prices([100.0]), pd.Series([1]))


def test_engine_refuses_a_non_positive_capital():
    with pytest.raises(ValueError, match="capital"):
        run_backtest(make_prices([100.0, 110.0]), pd.Series([1, 1]), capital=-5)


def test_engine_refuses_an_impossible_cost():
    with pytest.raises(ValueError, match="transaction_cost"):
        run_backtest(
            make_prices([100.0, 110.0]), pd.Series([1, 1]), transaction_cost=1.5
        )


def test_engine_refuses_a_missing_date_column():
    prices = make_prices([100.0, 110.0]).drop(columns=[DATE_COLUMN])
    with pytest.raises(ValueError, match=DATE_COLUMN):
        run_backtest(prices, pd.Series([1, 1]))


def test_engine_refuses_a_missing_price():
    prices = make_prices([100.0, 110.0])
    prices.loc[1, "Close"] = None
    with pytest.raises(ValueError, match="missing"):
        run_backtest(prices, pd.Series([1, 1]))


# ---------------------------------------------------------------------------
# The action labels
# ---------------------------------------------------------------------------


def test_action_labels_follow_the_rule():
    labels = build_action_labels(pd.Series([1, 1, 0, 0, 1]))
    assert list(labels) == [
        STRATEGY_BUY,
        STRATEGY_HOLD_LONG,
        STRATEGY_EXIT,
        STRATEGY_HOLD_CASH,
        STRATEGY_BUY,
    ]


def test_the_first_day_is_a_buy_when_the_prediction_is_one():
    assert build_action_labels(pd.Series([1]))[0] == STRATEGY_BUY


def test_the_first_day_is_holding_cash_when_the_prediction_is_zero():
    assert build_action_labels(pd.Series([0]))[0] == STRATEGY_HOLD_CASH


def test_only_four_actions_are_produced():
    labels = build_action_labels(pd.Series([0, 1, 1, 0, 0, 1]))
    assert set(labels) <= {
        STRATEGY_BUY,
        STRATEGY_HOLD_LONG,
        STRATEGY_EXIT,
        STRATEGY_HOLD_CASH,
    }


def test_history_labels_match_the_predictions():
    prices = make_prices([100.0, 101.0, 102.0, 103.0])
    result = run_backtest(prices, pd.Series([1, 1, 0, 1]))
    assert list(result["history"]["Action"]) == [
        STRATEGY_BUY,
        STRATEGY_HOLD_LONG,
        STRATEGY_EXIT,
        STRATEGY_BUY,
    ]


# ---------------------------------------------------------------------------
# The trade log
# ---------------------------------------------------------------------------


def test_one_round_trip_is_one_trade():
    """Entry on day one and exit on day three is a single trade, not two."""
    prices = make_prices([100.0, 110.0, 120.0])
    result = run_backtest(
        prices, pd.Series([1, 1, 0]), capital=CAPITAL, transaction_cost=0
    )
    trades = result["trades"]
    assert len(trades) == 1
    assert trades["Outcome"].iloc[0] == TRADE_WIN
    assert trades["Return_%"].iloc[0] == pytest.approx(20.0)
    assert trades["PnL"].iloc[0] == pytest.approx(20_000.0)


def test_a_losing_trade_is_marked_as_a_loss():
    prices = make_prices([100.0, 90.0, 90.0])
    result = run_backtest(
        prices, pd.Series([1, 1, 0]), capital=CAPITAL, transaction_cost=0
    )
    trades = result["trades"]
    assert len(trades) == 1
    assert trades["Outcome"].iloc[0] == TRADE_LOSS
    assert trades["Return_%"].iloc[0] == pytest.approx(-10.0)


def test_a_flat_trade_is_marked_as_breakeven():
    prices = make_prices([100.0, 100.0, 100.0])
    result = run_backtest(
        prices, pd.Series([1, 1, 0]), capital=CAPITAL, transaction_cost=0
    )
    assert result["trades"]["Outcome"].iloc[0] == TRADE_FLAT


def test_days_held_counts_the_nights_between():
    prices = make_prices([100.0, 101.0, 102.0, 103.0, 104.0])
    result = run_backtest(prices, pd.Series([1, 1, 1, 1, 0]), capital=CAPITAL)
    assert result["trades"]["Days_Held"].iloc[0] == 4


def test_a_trade_open_at_the_end_is_closed_and_counted():
    """Buy and Hold never sells, so the run ends with the trade still open."""
    prices = make_prices([100.0, 110.0, 121.0])
    result = run_backtest(prices, pd.Series([1, 1, 1]), capital=CAPITAL)
    trades = result["trades"]
    assert len(trades) == 1
    assert bool(trades["Closed_At_End"].iloc[0]) is True
    assert trades["Outcome"].iloc[0] == TRADE_WIN
    assert result["summary"]["Number_Of_Trades"] == 1
    assert result["summary"]["Winning_Trades"] == 1


def test_an_open_trade_can_be_left_out_of_the_win_rate():
    prices = make_prices([100.0, 110.0, 121.0])
    result = run_backtest(
        prices, pd.Series([1, 1, 1]), capital=CAPITAL, close_open=False
    )
    summary = result["summary"]
    assert summary["Number_Of_Trades"] == 1
    assert summary["Winning_Trades"] == 0
    assert np.isnan(summary["Win_Rate_%"])
    assert summary["Open_Trades"] == 1


def test_the_win_rate_is_the_share_of_winners():
    # Up, down, up: two winning trades and one losing trade.
    prices = make_prices([100.0, 110.0, 90.0, 100.0, 110.0, 100.0])
    result = run_backtest(prices, pd.Series([1, 0, 1, 0, 1, 0]), capital=CAPITAL)
    summary = result["summary"]
    assert summary["Number_Of_Trades"] == 3
    assert summary["Winning_Trades"] + summary["Losing_Trades"] == 3
    assert summary["Win_Rate_%"] == pytest.approx(
        summary["Winning_Trades"] / summary["Number_Of_Trades"] * 100
    )


def test_no_trades_gives_an_empty_log():
    prices = make_prices([100.0, 110.0])
    result = run_backtest(prices, pd.Series([0, 0]))
    assert result["trades"].empty
    assert result["summary"]["Number_Of_Trades"] == 0
    assert np.isnan(result["summary"]["Win_Rate_%"])


def test_the_profit_of_a_trade_includes_both_costs():
    prices = make_prices([100.0, 110.0, 121.0])
    result = run_backtest(
        prices, pd.Series([1, 1, 0]), capital=CAPITAL, transaction_cost=0.01
    )
    # Price return is +21%, but 2% of the money went on costs.
    assert result["trades"]["Return_%"].iloc[0] < 21.0
    assert result["trades"]["Return_%"].iloc[0] > 15.0


def test_extract_trades_needs_the_engine_columns():
    with pytest.raises(KeyError):
        extract_trades(pd.DataFrame({"Close": [1.0, 2.0]}))


# ---------------------------------------------------------------------------
# The ML strategy
# ---------------------------------------------------------------------------


def test_prediction_one_holds_the_stock():
    prices = make_prices([100.0, 110.0, 121.0])
    predictions = make_predictions(prices[DATE_COLUMN], [1, 1, 1])
    result = ml_strategy(prices, predictions, capital=CAPITAL, transaction_cost=0)
    # Always long, so the portfolio simply follows the price: 100000 * 121/100.
    assert result["summary"]["Final_Portfolio_Value"] == pytest.approx(121_000.0)
    assert result["summary"]["Time_In_Market_%"] == 100.0


def test_prediction_zero_holds_the_cash():
    prices = make_prices([100.0, 110.0, 121.0])
    predictions = make_predictions(prices[DATE_COLUMN], [0, 0, 0])
    result = ml_strategy(prices, predictions, capital=CAPITAL, transaction_cost=0)
    assert result["summary"]["Final_Portfolio_Value"] == pytest.approx(CAPITAL)
    assert result["summary"]["Days_In_Cash"] == 3
    assert result["summary"]["Days_In_Market"] == 0


def test_the_position_is_exactly_the_prediction():
    prices = make_prices([100.0, 110.0, 121.0, 133.1])
    predictions = make_predictions(prices[DATE_COLUMN], [1, 0, 1, 1])
    result = ml_strategy(prices, predictions, capital=CAPITAL, transaction_cost=0)
    assert list(result["history"]["Position"]) == [1, 0, 1, 1]
    assert list(result["history"]["Prediction"]) == [1, 0, 1, 1]


def test_the_strategy_records_its_direction_accuracy():
    prices = make_prices([100.0, 110.0, 121.0, 133.1])
    predictions = make_predictions(prices[DATE_COLUMN], [1, 1, 1, 1])
    result = ml_strategy(prices, predictions, capital=CAPITAL)
    # make_predictions says the target is always 1.
    assert result["summary"]["Prediction_Accuracy_%"] == 100.0
    assert result["summary"]["Correct_Up_Days"] == 4


def test_the_strategy_keeps_the_prediction_columns():
    prices = make_prices([100.0, 110.0])
    predictions = make_predictions(prices[DATE_COLUMN], [1, 0])
    result = ml_strategy(prices, predictions, capital=CAPITAL)
    history = result["history"]
    for column in (PREDICTION_COLUMN, PROBABILITY_COLUMN, TARGET_COLUMN):
        assert column in history.columns


def test_attach_predictions_keeps_only_the_days_with_a_prediction():
    prices = make_prices([100.0, 110.0, 121.0])
    predictions = make_predictions(prices[DATE_COLUMN][:2], [1, 0])
    frame = attach_predictions(prices, predictions)
    assert len(frame) == 2


def test_attach_predictions_needs_the_prediction_column():
    prices = make_prices([100.0, 110.0])
    with pytest.raises(ValueError, match=PREDICTION_COLUMN):
        attach_predictions(prices, prices)


def test_attach_predictions_complains_when_nothing_matches():
    prices = make_prices([100.0, 110.0], start="2024-01-01")
    other = make_predictions(pd.bdate_range("2030-01-01", periods=2), [1, 1])
    other[DATE_COLUMN] = pd.to_datetime(other[DATE_COLUMN])
    with pytest.raises(ValueError, match="No day in common"):
        attach_predictions(prices, other)


# ---------------------------------------------------------------------------
# Buy and hold
# ---------------------------------------------------------------------------


def test_buy_and_hold_ends_at_the_last_price():
    prices = make_prices([100.0, 110.0, 121.0])
    result = buy_and_hold(prices, capital=CAPITAL, transaction_cost=0)
    # 100000 * 121/100
    assert result["summary"]["Final_Portfolio_Value"] == pytest.approx(121_000.0)
    assert result["summary"]["Time_In_Market_%"] == 100.0


def test_buy_and_hold_pays_the_entry_cost_once():
    prices = make_prices([100.0, 110.0, 121.0])
    result = buy_and_hold(prices, capital=CAPITAL, transaction_cost=0.01)
    # One purchase of 100000 at 1% = 1000 rupees, and nothing after that.
    assert result["summary"]["Total_Costs"] == pytest.approx(1_000.0)


def test_buy_and_hold_is_a_single_trade():
    prices = make_prices([100.0, 110.0, 121.0])
    result = buy_and_hold(prices, capital=CAPITAL, transaction_cost=0)
    assert result["summary"]["Number_Of_Trades"] == 1


def test_buy_and_hold_matches_the_strategy_when_it_always_predicts_one():
    prices = make_prices([100.0, 110.0, 121.0, 133.1])
    predictions = make_predictions(prices[DATE_COLUMN], [1, 1, 1, 1])
    strategy = ml_strategy(prices, predictions, capital=CAPITAL, transaction_cost=0.01)
    benchmark = buy_and_hold(prices, capital=CAPITAL, transaction_cost=0.01)
    assert strategy["summary"]["Final_Portfolio_Value"] == pytest.approx(
        benchmark["summary"]["Final_Portfolio_Value"]
    )


def test_buy_and_hold_can_lose_money():
    prices = make_prices([100.0, 90.0, 80.0])
    result = buy_and_hold(prices, capital=CAPITAL, transaction_cost=0)
    assert result["summary"]["Total_Return_%"] == pytest.approx(-20.0)
    assert result["summary"]["Losing_Trades"] == 1


# ---------------------------------------------------------------------------
# The comparison
# ---------------------------------------------------------------------------


def test_comparison_table_has_one_row_per_metric():
    prices = make_prices([100.0, 110.0, 121.0])
    predictions = make_predictions(prices[DATE_COLUMN], [1, 0, 1])
    table = comparison_table(
        {
            "ML Strategy": ml_strategy(prices, predictions, capital=CAPITAL)["summary"],
            BUY_AND_HOLD: buy_and_hold(prices, capital=CAPITAL)["summary"],
        }
    )
    assert list(table.columns) == ["Metric", "ML Strategy", BUY_AND_HOLD]
    assert (table["Metric"] == "Total Return %").any()
    assert table["Metric"].is_unique


def test_comparison_table_needs_a_summary():
    with pytest.raises(ValueError, match="no summary"):
        comparison_table({})


def test_average_summary_averages_the_numbers():
    summaries = {
        "A": {"Total_Return_%": 10.0, "Sharpe_Ratio": 1.0, "Total_Costs": 100.0},
        "B": {"Total_Return_%": -6.0, "Sharpe_Ratio": 0.0, "Total_Costs": 300.0},
    }
    average = average_summary(summaries)
    assert average["Total_Return_%"] == pytest.approx(2.0)
    assert average["Sharpe_Ratio"] == pytest.approx(0.5)
    assert average["Total_Costs"] == pytest.approx(200.0)


def test_average_summary_ignores_missing_numbers():
    average = average_summary({"A": {"Total_Return_%": 10.0}, "B": {}})
    assert average["Total_Return_%"] == pytest.approx(10.0)
    assert np.isnan(average["Sharpe_Ratio"])


def test_compare_summaries_names_the_winner():
    prices = make_prices([100.0, 110.0, 121.0])
    benchmark = buy_and_hold(prices, capital=CAPITAL, transaction_cost=0)["summary"]
    good = dict(benchmark, **{"Total_Return_%": 50.0})
    result = compare_summaries(good, benchmark)
    assert result["winners"]["Total_Return_%"] == "ML Strategy"
    assert result["ml_wins"] >= 1


def test_a_smaller_drawdown_counts_as_winning():
    flat = {"Max_Drawdown_%": -10.0}
    deep = {"Max_Drawdown_%": -40.0}
    assert compare_summaries(flat, deep)["winners"]["Max_Drawdown_%"] == "ML Strategy"


def test_equal_numbers_are_a_tie():
    same = {"Total_Return_%": 5.0}
    result = compare_summaries(same, dict(same))
    assert result["winners"]["Total_Return_%"] == "tie"


def test_verdict_mentions_both_returns():
    prices = make_prices([100.0, 110.0, 121.0])
    benchmark = buy_and_hold(prices, capital=CAPITAL)["summary"]
    strategy = ml_strategy(
        prices, make_predictions(prices[DATE_COLUMN], [1, 0, 1]), capital=CAPITAL
    )["summary"]
    sentence = verdict(strategy, benchmark)
    assert "Total return" in sentence
    assert "Buy & Hold" in sentence


def test_results_table_has_a_row_per_ticker():
    results = {
        "TCS.NS": run_backtest(make_prices([100.0, 110.0]), pd.Series([1, 1])),
        "INFY.NS": run_backtest(make_prices([100.0, 90.0]), pd.Series([1, 1])),
    }
    table = results_table(results, "ML Strategy")
    assert list(table["Ticker"]) == ["INFY.NS", "TCS.NS"]
    assert "Total_Return_%" in table.columns


def test_equity_curves_are_stacked():
    results = {
        "TCS.NS": run_backtest(make_prices([100.0, 110.0]), pd.Series([1, 1])),
        "INFY.NS": run_backtest(make_prices([100.0, 90.0]), pd.Series([1, 1])),
    }
    curves = equity_curves(results, "ML Strategy")
    assert len(curves) == 4
    assert set(curves["Strategy"]) == {"ML Strategy"}
    assert set(curves[TICKER_COLUMN]) == {"TCS.NS", "INFY.NS"}


def test_trades_frame_is_empty_without_trades():
    results = {"TCS.NS": run_backtest(make_prices([100.0, 110.0]), pd.Series([0, 0]))}
    assert trades_frame(results, "ML Strategy").empty


def test_trades_frame_collects_every_trade():
    results = {
        "TCS.NS": run_backtest(
            make_prices([100.0, 110.0, 100.0, 100.0]), pd.Series([1, 1, 0, 1])
        )
    }
    frame = trades_frame(results, "ML Strategy")
    assert len(frame) == 2
    assert frame["Strategy"].iloc[0] == "ML Strategy"
    assert frame[TICKER_COLUMN].iloc[0] == "TCS.NS"


# ---------------------------------------------------------------------------
# Walk-forward predictions: no future data
# ---------------------------------------------------------------------------


def test_every_prediction_uses_only_earlier_days():
    """The claim the whole strategy rests on, checked directly."""
    predictions = walk_forward_predictions(
        make_dataset(days=250), min_train_rows=80, refit_every=10
    )
    assert (predictions[TRAINED_THROUGH_COLUMN] < predictions[DATE_COLUMN]).all()


def test_predictions_cover_the_days_after_the_training_period():
    predictions = walk_forward_predictions(
        make_dataset(days=250), min_train_rows=80, refit_every=10
    )
    assert predictions[DATE_COLUMN].min() > pd.Timestamp("2023-01-02")
    assert len(predictions) > 100


def test_predictions_are_only_zero_or_one():
    predictions = walk_forward_predictions(
        make_dataset(days=250), min_train_rows=80, refit_every=10
    )
    assert set(predictions[PREDICTION_COLUMN]) <= {0, 1}


def test_probabilities_sit_between_zero_and_one():
    predictions = walk_forward_predictions(
        make_dataset(days=250), min_train_rows=80, refit_every=10
    )
    values = predictions[PROBABILITY_COLUMN]
    assert values.between(0, 1).all()


def test_the_model_actually_learns_the_learnable_dataset():
    predictions = walk_forward_predictions(
        make_dataset(days=250), min_train_rows=120, refit_every=20
    )
    assert accuracy_of(predictions) > 60.0


def test_changing_the_future_does_not_change_past_predictions():
    """The strongest leakage test: rewrite the last days, compare the first."""
    dataset = make_dataset(days=250)
    first = walk_forward_predictions(
        dataset, min_train_rows=80, refit_every=20, predict_from="2023-06-01"
    )

    edited = dataset.copy()
    late = edited[DATE_COLUMN] > pd.Timestamp("2023-11-01")
    edited.loc[late, "Daily_Return_%"] = 99.0
    edited.loc[late, TARGET_COLUMN] = 1
    second = walk_forward_predictions(
        edited, min_train_rows=80, refit_every=20, predict_from="2023-06-01"
    )

    early = second[second[DATE_COLUMN] < pd.Timestamp("2023-11-01")].reset_index(
        drop=True
    )
    wanted = first[first[DATE_COLUMN] < pd.Timestamp("2023-11-01")].reset_index(
        drop=True
    )
    assert len(early) == len(wanted) > 0
    pd.testing.assert_series_equal(early[PREDICTION_COLUMN], wanted[PREDICTION_COLUMN])


def test_predict_from_skips_the_earlier_days():
    dataset = make_dataset(days=250)
    everything = walk_forward_predictions(dataset, min_train_rows=80, refit_every=20)
    late = walk_forward_predictions(
        dataset, min_train_rows=80, refit_every=20, predict_from="2023-10-01"
    )
    assert late[DATE_COLUMN].min() >= pd.Timestamp("2023-10-01")
    assert len(late) < len(everything)


def test_the_caller_model_is_left_untrained():
    model = create_model()
    walk_forward_predictions(
        make_dataset(days=250), model=model, min_train_rows=80, refit_every=20
    )
    from sklearn.exceptions import NotFittedError

    with pytest.raises(NotFittedError):
        model.predict(np.zeros((1, len(FEATURE_COLUMNS))))


def test_walk_forward_needs_enough_data():
    with pytest.raises(ValueError, match="nothing is left"):
        walk_forward_predictions(make_dataset(days=60), min_train_rows=80)


def test_walk_forward_rejects_a_zero_refit():
    with pytest.raises(ValueError, match="refit_every"):
        walk_forward_predictions(
            make_dataset(days=250), min_train_rows=80, refit_every=0
        )


def test_walk_forward_needs_the_target_column():
    with pytest.raises(ValueError, match=TARGET_COLUMN):
        walk_forward_predictions(
            make_dataset(days=250).drop(columns=[TARGET_COLUMN]), min_train_rows=80
        )


def test_walk_forward_reports_an_impossible_minimum():
    """A start date past the data must say which date it could not honour."""
    with pytest.raises(ValueError, match="2030-01-01"):
        walk_forward_predictions(
            make_dataset(days=250), min_train_rows=80, predict_from="2030-01-01"
        )


def test_create_model_knows_both_project_models():
    """The logistic model is a scaler plus classifier, so check its last step."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    assert isinstance(create_model("random_forest"), RandomForestClassifier)
    logistic = create_model("logistic_regression")
    assert isinstance(logistic, Pipeline)
    assert isinstance(logistic.steps[-1][1], LogisticRegression)


def test_create_model_refuses_an_unknown_name():
    with pytest.raises(ValueError, match="Unknown model"):
        create_model("magic")


# ---------------------------------------------------------------------------
# The whole thing, end to end
# ---------------------------------------------------------------------------


def test_run_backtests_returns_both_strategies():
    dataset = make_dataset(days=250, tickers=("AAA.NS", "BBB.NS"))
    prices = make_market_data(days=250, tickers=("AAA.NS", "BBB.NS"))
    report = run_backtests(
        dataset, prices, min_train_rows=100, refit_every=20, test_size=0.2
    )
    assert set(report["ml"]) == {"AAA.NS", "BBB.NS"}
    assert set(report["buy_hold"]) == {"AAA.NS", "BBB.NS"}
    assert report["days"] > 10
    assert 0 <= report["accuracy_pct"] <= 100


def test_run_backtests_uses_the_same_days_for_both_strategies():
    dataset = make_dataset(days=250)
    prices = make_market_data(days=250)
    report = run_backtests(
        dataset, prices, min_train_rows=100, refit_every=20, test_size=0.2
    )
    for ticker in report["ml"]:
        assert len(report["ml"][ticker]["history"]) == len(
            report["buy_hold"][ticker]["history"]
        )


def test_run_backtests_starts_with_the_configured_capital():
    dataset = make_dataset(days=250)
    prices = make_market_data(days=250)
    report = run_backtests(
        dataset, prices, min_train_rows=100, refit_every=20, capital=50_000
    )
    summary = report["ml"]["AAA.NS"]["summary"]
    assert summary["Starting_Capital"] == 50_000


def test_run_backtests_rejects_an_unknown_ticker():
    dataset = make_dataset(days=250)
    prices = make_market_data(days=250)
    with pytest.raises(ValueError, match="No predictions for"):
        run_backtests(
            dataset,
            prices,
            min_train_rows=100,
            refit_every=20,
            tickers=["ZZZ.NS"],
        )


def test_run_backtests_can_use_logistic_regression():
    dataset = make_dataset(days=250)
    prices = make_market_data(days=250)
    report = run_backtests(
        dataset,
        prices,
        model=create_model("logistic_regression"),
        min_train_rows=100,
        refit_every=20,
    )
    assert "AAA.NS" in report["ml"]


def test_the_strategy_never_shorts():
    dataset = make_dataset(days=250, tickers=("AAA.NS",))
    prices = make_market_data(days=250, tickers=("AAA.NS",))
    report = run_backtests(dataset, prices, min_train_rows=100, refit_every=20)
    positions = report["ml"]["AAA.NS"]["history"]["Position"]
    assert set(positions) <= {POSITION_CASH, POSITION_LONG}


def test_a_rising_market_does_not_make_the_strategy_break():
    """A steady 1% climb compounds over the 59 day-to-day moves it contains."""
    closes = [100.0 * 1.01**day for day in range(60)]
    result = run_backtest(make_prices(closes), pd.Series([1] * 60), transaction_cost=0)
    expected = (1.01**59 - 1) * 100
    assert result["summary"]["Final_Portfolio_Value"] == pytest.approx(
        100_000.0 * 1.01**59
    )
    assert result["summary"]["Total_Return_%"] == pytest.approx(expected)
    assert result["summary"]["Total_Return_%"] == pytest.approx(79.87, abs=0.01)


def test_the_risk_free_rate_moves_the_sharpe_ratio():
    """A positive risk-free rate must lower the Sharpe ratio."""
    prices = make_prices([100.0, 110.0, 99.0, 121.0])
    positions = pd.Series([1, 1, 1, 1])
    free = run_backtest(prices, positions, capital=CAPITAL, transaction_cost=0)
    risky = run_backtest(
        prices, positions, capital=CAPITAL, transaction_cost=0, risk_free_rate=0.10
    )
    assert risky["summary"]["Sharpe_Ratio"] < free["summary"]["Sharpe_Ratio"]


def test_run_backtests_passes_the_risk_free_rate_through():
    dataset = make_dataset(days=250, tickers=("AAA.NS",))
    prices = make_market_data(days=250, tickers=("AAA.NS",))
    report = run_backtests(
        dataset, prices, tickers=("AAA.NS",), min_train_rows=80, risk_free_rate=0.10
    )
    for name in ("AAA.NS",):
        frame = report["ml"][name]["history"][[DATE_COLUMN, "Close"]]
        free = buy_and_hold(frame, capital=CAPITAL, transaction_cost=0.001)
        assert (
            report["buy_hold"][name]["summary"]["Sharpe_Ratio"]
            < free["summary"]["Sharpe_Ratio"]
        )


def test_the_default_cost_is_ten_basis_points():
    assert TRANSACTION_COST == 0.001
    assert STARTING_CAPITAL == 100_000.0
