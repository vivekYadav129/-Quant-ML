"""The simulation: turn a daily position into money, day by day.

Rules of the simulation, all of them plain English:

1. The portfolio starts with `capital` rupees and no stock.
2. A prediction for day D is made at the close of day D, using only data from
   day D and earlier. So the stock bought at that close can only earn the move
   from D to D+1. Nothing is bought earlier than it could have been.
3. Position 1 means the whole money is in the stock, position 0 means all of it
   is in the cash. There is no leverage and no short selling.
4. Every change of position costs `transaction_cost` of the traded amount, the
   same as a broker would charge. A strategy that trades every day and pays
   nothing looks far too good, which is why the cost is on by default.
5. A trade that is still open on the last day is marked to market at that day's
   close, so the money in it is always counted.

    from src.backtesting.engine import run_backtest

    result = run_backtest(prices, positions)
    print(result["summary"]["Final_Portfolio_Value"])
"""

from __future__ import annotations

import pandas as pd

from src.backtesting.metrics import (
    DRAWDOWN_SERIES_COLUMN,
    EQUITY_COLUMN,
    TRADE_OUTCOME_COLUMN,
    TRADE_PNL_COLUMN,
    TRADE_RETURN_COLUMN,
    drawdown_series,
    summarize,
)
from src.config import (
    ANNUAL_RISK_FREE_RATE,
    DATE_COLUMN,
    POSITION_CASH,
    POSITION_LONG,
    STARTING_CAPITAL,
    STRATEGY_BUY,
    STRATEGY_EXIT,
    STRATEGY_HOLD_CASH,
    STRATEGY_HOLD_LONG,
    TRADE_FLAT,
    TRADE_LOSS,
    TRADE_WIN,
    TRADING_DAYS_PER_YEAR,
    TRANSACTION_COST,
)
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

CLOSE_COLUMN = "Close"
POSITION_COLUMN = "Position"
ACTION_COLUMN = "Action"
PRICE_RETURN_COLUMN = "Price_Return_%"
POSITION_RETURN_COLUMN = "Strategy_Return_%"
COST_COLUMN = "Cost_Rate"
COST_PAID_COLUMN = "Cost_Paid"
CASH_COLUMN = "Cash"
TOTAL_COST_COLUMN = "Total_Costs"

# The columns the daily table of the simulation always carries.
BACKTEST_COLUMNS = [
    DATE_COLUMN,
    CLOSE_COLUMN,
    POSITION_COLUMN,
    ACTION_COLUMN,
    PRICE_RETURN_COLUMN,
    POSITION_RETURN_COLUMN,
    COST_COLUMN,
    COST_PAID_COLUMN,
    CASH_COLUMN,
    EQUITY_COLUMN,
    DRAWDOWN_SERIES_COLUMN,
]

TRADE_COLUMNS = [
    "Entry_Date",
    "Exit_Date",
    "Days_Held",
    "Entry_Price",
    "Exit_Price",
    TRADE_RETURN_COLUMN,
    TRADE_PNL_COLUMN,
    TRADE_OUTCOME_COLUMN,
    "Closed_At_End",
]


def _check_prices(prices: pd.DataFrame, close_column: str) -> pd.Series:
    """Return the closing prices as numbers, checking they exist and are usable."""
    if close_column not in prices.columns:
        raise ValueError(f"Column '{close_column}' is needed to simulate a strategy.")
    values = pd.to_numeric(prices[close_column], errors="coerce")
    if values.isna().any():
        raise ValueError(f"Column '{close_column}' holds missing values.")
    if (values <= 0).any():
        raise ValueError(f"Column '{close_column}' must hold positive prices.")
    return values.reset_index(drop=True)


def _check_positions(positions: pd.Series) -> pd.Series:
    """Return the positions as 0/1 numbers, checking nothing else slipped in."""
    values = pd.to_numeric(positions, errors="coerce")
    if values.isna().any():
        raise ValueError("The position column holds missing values.")
    if not values.isin([POSITION_CASH, POSITION_LONG]).all():
        found = sorted(set(values.unique()) - {POSITION_CASH, POSITION_LONG})
        raise ValueError(
            f"Positions must be 0 (cash) or 1 (long), found {found}. This engine "
            "does not short and does not borrow."
        )
    return values.astype(int).reset_index(drop=True)


def build_action_labels(positions: pd.Series) -> pd.Series:
    """Name what the portfolio does each day.

    ```
    0 -> 1   BUY         buying at today's close
    1 -> 1   HOLD_LONG   staying in the stock
    1 -> 0   EXIT        selling at today's close
    0 -> 0   HOLD_CASH   staying in the cash
    ```

    The very first day counts as a BUY or a HOLD_CASH, because the portfolio
    starts with no stock.
    """
    current = pd.to_numeric(positions).astype(int).reset_index(drop=True)
    previous = current.shift(1).fillna(POSITION_CASH).astype(int)

    labels = []
    for was, now in zip(previous, current):
        if now == POSITION_LONG and was == POSITION_CASH:
            labels.append(STRATEGY_BUY)
        elif now == POSITION_LONG:
            labels.append(STRATEGY_HOLD_LONG)
        elif was == POSITION_LONG:
            labels.append(STRATEGY_EXIT)
        else:
            labels.append(STRATEGY_HOLD_CASH)
    return pd.Series(labels, dtype=object)


def _outcome_of(return_pct: float) -> str:
    """WIN, LOSS or BREAKEVEN for one finished round trip."""
    if return_pct > 1e-9:
        return TRADE_WIN
    if return_pct < -1e-9:
        return TRADE_LOSS
    return TRADE_FLAT


def extract_trades(
    history: pd.DataFrame,
    capital: float = STARTING_CAPITAL,
    close_open: bool = True,
) -> pd.DataFrame:
    """Turn the daily positions into a list of round trips.

    A trade opens when the position goes to 1 and closes when it goes back to 0.
    Its profit is the change in portfolio value between the day before it opened
    and the day it closed, so the entry and exit costs are inside the number.

    A trade still open on the last day is closed at that day's close when
    `close_open` is True, and flagged in Closed_At_End. Doing so makes the win
    rate comparable between strategies: Buy and Hold, which never sells, still
    ends up with one finished round trip. With `close_open` False the trade keeps
    an empty Outcome and is left out of the win rate instead.

    Args:
        history: The daily table produced by run_backtest().
        capital: Starting money, used for a trade that opens on day one.
        close_open: Whether to close a still open trade at the final price.

    Returns:
        A frame with TRADE_COLUMNS, empty when there were no trades.
    """
    frame = history.reset_index(drop=True)
    equity = frame[EQUITY_COLUMN]
    trades: list[dict] = []
    entry: dict | None = None

    for index in range(len(frame)):
        row = frame.iloc[index]
        position = int(row[POSITION_COLUMN])

        if position == POSITION_LONG and entry is None:
            entry = {
                "entry_index": index,
                # The money at risk is the value the day before the entry, so
                # the first trade compares against the starting capital.
                "entry_equity": (
                    float(equity.iloc[index - 1]) if index else float(capital)
                ),
                "Entry_Date": row[DATE_COLUMN],
                "Entry_Price": float(row[CLOSE_COLUMN]),
            }
        elif position == POSITION_CASH and entry is not None:
            entry["exit_index"] = index
            entry["Exit_Date"] = row[DATE_COLUMN]
            entry["Exit_Price"] = float(row[CLOSE_COLUMN])
            trades.append(entry)
            entry = None

    if entry is not None:
        last = frame.iloc[-1]
        entry["exit_index"] = len(frame) - 1
        entry["Exit_Date"] = last[DATE_COLUMN]
        entry["Exit_Price"] = float(last[CLOSE_COLUMN])
        entry["Closed_At_End"] = True
        trades.append(entry)

    if not trades:
        return pd.DataFrame(columns=TRADE_COLUMNS)

    table = pd.DataFrame(trades)
    # The column is always present, even when no trade needed closing.
    table["Closed_At_End"] = (
        table.get("Closed_At_End", pd.Series(False, index=table.index))
        .fillna(False)
        .astype(bool)
    )
    table["Days_Held"] = table["exit_index"] - table["entry_index"]
    table[TRADE_PNL_COLUMN] = [
        float(equity.iloc[row.exit_index]) - row.entry_equity
        for row in table.itertuples()
    ]
    table[TRADE_RETURN_COLUMN] = table[TRADE_PNL_COLUMN] / table["entry_equity"] * 100
    table[TRADE_OUTCOME_COLUMN] = table[TRADE_RETURN_COLUMN].map(_outcome_of)
    if not close_open:
        table.loc[table["Closed_At_End"], TRADE_OUTCOME_COLUMN] = None
    return table[TRADE_COLUMNS]


def run_backtest(
    prices: pd.DataFrame,
    positions: pd.Series,
    capital: float = STARTING_CAPITAL,
    transaction_cost: float = TRANSACTION_COST,
    close_column: str = CLOSE_COLUMN,
    date_column: str = DATE_COLUMN,
    ticker: str | None = None,
    close_open: bool = True,
    risk_free_rate: float = ANNUAL_RISK_FREE_RATE,
) -> dict:
    """Simulate one strategy over one price series.

    Args:
        prices: Rows sorted by date, holding the closing price.
        positions: One position per row: 1 to hold the stock, 0 to hold cash.
            The position is decided at that day's close and held into the next.
        capital: Starting money in rupees.
        transaction_cost: Fraction charged on every buy and every sell.
        close_column: Column holding the price.
        date_column: Column holding the date.
        ticker: Ticker of this series, used in the log messages only.
        close_open: Whether a trade still open on the last day is closed at the
            final price, so it counts towards the win rate.
        risk_free_rate: Yearly risk-free rate behind the Sharpe ratio.

    Returns:
        A dictionary with the daily table (history), the trade log (trades), the
        performance numbers (summary) and the inputs, so the caller never has to
        recompute anything.
    """
    if capital <= 0:
        raise ValueError(f"The starting capital must be positive, got {capital}.")
    if not 0 <= transaction_cost < 1:
        raise ValueError(
            f"transaction_cost must be between 0 and 1, got {transaction_cost}."
        )

    frame = prices.reset_index(drop=True)
    if date_column not in frame.columns:
        raise ValueError(f"Column '{date_column}' is needed to simulate a strategy.")

    close = _check_prices(frame, close_column)
    position = _check_positions(positions)

    if len(position) != len(frame):
        raise ValueError(
            f"There are {len(frame)} price(s) but {len(position)} position(s). "
            "They must line up row for row."
        )
    if len(frame) < 2:
        raise ValueError("At least two days are needed to simulate a strategy.")

    frame[close_column] = close
    frame[POSITION_COLUMN] = position
    frame[ACTION_COLUMN] = build_action_labels(position)

    # The move from one close to the next. The last day has none, so its return
    # is zero: nothing can be earned after the end of the data.
    price_return = close.pct_change().fillna(0.0)
    frame[PRICE_RETURN_COLUMN] = price_return * 100

    # A position decided today earns tomorrow's move, never today's.
    held_yesterday = position.shift(1).fillna(POSITION_CASH).astype(int)
    frame[POSITION_RETURN_COLUMN] = held_yesterday * price_return * 100

    # Costs are charged when the position changes, as a share of the money then
    # held in the market. Opening a position on day one is a change too.
    change = position.diff().abs().fillna(position)
    frame[COST_COLUMN] = change * transaction_cost

    equity: list[float] = []
    cost_paid: list[float] = []
    cash: list[float] = []
    value = float(capital)
    for index in range(len(frame)):
        gross = value * (1 + float(frame[POSITION_RETURN_COLUMN].iloc[index]) / 100)
        cost = gross * float(frame[COST_COLUMN].iloc[index])
        value = gross - cost
        equity.append(value)
        cost_paid.append(cost)
        cash.append(value if int(position.iloc[index]) == POSITION_CASH else 0.0)

    frame[COST_PAID_COLUMN] = cost_paid
    frame[CASH_COLUMN] = cash
    frame[EQUITY_COLUMN] = equity
    frame[DRAWDOWN_SERIES_COLUMN] = drawdown_series(frame[EQUITY_COLUMN])

    trades = extract_trades(frame, capital=capital, close_open=close_open)
    summary = summarize(
        frame[EQUITY_COLUMN],
        trades,
        capital=capital,
        dates=frame[date_column],
        risk_free_rate=risk_free_rate,
        periods_per_year=TRADING_DAYS_PER_YEAR,
    )
    summary["Total_Costs"] = float(frame[COST_PAID_COLUMN].sum())
    summary["Costs_%_of_Capital"] = summary["Total_Costs"] / capital * 100
    summary["Ticker"] = ticker or "data"

    logger.info(
        "%s: %.0f -> %.2f (%+.2f%%), %d trade(s), max drawdown %.2f%%.",
        summary["Ticker"],
        capital,
        summary["Final_Portfolio_Value"],
        summary["Total_Return_%"],
        summary["Number_Of_Trades"],
        summary["Max_Drawdown_%"],
    )

    return {
        "history": frame[BACKTEST_COLUMNS],
        "trades": trades,
        "summary": summary,
        "capital": float(capital),
        "transaction_cost": float(transaction_cost),
        "ticker": summary["Ticker"],
    }


__all__ = [
    "BACKTEST_COLUMNS",
    "TRADE_COLUMNS",
    "build_action_labels",
    "extract_trades",
    "run_backtest",
]
