"""How well did a strategy do? Every number the assignment asks for.

Two kinds of numbers live here:

Return and risk
    final portfolio value, total return, annualised return, annualised
    volatility, Sharpe ratio and maximum drawdown, all read off the equity
    curve of the simulation.

Trade statistics
    how many round trips were made, how many ended with a profit, how many ended
    with a loss, and the win rate.

    from src.backtesting.metrics import summarize

    print(summarize(equity_curve, trades)["Sharpe_Ratio"])
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (
    ANNUAL_RISK_FREE_RATE,
    CALENDAR_DAYS_PER_YEAR,
    STARTING_CAPITAL,
    TRADE_FLAT,
    TRADE_LOSS,
    TRADE_WIN,
    TRADING_DAYS_PER_YEAR,
)
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

EQUITY_COLUMN = "Portfolio_Value"
DRAWDOWN_SERIES_COLUMN = "Drawdown_%"
TRADE_RETURN_COLUMN = "Return_%"
TRADE_OUTCOME_COLUMN = "Outcome"
TRADE_PNL_COLUMN = "PnL"
TRADE_HELD_COLUMN = "Days_Held"

# The rows of the comparison table, in the order they are printed.
SUMMARY_ORDER = [
    "Starting_Capital",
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
]

TRADE_COLUMNS = [
    "Entry_Date",
    "Exit_Date",
    TRADE_HELD_COLUMN,
    "Entry_Price",
    "Exit_Price",
    TRADE_RETURN_COLUMN,
    TRADE_PNL_COLUMN,
    TRADE_OUTCOME_COLUMN,
]


def daily_returns_from_equity(equity: pd.Series) -> pd.Series:
    """Day-to-day percentage change of the portfolio value."""
    return equity.pct_change() * 100


def drawdown_series(equity: pd.Series) -> pd.Series:
    """Percent fall from the running peak, zero or negative."""
    return (equity / equity.cummax() - 1) * 100


def final_value(equity: pd.Series) -> float:
    """The portfolio value on the last day of the simulation."""
    return float(equity.iloc[-1])


def total_return_pct(equity: pd.Series, capital: float = STARTING_CAPITAL) -> float:
    """Overall gain or loss in percent, against the starting capital."""
    return float((final_value(equity) / capital - 1) * 100)


def annualized_return_pct(
    equity: pd.Series,
    capital: float = STARTING_CAPITAL,
    dates: pd.Series | None = None,
    days_per_year: float = CALENDAR_DAYS_PER_YEAR,
) -> float:
    """The yearly return the same growth rate would have produced.

    The formula is the compound annual growth rate:

    ```
    (final / starting) ** (days_per_year / days actually passed) - 1
    ```

    The starting value is the original capital, so this number and the total
    return always tell the same story, entry cost included. Calendar days are
    used, not trading days, so a six-month backtest is not quietly turned into a
    six-month-of-trading year.

    Returns nan when the portfolio lost everything: there is no growth rate to
    annualise from zero.
    """
    end_value = final_value(equity)
    if capital <= 0 or end_value <= 0:
        return float("nan")

    if dates is None:
        elapsed = len(equity) - 1
    else:
        elapsed = (pd.to_datetime(dates.iloc[-1]) - pd.to_datetime(dates.iloc[0])).days
    if elapsed <= 0:
        return float("nan")

    years = elapsed / days_per_year
    if years <= 0:
        return float("nan")
    return float(((end_value / capital) ** (1 / years) - 1) * 100)


def annualized_volatility_pct(
    equity: pd.Series,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """How much the daily returns jump around, scaled to a year.

    The daily standard deviation is multiplied by the square root of the number
    of trading days in a year, which is the standard shortcut.
    """
    returns = daily_returns_from_equity(equity).dropna()
    if len(returns) < 2:
        return float("nan")
    return float(returns.std(ddof=1) * np.sqrt(periods_per_year))


def sharpe_ratio(
    equity: pd.Series,
    risk_free_rate: float = ANNUAL_RISK_FREE_RATE,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Return earned for every unit of risk taken.

    ```
    (mean daily return - daily risk-free return) / daily volatility
    ```

    scaled by the square root of the trading days in a year. A strategy that
    earns nothing gets 0, and a strategy that never moves has no volatility to
    divide by, so it gets nan rather than an error.

    ``risk_free_rate`` is an annual FRACTION, matching
    ``src.config.ANNUAL_RISK_FREE_RATE`` (0.05 means 5%). The returns coming out
    of daily_returns_from_equity() are in PERCENT, so the daily risk-free rate
    is converted to percent as well. Mixing the two would understate the
    risk-free rate by a factor of 100 and quietly flatter every Sharpe ratio.
    """
    returns = daily_returns_from_equity(equity).dropna()
    if len(returns) < 2:
        return float("nan")
    daily_risk_free = risk_free_rate / periods_per_year * 100
    excess = returns.mean() - daily_risk_free
    volatility = returns.std(ddof=1)
    if volatility == 0 or np.isnan(volatility):
        return float("nan")
    return float(excess / volatility * np.sqrt(periods_per_year))


def max_drawdown_pct(equity: pd.Series) -> float:
    """The worst peak-to-trough fall of the portfolio, as a negative percent.

    For example -18.5 means the portfolio fell 18.5% from a high before it
    climbed back.
    """
    if equity.empty:
        return float("nan")
    return float(drawdown_series(equity).min())


def longest_drawdown_days(equity: pd.Series, dates: pd.Series | None = None) -> int:
    """How many days the portfolio spent below its earlier peak, at the worst."""
    drawdown = drawdown_series(equity)
    if drawdown.empty:
        return 0
    under_water = (drawdown < -1e-12).astype(int)
    if under_water.sum() == 0:
        return 0
    longest = current = 0
    for flag in under_water:
        current = current + 1 if flag else 0
        longest = max(longest, current)
    return int(longest)


def count_trades(trades: pd.DataFrame | None) -> dict[str, float]:
    """Count the round trips and how many of them won.

    A round trip is a buy followed by a sell. A trade still open on the last day
    is counted separately and left out of the win rate, because it has no result
    yet: that only happens when the simulation is told not to close open
    positions at the end.
    """
    if trades is None or len(trades) == 0:
        return {
            "Number_Of_Trades": 0,
            "Winning_Trades": 0,
            "Losing_Trades": 0,
            "Win_Rate_%": float("nan"),
            "Open_Trades": 0,
        }

    outcomes = trades[TRADE_OUTCOME_COLUMN]
    winners = int((outcomes == TRADE_WIN).sum())
    losers = int((outcomes == TRADE_LOSS).sum())
    flat = int((outcomes == TRADE_FLAT).sum())
    closed = winners + losers + flat
    win_rate = (winners / closed * 100) if closed else float("nan")

    return {
        "Number_Of_Trades": int(len(trades)),
        "Winning_Trades": winners,
        "Losing_Trades": losers,
        "Breakeven_Trades": flat,
        "Open_Trades": int(trades[TRADE_OUTCOME_COLUMN].isna().sum()),
        "Win_Rate_%": float(win_rate),
    }


def best_trade_pct(trades: pd.DataFrame | None) -> float:
    """Return of the luckiest finished round trip, in percent."""
    if trades is None or trades.empty:
        return float("nan")
    return float(trades[TRADE_RETURN_COLUMN].max())


def worst_trade_pct(trades: pd.DataFrame | None) -> float:
    """Return of the unluckiest finished round trip, in percent."""
    if trades is None or trades.empty:
        return float("nan")
    return float(trades[TRADE_RETURN_COLUMN].min())


def average_trade_pct(trades: pd.DataFrame | None) -> float:
    """Mean return of the finished round trips, in percent."""
    if trades is None or trades.empty:
        return float("nan")
    return float(trades[TRADE_RETURN_COLUMN].mean())


def exposure_pct(positions: pd.Series) -> float:
    """Share of days spent holding the stock rather than the cash."""
    if positions.empty:
        return float("nan")
    return float((positions > 0).mean() * 100)


def summarize(
    equity: pd.Series,
    trades: pd.DataFrame | None = None,
    capital: float = STARTING_CAPITAL,
    dates: pd.Series | None = None,
    risk_free_rate: float = ANNUAL_RISK_FREE_RATE,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> dict:
    """Every number of the assignment for one strategy.

    Args:
        equity: The portfolio value after each day, in rupees.
        trades: The trade log from src.backtesting.engine.run_backtest().
        capital: Money the simulation started with.
        dates: The dates matching the equity curve, used for the yearly return.
        risk_free_rate: Yearly risk-free rate for the Sharpe ratio.
        periods_per_year: Trading days in a year.

    Returns:
        A dictionary with the keys listed in SUMMARY_ORDER, plus a few extras
        such as Days, Open_Trades and Exposure_%.
    """
    if equity is None or equity.empty:
        raise ValueError("There is no equity curve to summarize.")
    if capital <= 0:
        raise ValueError(f"The starting capital must be positive, got {capital}.")

    summary = {
        "Starting_Capital": float(capital),
        "Final_Portfolio_Value": final_value(equity),
        "Total_Return_%": total_return_pct(equity, capital),
        "Annualized_Return_%": annualized_return_pct(
            equity, capital, dates=dates, days_per_year=CALENDAR_DAYS_PER_YEAR
        ),
        "Annualized_Volatility_%": annualized_volatility_pct(equity, periods_per_year),
        "Sharpe_Ratio": sharpe_ratio(equity, risk_free_rate, periods_per_year),
        "Max_Drawdown_%": max_drawdown_pct(equity),
        **count_trades(trades),
        "Best_Trade_%": best_trade_pct(trades),
        "Worst_Trade_%": worst_trade_pct(trades),
        "Average_Trade_%": average_trade_pct(trades),
        "Days": int(len(equity)),
    }
    if dates is not None and len(dates):
        summary["Start_Date"] = pd.to_datetime(dates.iloc[0])
        summary["End_Date"] = pd.to_datetime(dates.iloc[-1])
    logger.debug("Summary: %s", {key: summary[key] for key in SUMMARY_ORDER})
    return summary


def summary_table(summary: dict) -> pd.DataFrame:
    """Turn a summary dictionary into a two-column table, ready to print."""
    rows = [
        {"Metric": key.replace("_", " "), "Value": summary.get(key, float("nan"))}
        for key in SUMMARY_ORDER
    ]
    return pd.DataFrame(rows)


__all__ = [
    "EQUITY_COLUMN",
    "SUMMARY_ORDER",
    "TRADE_COLUMNS",
    "annualized_return_pct",
    "annualized_volatility_pct",
    "average_trade_pct",
    "best_trade_pct",
    "count_trades",
    "daily_returns_from_equity",
    "drawdown_series",
    "exposure_pct",
    "final_value",
    "longest_drawdown_days",
    "max_drawdown_pct",
    "sharpe_ratio",
    "summarize",
    "summary_table",
    "total_return_pct",
    "worst_trade_pct",
]
