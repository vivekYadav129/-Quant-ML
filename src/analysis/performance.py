"""Return and risk metrics for one ticker.

Everything is expressed in percent and works on a frame with at least the
Close column, for example a row loaded from data/raw/.

    metrics = compute_return_metrics(df)
    print(metrics["Max_Drawdown_%"])
"""

from __future__ import annotations

import pandas as pd

from src.config import (
    CUMULATIVE_RETURN_COLUMN,
    DAILY_RETURN_COLUMN,
    DATE_COLUMN,
    DRAWDOWN_COLUMN,
    TICKER_COLUMN,
)
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

CLOSE_COLUMN = "Close"


def _close_prices(df: pd.DataFrame) -> pd.Series:
    """Return the Close column as numbers, checking that it exists."""
    if CLOSE_COLUMN not in df.columns:
        raise ValueError(f"Column '{CLOSE_COLUMN}' is required to compute returns.")
    prices = pd.to_numeric(df[CLOSE_COLUMN], errors="coerce")
    if prices.dropna().empty:
        raise ValueError("No usable Close values found.")
    return prices


def _dates(df: pd.DataFrame) -> pd.Series:
    """Return the Date column, or a placeholder index when it is missing."""
    if DATE_COLUMN in df.columns:
        return df[DATE_COLUMN]
    return pd.Series(range(len(df)), index=df.index)


def daily_returns(df: pd.DataFrame) -> pd.Series:
    """Daily percentage change of the closing price.

    The first row has no previous close, so its return is missing.
    """
    return _close_prices(df).pct_change() * 100


def cumulative_returns(df: pd.DataFrame) -> pd.Series:
    """Percentage gain or loss of each day compared with the first close."""
    prices = _close_prices(df)
    return (prices / prices.iloc[0] - 1) * 100


def cumulative_return(df: pd.DataFrame) -> float:
    """Total percentage change between the first and the last close."""
    prices = _close_prices(df)
    return float((prices.iloc[-1] / prices.iloc[0] - 1) * 100)


def average_return(df: pd.DataFrame) -> float:
    """Average daily percentage return (arithmetic mean)."""
    returns = daily_returns(df).dropna()
    if returns.empty:
        raise ValueError(
            "At least two closing prices are needed for an average return."
        )
    return float(returns.mean())


def volatility(df: pd.DataFrame) -> float:
    """Daily volatility: the standard deviation of the daily returns, in percent."""
    returns = daily_returns(df).dropna()
    if len(returns) < 2:
        raise ValueError("At least three closing prices are needed for a volatility.")
    return float(returns.std(ddof=1))


def drawdown_series(df: pd.DataFrame) -> pd.Series:
    """Percentage fall from the running peak, always zero or negative."""
    prices = _close_prices(df)
    running_peak = prices.cummax()
    return (prices / running_peak - 1) * 100


def max_drawdown(df: pd.DataFrame) -> float:
    """Deepest peak-to-trough fall of the price series, as a negative percent."""
    drawdown = drawdown_series(df)
    return float(drawdown.min())


def highest_daily_gain(df: pd.DataFrame) -> float:
    """Best single day percentage gain."""
    returns = daily_returns(df).dropna()
    if returns.empty:
        raise ValueError("At least two closing prices are needed for a daily gain.")
    return float(returns.max())


def highest_daily_loss(df: pd.DataFrame) -> float:
    """Worst single day percentage loss (a negative number)."""
    returns = daily_returns(df).dropna()
    if returns.empty:
        raise ValueError("At least two closing prices are needed for a daily loss.")
    return float(returns.min())


def add_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with the daily and cumulative return columns added."""
    result = df.copy()
    result[DAILY_RETURN_COLUMN] = daily_returns(df)
    result[CUMULATIVE_RETURN_COLUMN] = cumulative_returns(df)
    logger.debug("Return columns added to %d row(s).", len(result))
    return result


def add_drawdown(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with the drawdown column added."""
    result = df.copy()
    result[DRAWDOWN_COLUMN] = drawdown_series(df)
    return result


def compute_return_metrics(df: pd.DataFrame) -> dict:
    """Calculate every return metric of the assignment for one ticker.

    Args:
        df: Frame with a Close column (Date is used for the dates).

    Returns:
        A dictionary with the start and end dates, the number of days, the
        average return, the volatility, the cumulative return, the maximum
        drawdown, the highest daily gain and the highest daily loss.

    Raises:
        ValueError: If there are not enough rows to compute the metrics.
    """
    prices = _close_prices(df)
    if len(prices) < 2:
        raise ValueError("At least two rows are needed to compute return metrics.")

    returns = daily_returns(df).dropna()
    dates = _dates(df)
    drawdown = drawdown_series(df)
    trough = drawdown.idxmin()
    best = returns.idxmax()
    worst = returns.idxmin()

    metrics = {
        "Trading_Days": int(len(prices)),
        "Return_Observations": int(len(returns)),
        "Start_Date": dates.iloc[0],
        "End_Date": dates.iloc[-1],
        "Start_Close": float(prices.iloc[0]),
        "End_Close": float(prices.iloc[-1]),
        "Average_Return_%": float(returns.mean()),
        "Volatility_%": (
            float(returns.std(ddof=1)) if len(returns) > 1 else float("nan")
        ),
        "Cumulative_Return_%": cumulative_return(df),
        "Max_Drawdown_%": float(drawdown.min()),
        "Max_Drawdown_Date": dates.loc[trough],
        "Highest_Daily_Gain_%": float(returns.max()),
        "Highest_Gain_Date": dates.loc[best],
        "Highest_Daily_Loss_%": float(returns.min()),
        "Highest_Loss_Date": dates.loc[worst],
        "Positive_Days": int((returns > 0).sum()),
        "Negative_Days": int((returns < 0).sum()),
        "Zero_Return_Days": int((returns == 0).sum()),
    }
    logger.info(
        "%s: return %.2f%%, volatility %.2f%%, max drawdown %.2f%%.",
        _ticker_of(df),
        metrics["Cumulative_Return_%"],
        metrics["Volatility_%"],
        metrics["Max_Drawdown_%"],
    )
    return metrics


def _ticker_of(df: pd.DataFrame) -> str:
    """Ticker of a frame, or a placeholder when there is no Ticker column."""
    if TICKER_COLUMN in df.columns and len(df):
        return str(df[TICKER_COLUMN].iloc[0])
    return "data"
