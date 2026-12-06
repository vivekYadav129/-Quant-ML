"""Turning market data into a table a machine learning model can use.

Two things are built here:

1. The label, called the target: `target = 1` when tomorrow's Close is above
   today's Close, and `0` otherwise.
2. The features: twelve numbers describing what today looked like.

The golden rule is that a row for day *t* may only contain information that was
known on day *t*. Tomorrow's price is used for the target and for nothing else.

    from src.features import build_dataset

    dataset = build_dataset(market_data)
    dataset[["Date", *FEATURE_COLUMNS, TARGET_COLUMN]].tail()
"""

from __future__ import annotations

import numpy as np
import pandas as pd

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
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

CLOSE_COLUMN = "Close"
VOLUME_COLUMN = "Volume"
PREVIOUS_RETURN_COLUMN = "Previous_Daily_Return_%"
VOLUME_CHANGE_COLUMN = "Volume_Change_%"


def return_column(days: int) -> str:
    """Column name of the return over `days` days."""
    return f"Return_{days}d_%"


def ma_column(days: int) -> str:
    """Column name of the moving average over `days` days."""
    return f"MA_{days}"


def volatility_column(days: int) -> str:
    """Column name of the volatility over `days` days."""
    return f"Volatility_{days}d_%"


def rsi_column(window: int = RSI_WINDOW) -> str:
    """Column name of the Relative Strength Index."""
    return f"RSI_{window}"


# ---------------------------------------------------------------------------
# The target
# ---------------------------------------------------------------------------


def add_target(df: pd.DataFrame) -> pd.DataFrame:
    """Add the target column: is tomorrow's close above today's close?

    Args:
        df: Market data for a single ticker, sorted by date.

    Returns:
        A copy of df with the TARGET_COLUMN added. The last day has no target
        because tomorrow is not known yet.
    """
    if CLOSE_COLUMN not in df.columns:
        raise ValueError(f"Column '{CLOSE_COLUMN}' is required to build the target.")

    result = df.copy()
    tomorrow = result[CLOSE_COLUMN].shift(-1)
    # 1 when the price goes up tomorrow, 0 otherwise (including no change).
    result[TARGET_COLUMN] = np.where(
        tomorrow > result[CLOSE_COLUMN], TARGET_UP, TARGET_DOWN
    )
    # The final row has no tomorrow, so the target is unknown and stays empty.
    result[TARGET_COLUMN] = result[TARGET_COLUMN].astype("float64")
    result.loc[tomorrow.isna(), TARGET_COLUMN] = np.nan
    return result


# ---------------------------------------------------------------------------
# The features
# ---------------------------------------------------------------------------


def rsi(closes: pd.Series, window: int = RSI_WINDOW) -> pd.Series:
    """Relative Strength Index: how strong the rises are against the falls.

    The index sits between 0 and 100. Above 70 usually means the price has run
    up a lot, below 30 that it has fallen a lot.

    Only past prices are used: the average gain and average loss are built with
    an exponential moving average that starts at the first day of the data.

    The first `window` rows stay empty. During that warm-up the averages do
    not exist yet: the opening price has no previous close to change against, so
    the `window` changes are only complete from row `window` onwards. An unknown
    average must not be turned into a confident reading of 100 or 0.
    """
    if isinstance(window, bool) or not isinstance(window, int) or window < 2:
        raise ValueError(
            f"The RSI window must be a whole number of at least 2, got {window!r}."
        )

    change = closes.diff()
    gains = change.clip(lower=0)
    losses = -change.clip(upper=0)

    # Wilder's smoothing: alpha = 1 / window is the same as a window of
    # `window` days, but it also has values from the very first day.
    average_gain = gains.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    average_loss = losses.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()

    # Only the rows where both averages exist are scored; the rest stay NaN.
    known = average_gain.notna() & average_loss.notna()

    relative_strength = average_gain / average_loss.replace(0, np.nan)
    result = 100 - (100 / (1 + relative_strength))
    # No losses at all means every day went up: the index is 100.
    result = result.where(average_loss > 0, 100.0)
    # No gains at all means every day went down: the index is 0.
    result = result.where(~((average_gain == 0) & (average_loss > 0)), 0.0)
    return result.where(known)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add every feature column, calculated from past and current data only.

    Args:
        df: Market data for a single ticker, sorted by date.

    Returns:
        A copy of df with the feature columns added. The first rows are empty
        because the calculations need history.
    """
    for column in (CLOSE_COLUMN, VOLUME_COLUMN):
        if column not in df.columns:
            raise ValueError(f"Column '{column}' is required to build the features.")

    result = df.copy()
    closes = pd.to_numeric(result[CLOSE_COLUMN], errors="coerce")
    volumes = pd.to_numeric(result[VOLUME_COLUMN], errors="coerce")

    # Daily return of today, known as soon as today's close is known.
    result[DAILY_RETURN_COLUMN] = closes.pct_change() * 100
    # The return of the day before today.
    result[PREVIOUS_RETURN_COLUMN] = result[DAILY_RETURN_COLUMN].shift(1)

    # Returns over several days at once: close / close n days ago - 1.
    for days in RETURN_WINDOWS:
        result[return_column(days)] = closes.pct_change(days) * 100

    # Moving averages of the closing price.
    for days in MA_WINDOWS:
        result[ma_column(days)] = closes.rolling(window=days, min_periods=days).mean()

    # Volatility: how much the daily return jumps around, over `days` days.
    daily_return = result[DAILY_RETURN_COLUMN]
    for days in VOLATILITY_WINDOWS:
        result[volatility_column(days)] = daily_return.rolling(
            window=days, min_periods=days
        ).std(ddof=1)

    # Volume change compared with the previous day, in percent.
    result[VOLUME_CHANGE_COLUMN] = volumes.pct_change() * 100

    result[rsi_column()] = rsi(closes)

    logger.debug("Features added: %s", [name for name in FEATURE_COLUMNS])
    return result


def build_dataset(
    df: pd.DataFrame,
    ticker_column: str = TICKER_COLUMN,
) -> pd.DataFrame:
    """Build the full table the model learns from.

    Each ticker is handled on its own, so one stock can never borrow numbers
    from another. The rows that cannot be filled in yet (the warm-up of the
    moving averages, the last day without a target) are removed.

    Args:
        df: Market data holding one or more tickers.
        ticker_column: Column holding the ticker. If it is missing, the whole
            frame is treated as a single ticker.

    Returns:
        A frame with DATE_COLUMN, TICKER_COLUMN, the feature columns and
        TARGET_COLUMN, sorted by date and ticker, with no empty values.
    """
    if DATE_COLUMN not in df.columns:
        raise ValueError(f"Column '{DATE_COLUMN}' is not in the data.")

    parts: list[pd.DataFrame] = []
    if ticker_column in df.columns:
        groups = df.groupby(ticker_column, sort=True)
    else:
        groups = [(None, df)]

    for ticker, part in groups:
        part = part.copy()
        part[DATE_COLUMN] = pd.to_datetime(part[DATE_COLUMN], errors="coerce")
        part = part.dropna(subset=[DATE_COLUMN]).sort_values(DATE_COLUMN)
        if ticker is not None:
            part[ticker_column] = ticker
        prepared = add_features(add_target(part))
        # A frame without a ticker column gets one filled with empty values.
        wanted = [DATE_COLUMN, ticker_column, *FEATURE_COLUMNS, TARGET_COLUMN]
        parts.append(prepared[[column for column in wanted if column in prepared]])

    if not parts:
        raise ValueError("There is no data to build a dataset from.")

    dataset = pd.concat(parts, ignore_index=True)
    columns = [DATE_COLUMN, ticker_column, *FEATURE_COLUMNS, TARGET_COLUMN]
    dataset = dataset.reindex(columns=columns)

    # Infinities are not missing values, so dropna does not touch them. They do
    # appear in real data though: a day with a volume of zero divides by zero in
    # Volume_Change_% and leaves an infinite number behind, which no model can
    # use. Those rows are treated exactly like the warm-up rows.
    infinite = np.isinf(dataset[FEATURE_COLUMNS].to_numpy(dtype=float)).any(axis=1)
    broken = int(infinite.sum())
    if broken:
        logger.warning(
            "Dropping %d row(s) with infinite feature values, for example a day "
            "where the volume was zero.",
            broken,
        )
        dataset[FEATURE_COLUMNS] = dataset[FEATURE_COLUMNS].replace(
            [np.inf, -np.inf], np.nan
        )

    before = len(dataset)
    dataset = dataset.dropna(subset=[*FEATURE_COLUMNS, TARGET_COLUMN])
    dataset = dataset.sort_values([DATE_COLUMN, ticker_column]).reset_index(drop=True)
    logger.info(
        "Dataset ready: %d usable row(s) out of %d, %d feature(s).",
        len(dataset),
        before,
        len(FEATURE_COLUMNS),
    )
    return dataset


def features_and_target(
    dataset: pd.DataFrame,
    feature_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Split a dataset into the feature matrix X and the label series y."""
    columns = feature_columns or FEATURE_COLUMNS
    missing = [column for column in columns if column not in dataset.columns]
    if missing:
        raise ValueError(f"Missing feature column(s): {', '.join(missing)}.")
    if TARGET_COLUMN not in dataset.columns:
        raise ValueError(f"Missing target column '{TARGET_COLUMN}'.")
    X = dataset[columns]
    y = dataset[TARGET_COLUMN].astype(int)
    return X, y
