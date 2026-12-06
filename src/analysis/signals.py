"""Technical trading signals built from moving averages and Z-scores.

Two independent strategies are available:

Golden Cross
    The 15-day moving average moves above the 50-day moving average.
Death Cross
    The 15-day moving average moves below the 50-day moving average.
Z-score
    A Z-score below -2 is a potential BUY, above +2 a potential SELL and
    anything in between is a HOLD.

Nothing here places an order, connects to a broker or touches real money. A
signal is only a note about what the data looks like:

    from src.analysis.signals import generate_signals

    signals = generate_signals(data)          # data is one market DataFrame
    print(signals["combined"])

Every row of every signal frame has the same columns:

    Date | Ticker | Indicator | Indicator_Value | Signal | Reason
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from src.analysis.statistics import price_ratio, z_score_window
from src.config import (
    DATE_COLUMN,
    DEATH_CROSS,
    DEFAULT_ROLLING_WINDOW,
    FAST_MA_WINDOW,
    GOLDEN_CROSS,
    MA_COLUMN_PREFIX,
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
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


class SignalError(Exception):
    """Raised when signals cannot be calculated, for example a bad window."""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def ma_column_name(window: int) -> str:
    """Column name of a moving average, for example MA_15."""
    return f"{MA_COLUMN_PREFIX}{window}"


def _check_positive_window(window: int, name: str) -> int:
    if not isinstance(window, int) or isinstance(window, bool) or window < 2:
        raise SignalError(
            f"The {name} must be a whole number of at least 2, got {window!r}."
        )
    return window


def _sorted_by_date(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy sorted by date with unusable rows removed."""
    if DATE_COLUMN not in df.columns:
        raise ValueError(f"Column '{DATE_COLUMN}' is not in the data.")
    result = df.copy()
    result[DATE_COLUMN] = pd.to_datetime(result[DATE_COLUMN], errors="coerce")
    return result.dropna(subset=[DATE_COLUMN]).sort_values(DATE_COLUMN)


def _groups(df: pd.DataFrame, ticker_column: str = TICKER_COLUMN):
    """Split the frame per ticker.

    Yields (label, rows). A frame without a ticker column yields a single group
    with an empty label.
    """
    if ticker_column in df.columns:
        for ticker, rows in df.groupby(ticker_column, sort=True):
            yield str(ticker), rows
    else:
        yield "", df


def _require_column(df: pd.DataFrame, column: str) -> None:
    if column not in df.columns:
        raise ValueError(f"Column '{column}' is not in the data.")


def _empty_signals(extra_columns: Sequence[str] = ()) -> pd.DataFrame:
    """An empty signal frame that still has the right columns."""
    return pd.DataFrame(columns=SIGNAL_COLUMNS + list(extra_columns))


def _build(rows: list[dict], extra_columns: Sequence[str] = ()) -> pd.DataFrame:
    """Turn a list of signal dictionaries into a clean, sorted DataFrame.

    Args:
        rows: One dictionary per signal.
        extra_columns: Columns to keep even when there is nothing to show, so
            that an empty result still has the same shape as a filled one.
    """
    if not rows:
        return _empty_signals(extra_columns)
    frame = pd.DataFrame(rows)
    extras = [column for column in frame.columns if column not in SIGNAL_COLUMNS]
    frame = frame[SIGNAL_COLUMNS + extras]
    return frame.sort_values(DATE_COLUMN, kind="stable").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Moving averages
# ---------------------------------------------------------------------------


def moving_averages(
    df: pd.DataFrame,
    fast_window: int = FAST_MA_WINDOW,
    slow_window: int = SLOW_MA_WINDOW,
    column: str = "Close",
) -> pd.DataFrame:
    """Add the fast and slow moving average columns to a frame.

    The first days have no average yet: MA_15 starts after 15 rows and MA_50
    after 50 rows.

    Args:
        df: Market data.
        fast_window: Days of the quick average, 15 by default.
        slow_window: Days of the slow average, 50 by default.
        column: Price column to average.

    Returns:
        A copy of df with two extra columns, MA_15 and MA_50 by default.
    """
    _check_positive_window(fast_window, "fast window")
    _check_positive_window(slow_window, "slow window")
    if fast_window >= slow_window:
        raise SignalError(
            f"The fast window ({fast_window}) must be shorter than the slow "
            f"window ({slow_window})."
        )
    _require_column(df, column)

    result = df.copy()
    result[ma_column_name(fast_window)] = (
        result[column].rolling(window=fast_window, min_periods=fast_window).mean()
    )
    result[ma_column_name(slow_window)] = (
        result[column].rolling(window=slow_window, min_periods=slow_window).mean()
    )
    return result


# ---------------------------------------------------------------------------
# Golden Cross and Death Cross
# ---------------------------------------------------------------------------


def crossover_signals(
    df: pd.DataFrame,
    fast_window: int = FAST_MA_WINDOW,
    slow_window: int = SLOW_MA_WINDOW,
    column: str = "Close",
    ticker_column: str = TICKER_COLUMN,
) -> pd.DataFrame:
    """Find the days when the fast moving average crosses the slow one.

    The signal is reported on the crossing day itself, not on every day the
    fast average happens to be above the slow one.

    Args:
        df: Market data.
        fast_window: Days of the quick average, 15 by default.
        slow_window: Days of the slow average, 50 by default.
        column: Price column to average.
        ticker_column: Column holding the ticker, one cross per ticker.

    Returns:
        A signal frame with one row per cross. Indicator_Value is the gap
        between the two averages on that day.
    """
    fast_column = ma_column_name(fast_window)
    slow_column = ma_column_name(slow_window)
    rows: list[dict] = []

    for ticker, part in _groups(_sorted_by_date(df), ticker_column):
        _require_column(part, column)
        data = moving_averages(part, fast_window, slow_window, column)

        difference = data[fast_column] - data[slow_column]
        usable = data[fast_column].notna() & data[slow_column].notna()
        fast_above = (difference > 0).fillna(False)
        was_above = fast_above.shift(1, fill_value=False)
        # Both averages must exist today and yesterday, otherwise the very
        # first calculable day would look like a cross.
        usable_today = usable
        usable_yesterday = usable.shift(1, fill_value=False)

        golden = fast_above & ~was_above & usable_today & usable_yesterday
        death = ~fast_above & was_above & usable_today & usable_yesterday

        for flags, name, signal in [
            (golden, GOLDEN_CROSS, SIGNAL_BUY),
            (death, DEATH_CROSS, SIGNAL_SELL),
        ]:
            for position in data.index[flags]:
                gap = float(difference.loc[position])
                fast_value = float(data.loc[position, fast_column])
                slow_value = float(data.loc[position, slow_column])
                rows.append(
                    {
                        DATE_COLUMN: data.loc[position, DATE_COLUMN],
                        TICKER_COLUMN: ticker,
                        "Indicator": MA_CROSS_INDICATOR,
                        "Indicator_Value": gap,
                        "Signal": signal,
                        "Reason": (
                            f"{name}: the {fast_window}-day MA ({fast_value:.2f}) "
                            f"moved {'above' if signal == SIGNAL_BUY else 'below'} "
                            f"the {slow_window}-day MA ({slow_value:.2f}), a gap of "
                            f"{gap:.2f}. The recent momentum is now "
                            f"{'stronger' if signal == SIGNAL_BUY else 'weaker'} "
                            "than the longer trend."
                        ),
                        "Event": name,
                        fast_column: fast_value,
                        slow_column: slow_value,
                    }
                )

    result = _build(
        rows, ["Event", ma_column_name(fast_window), ma_column_name(slow_window)]
    )
    logger.info(
        "Found %d cross(es): %s",
        len(result),
        result["Event"].value_counts().to_dict() if len(result) else {},
    )
    return result


# ---------------------------------------------------------------------------
# Z-score signals
# ---------------------------------------------------------------------------


def _zscore_rows(
    values: pd.Series,
    label: str,
    indicator: str,
    window: int,
    buy_threshold: float,
    sell_threshold: float,
    rows: list[dict],
    subject: str = "price",
) -> None:
    """Classify every Z-score and append the signal rows.

    Args:
        values: The prices to score, indexed by date.
        label: Ticker, or the pair for ratio signals.
        indicator: Name of the indicator, for example Z_Score.
        window: Days used for the rolling statistics.
        buy_threshold: Below this Z-score the signal is BUY.
        sell_threshold: Above this Z-score the signal is SELL.
        rows: The list to append the signals to.
        subject: What is being scored, "price" or "price ratio".
    """
    scores = z_score_window(values, window)
    for date, score in scores.dropna().items():
        if score < buy_threshold:
            signal = SIGNAL_BUY
            reason = (
                f"The Z-score was {score:.2f}, below {buy_threshold:.2f}, so the "
                f"{subject} is unusually low compared to its average of the last "
                f"{window} days. A buyer looking for a return to the average "
                "may step in, so this is a potential BUY."
            )
        elif score > sell_threshold:
            signal = SIGNAL_SELL
            reason = (
                f"The Z-score was {score:.2f}, above {sell_threshold:.2f}, so the "
                f"{subject} is unusually high compared to its average of the last "
                f"{window} days. A holder may take profit here, so this is a "
                "potential SELL."
            )
        else:
            signal = SIGNAL_HOLD
            reason = (
                f"The Z-score was {score:.2f}, between {buy_threshold:.2f} and "
                f"{sell_threshold:.2f}, so the {subject} is close to its recent "
                "average. Nothing unusual is happening, so HOLD."
            )
        rows.append(
            {
                DATE_COLUMN: date,
                TICKER_COLUMN: label,
                "Indicator": indicator,
                "Indicator_Value": float(score),
                "Signal": signal,
                "Reason": reason,
                "Window": window,
            }
        )


def zscore_signals(
    df: pd.DataFrame,
    window: int = DEFAULT_ROLLING_WINDOW,
    buy_threshold: float = ZSCORE_BUY_THRESHOLD,
    sell_threshold: float = ZSCORE_SELL_THRESHOLD,
    column: str = "Close",
    ticker_column: str = TICKER_COLUMN,
    include_hold: bool = False,
) -> pd.DataFrame:
    """Turn the rolling Z-score of a price into BUY, SELL and HOLD signals.

    The Z-score is calculated from the last `window` days only, so a signal on
    one day never uses information from later days.

    Args:
        df: Market data.
        window: Days used for the rolling mean and standard deviation.
        buy_threshold: Below this Z-score the signal is BUY, -2 by default.
        sell_threshold: Above this Z-score the signal is SELL, +2 by default.
        column: Price column to use.
        ticker_column: Column holding the ticker.
        include_hold: Keep the HOLD rows as well. They are dropped by default
            because there is usually one of them for every other day.

    Returns:
        A signal frame sorted by date.
    """
    _check_positive_window(window, "window")
    if buy_threshold >= sell_threshold:
        raise SignalError(
            f"The buy threshold ({buy_threshold}) must be lower than the sell "
            f"threshold ({sell_threshold})."
        )

    rows: list[dict] = []
    for ticker, part in _groups(_sorted_by_date(df), ticker_column):
        _require_column(part, column)
        _zscore_rows(
            part.set_index(DATE_COLUMN)[column],
            ticker,
            ZSCORE_INDICATOR,
            window,
            buy_threshold,
            sell_threshold,
            rows,
        )

    result = _build(rows, ["Window"])
    if not include_hold:
        result = result[result["Signal"] != SIGNAL_HOLD].reset_index(drop=True)
    logger.info("Found %d Z-score signal(s).", len(result))
    return result


def pair_signals(
    df: pd.DataFrame,
    ticker_a: str,
    ticker_b: str,
    window: int = DEFAULT_ROLLING_WINDOW,
    buy_threshold: float = ZSCORE_BUY_THRESHOLD,
    sell_threshold: float = ZSCORE_SELL_THRESHOLD,
    column: str = "Close",
) -> pd.DataFrame:
    """Z-score signals on the price ratio of two stocks.

    This is the classic pairs setup: instead of asking whether one stock is
    cheap, ask whether the ratio of the two stocks is far from its own average.

    Args:
        df: Market data holding both tickers.
        ticker_a: Numerator ticker.
        ticker_b: Denominator ticker.
        window: Days used for the rolling statistics.
        buy_threshold: Below this Z-score of the ratio the signal is BUY.
        sell_threshold: Above this Z-score of the ratio the signal is SELL.
        column: Price column used for the ratio.

    Returns:
        A signal frame whose Ticker column holds the pair, for example
        "TCS.NS/INFY.NS".
    """
    if ticker_a == ticker_b:
        raise SignalError("Please choose two different stocks.")

    ratio = price_ratio(df, ticker_a, ticker_b, column)
    rows: list[dict] = []
    _zscore_rows(
        ratio,
        f"{ticker_a}/{ticker_b}",
        RATIO_ZSCORE_INDICATOR,
        window,
        buy_threshold,
        sell_threshold,
        rows,
        subject="price ratio",
    )
    result = _build(rows, ["Window"])
    result = result[result["Signal"] != SIGNAL_HOLD].reset_index(drop=True)
    logger.info("Found %d ratio signal(s) for %s/%s.", len(result), ticker_a, ticker_b)
    return result


# ---------------------------------------------------------------------------
# Everything together
# ---------------------------------------------------------------------------


def combine_signals(*frames: pd.DataFrame) -> pd.DataFrame:
    """Put several signal frames into one table, sorted by date."""
    records = [record for frame in frames for record in frame.to_dict("records")]
    extra_columns: list[str] = []
    for frame in frames:
        for column in frame.columns:
            if column not in SIGNAL_COLUMNS and column not in extra_columns:
                extra_columns.append(column)
    return _build(records, extra_columns)


def generate_signals(
    df: pd.DataFrame,
    fast_window: int = FAST_MA_WINDOW,
    slow_window: int = SLOW_MA_WINDOW,
    window: int = DEFAULT_ROLLING_WINDOW,
    buy_threshold: float = ZSCORE_BUY_THRESHOLD,
    sell_threshold: float = ZSCORE_SELL_THRESHOLD,
    column: str = "Close",
    ticker_column: str = TICKER_COLUMN,
    include_hold: bool = False,
) -> dict[str, pd.DataFrame]:
    """Run both strategies and return the results.

    Args:
        df: Market data.
        fast_window: Days of the quick moving average, 15 by default.
        slow_window: Days of the slow moving average, 50 by default.
        window: Days for the rolling Z-score, 20 by default.
        buy_threshold: Z-score below which the signal is BUY.
        sell_threshold: Z-score above which the signal is SELL.
        column: Price column to use.
        ticker_column: Column holding the ticker.
        include_hold: Keep the HOLD rows of the Z-score strategy.

    Returns:
        A dictionary with the keys "crossovers", "zscore" and "combined".
    """
    crossovers = crossover_signals(df, fast_window, slow_window, column, ticker_column)
    zscores = zscore_signals(
        df,
        window,
        buy_threshold,
        sell_threshold,
        column,
        ticker_column,
        include_hold,
    )
    combined = combine_signals(crossovers, zscores)
    logger.info(
        "Signals ready: %d cross(es), %d Z-score signal(s).",
        len(crossovers),
        len(zscores),
    )
    return {"crossovers": crossovers, "zscore": zscores, "combined": combined}


def count_signals(signals: pd.DataFrame) -> dict[str, int]:
    """Count how often each label occurs, for example {'BUY': 3, 'SELL': 1}."""
    if signals.empty or "Signal" not in signals.columns:
        return {}
    counts = signals["Signal"].value_counts().to_dict()
    return {str(name): int(value) for name, value in counts.items()}
