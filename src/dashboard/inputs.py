"""The sidebar controls, validated.

Streamlit widgets hand back whatever the user typed, so this module turns those
raw values into a small frozen record that the rest of the dashboard can trust.
Keeping the checks here means the sections never have to defend themselves, and
it means every check can be unit tested without starting Streamlit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import pandas as pd

from src.config import (
    DATE_COLUMN,
    DEFAULT_START,
    DEFAULT_TICKERS,
    MODEL_LOGISTIC,
    MODEL_RANDOM_FOREST,
    STARTING_CAPITAL,
    TICKER_COLUMN,
)

# The names shown in the model picker, in the order they appear.
MODEL_CHOICES = (MODEL_RANDOM_FOREST, MODEL_LOGISTIC)

# The longest price history any section needs. The 20-day moving average, the
# 50-day crossover slow average and the 20-day feature warm-up all need roughly
# this much before a single number is worth showing.
MINIMUM_DAYS = 60

# Below this, Phase 8 has nothing to predict with: walk-forward needs
# MIN_TRAIN_ROWS rows of history plus at least one day to predict.
MINIMUM_BACKTEST_DAYS = 30


class DashboardInputError(ValueError):
    """Raised when the sidebar combination cannot produce a report."""


@dataclass(frozen=True)
class DashboardInputs:
    """One validated set of sidebar choices.

    Attributes:
        ticker: The single stock to analyse.
        start: First date to include, as YYYY-MM-DD.
        end: Last date to include, as YYYY-MM-DD.
        model: The model key, MODEL_RANDOM_FOREST or MODEL_LOGISTIC.
        capital: Starting money for the backtest, in rupees.
    """

    ticker: str
    start: str
    end: str
    model: str = MODEL_RANDOM_FOREST
    capital: float = STARTING_CAPITAL

    @property
    def model_label(self) -> str:
        """The human-readable model name, for headings and captions."""
        return MODEL_LABELS.get(self.model, self.model)

    @property
    def title(self) -> str:
        """A one-line description of this exact selection."""
        return f"{self.ticker} | {self.start} to {self.end} | {self.model_label}"

    def as_cache_key(self) -> tuple:
        """A hashable summary, so Streamlit can key its cache on it."""
        return (self.ticker, self.start, self.end, self.model, float(self.capital))


MODEL_LABELS = {
    MODEL_RANDOM_FOREST: "Random Forest",
    MODEL_LOGISTIC: "Logistic Regression",
}


def available_tickers() -> list[str]:
    """The tickers offered in the sidebar."""
    return list(DEFAULT_TICKERS)


def normalise_ticker(ticker: str, allowed: Sequence[str] | None = None) -> str:
    """Return the ticker in the project's own upper-case form.

    Raises:
        DashboardInputError: If the ticker is blank or not in `allowed`.
    """
    cleaned = str(ticker or "").strip().upper()
    if not cleaned:
        raise DashboardInputError("Choose a stock before loading the dashboard.")
    if allowed is not None and cleaned not in {str(item).upper() for item in allowed}:
        raise DashboardInputError(
            f"'{cleaned}' is not one of the available stocks: " f"{', '.join(allowed)}."
        )
    return cleaned


def normalise_dates(start: str, end: str) -> tuple[str, str]:
    """Return the date range as two YYYY-MM-DD strings, checked for order.

    Raises:
        DashboardInputError: If either date is unreadable or the range is
            backwards.
    """
    try:
        start_stamp = pd.Timestamp(start).normalize()
        end_stamp = pd.Timestamp(end).normalize()
    except (ValueError, TypeError) as error:
        raise DashboardInputError(f"Could not read the dates: {error}") from error

    if pd.isna(start_stamp) or pd.isna(end_stamp):
        raise DashboardInputError("Both dates must be real calendar dates.")
    if start_stamp > end_stamp:
        raise DashboardInputError(
            f"The start date {start_stamp.date()} is after the end date "
            f"{end_stamp.date()}."
        )

    first = start_stamp.date().isoformat()
    last = end_stamp.date().isoformat()
    return first, last


def normalise_model(model: str) -> str:
    """Return the model key, refusing anything the project does not build.

    Raises:
        DashboardInputError: If the name is not a project model.
    """
    cleaned = str(model or "").strip()
    if cleaned not in MODEL_CHOICES:
        raise DashboardInputError(
            f"'{model}' is not a project model. Choose one of: "
            f"{', '.join(MODEL_CHOICES)}."
        )
    return cleaned


def normalise_capital(capital: float) -> float:
    """Return the starting money, refusing zero or negative amounts.

    Raises:
        DashboardInputError: If the capital is not a positive number.
    """
    try:
        value = float(capital)
    except (TypeError, ValueError) as error:
        raise DashboardInputError(
            f"The initial capital must be a number, got {capital!r}."
        ) from error
    if value != value:  # NaN
        raise DashboardInputError("The initial capital must be a number, not NaN.")
    if value <= 0:
        raise DashboardInputError(
            f"The initial capital must be greater than zero, got {value:,.0f}."
        )
    return value


def build_inputs(
    ticker: str,
    start: str,
    end: str,
    model: str = MODEL_RANDOM_FOREST,
    capital: float = STARTING_CAPITAL,
    allowed: Sequence[str] | None = None,
) -> DashboardInputs:
    """Validate every sidebar control and return them as one record.

    Raises:
        DashboardInputError: On the first problem found.
    """
    first, last = normalise_dates(start, end)
    return DashboardInputs(
        ticker=normalise_ticker(ticker, allowed),
        start=first,
        end=last,
        model=normalise_model(model),
        capital=normalise_capital(capital),
    )


def default_date_range(
    data: pd.DataFrame,
    months: int | None = None,
    fallback_start: str = DEFAULT_START,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """The dates the sidebar should open on for the given data.

    By default the whole history on disk is returned, because the model needs
    every earlier row it can get and a default that quietly hid the older years
    would leave the walk-forward with nothing to train on.

    Args:
        data: A market data frame with a Date column.
        months: Optional. Show only the last N months ending on the last date.
            Use it when the charts would otherwise be unreadable; the model
            training history is unaffected because it is built before this
            range is applied.
        fallback_start: Used when the data has no readable dates.

    Returns:
        The (start, end) pair as timestamps, always covering every readable date
        unless `months` asked for a shorter window.
    """
    if data is None or data.empty or DATE_COLUMN not in data.columns:
        return pd.Timestamp(fallback_start), pd.Timestamp.today().normalize()

    dates = pd.to_datetime(data[DATE_COLUMN], errors="coerce").dropna()
    if dates.empty:
        return pd.Timestamp(fallback_start), pd.Timestamp.today().normalize()

    last = dates.max().normalize()
    first = dates.min().normalize()
    if months is not None:
        if isinstance(months, bool) or not isinstance(months, int) or months < 1:
            raise DashboardInputError(
                f"The window must be a whole number of months of at least 1, "
                f"got {months!r}."
            )
        candidate = (last - pd.DateOffset(months=months)).normalize()
        # Never start before the data does: that would silently drop the early
        # rows the model depends on.
        first = max(candidate, first)
    return first, last


def filter_by_date(
    data: pd.DataFrame,
    start: str,
    end: str,
    ticker: str | None = None,
) -> pd.DataFrame:
    """Cut the data down to one ticker and one date range, ready for charts.

    Args:
        data: Market data with Date and, usually, Ticker.
        start: First date to keep.
        end: Last date to keep.
        ticker: Keep only this ticker. All of them when None.

    Returns:
        A copy sorted by date, with the index reset.

    Raises:
        DashboardInputError: If there is no Date column.
    """
    if data is None or data.empty:
        return data

    if DATE_COLUMN not in data.columns:
        raise DashboardInputError(f"Column '{DATE_COLUMN}' is missing from the data.")

    frame = data.copy()
    if ticker is not None and TICKER_COLUMN in frame.columns:
        frame = frame[frame[TICKER_COLUMN] == ticker]

    dates = pd.to_datetime(frame[DATE_COLUMN], errors="coerce")
    mask = (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))
    frame = frame.loc[mask.fillna(False)]

    return frame.sort_values(DATE_COLUMN).reset_index(drop=True)


def check_enough_history(
    data: pd.DataFrame,
    inputs: DashboardInputs,
    minimum: int = MINIMUM_DAYS,
) -> None:
    """Refuse to show a report that would be built on too little data.

    Args:
        data: The already filtered data for one ticker.
        inputs: The sidebar choices, used for the error message.
        minimum: How many trading days are needed.

    Raises:
        DashboardInputError: If there are too few rows, naming what was chosen.
    """
    rows = 0 if data is None else len(data)
    if rows < minimum:
        raise DashboardInputError(
            f"{inputs.ticker} has {rows} trading day(s) between {inputs.start} and "
            f"{inputs.end}, but at least {minimum} are needed for this section. "
            "Widen the date range or pick another stock."
        )


__all__ = [
    "MINIMUM_BACKTEST_DAYS",
    "MINIMUM_DAYS",
    "MODEL_CHOICES",
    "MODEL_LABELS",
    "DashboardInputError",
    "DashboardInputs",
    "available_tickers",
    "build_inputs",
    "check_enough_history",
    "default_date_range",
    "filter_by_date",
    "normalise_capital",
    "normalise_dates",
    "normalise_model",
    "normalise_ticker",
]
