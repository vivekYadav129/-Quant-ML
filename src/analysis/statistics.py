"""Statistical tests and rolling statistics for the market data.

The Augmented Dickey-Fuller (ADF) test checks whether a series is
*stationary*: does it stay around a fixed average, or does it wander off?

    from src.analysis.statistics import adf_test, price_ratio

    ratio = price_ratio(data, "TCS.NS", "RELIANCE.NS")
    result = adf_test(ratio)
    print(result.summary())
    print(result.explanation())

Nothing here trains a model: it only measures and describes.
"""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

from src.config import (
    ADF_AUTOLAG,
    ADF_MIN_OBSERVATIONS,
    ADF_REGRESSION,
    ADF_SIGNIFICANCE_LEVEL,
    DATE_COLUMN,
    DEFAULT_ROLLING_WINDOW,
    RATIO_COLUMN,
    TICKER_COLUMN,
)
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

# Rolling statistic column names: f"{prefix}_{column}".
ROLLING_MEAN_PREFIX = "Rolling_Mean"
ROLLING_STD_PREFIX = "Rolling_Std"
ROLLING_Z_SCORE_PREFIX = "Rolling_Z_Score"
Z_SCORE_PREFIX = "Z_Score"


class StatisticalError(Exception):
    """Raised when a test cannot run, for example on a constant series."""


# ---------------------------------------------------------------------------
# Rolling statistics
# ---------------------------------------------------------------------------


def _check_window(window: int) -> int:
    """Return the window after checking that it makes sense."""
    if not isinstance(window, int) or isinstance(window, bool) or window < 1:
        raise ValueError(
            f"The window must be a whole number of at least 1, got {window!r}."
        )
    return window


def rolling_mean(series: pd.Series, window: int = DEFAULT_ROLLING_WINDOW) -> pd.Series:
    """Moving average of the last `window` values.

    The first `window - 1` values are empty on purpose: there is not enough
    history for an average yet.
    """
    _check_window(window)
    return _as_series(series).rolling(window=window, min_periods=window).mean()


def rolling_std(series: pd.Series, window: int = DEFAULT_ROLLING_WINDOW) -> pd.Series:
    """Moving standard deviation of the last `window` values."""
    _check_window(window)
    return _as_series(series).rolling(window=window, min_periods=window).std(ddof=1)


def z_score(series: pd.Series) -> pd.Series:
    """How many standard deviations each value is from the mean.

    A Z-score of 2 means "two standard deviations above the average".
    """
    values = _as_series(series)
    deviation = values.std(ddof=1)
    if not deviation or np.isnan(deviation):
        raise StatisticalError("The Z-score needs at least two different values.")
    return (values - values.mean()) / deviation


def rolling_z_score(
    series: pd.Series, window: int = DEFAULT_ROLLING_WINDOW
) -> pd.Series:
    """Z-score of each value against the mean of the last `window` values."""
    _check_window(window)
    return z_score_window(series, window)


def z_score_window(
    series: pd.Series, window: int = DEFAULT_ROLLING_WINDOW
) -> pd.Series:
    """Rolling Z-score without recomputing the whole-sample statistics."""
    values = _as_series(series)
    mean = values.rolling(window=window, min_periods=window).mean()
    deviation = values.rolling(window=window, min_periods=window).std(ddof=1)
    return (values - mean) / deviation.replace(0, np.nan)


def add_rolling_statistics(
    df: pd.DataFrame,
    window: int = DEFAULT_ROLLING_WINDOW,
    column: str = "Close",
) -> pd.DataFrame:
    """Add the rolling mean, rolling standard deviation and Z-scores to a frame.

    Args:
        df: Market data containing the column.
        window: Number of days used by the rolling statistics.
        column: Column to calculate the statistics for.

    Returns:
        A copy of df with the extra columns added.
    """
    if column not in df.columns:
        raise ValueError(f"Column '{column}' is not in the data.")

    values = df[column]
    result = df.copy()
    result[f"{ROLLING_MEAN_PREFIX}_{column}"] = rolling_mean(values, window)
    result[f"{ROLLING_STD_PREFIX}_{column}"] = rolling_std(values, window)
    result[f"{ROLLING_Z_SCORE_PREFIX}_{column}"] = z_score_window(values, window)
    result[f"{Z_SCORE_PREFIX}_{column}"] = z_score(values)
    logger.debug(
        "Rolling statistics added for '%s' with a window of %d.", column, window
    )
    return result


def _as_series(series: pd.Series | list | tuple) -> pd.Series:
    """Accept a list or tuple in the functions above and return a Series."""
    if isinstance(series, pd.Series):
        return series
    return pd.Series(list(series), dtype="float64")


# ---------------------------------------------------------------------------
# Augmented Dickey-Fuller test
# ---------------------------------------------------------------------------


@dataclass
class ADFResult:
    """Everything the ADF test tells us about one series."""

    adf_statistic: float
    p_value: float
    used_lag: int
    observations: int
    critical_values: dict = field(default_factory=dict)
    significance_level: float = ADF_SIGNIFICANCE_LEVEL
    regression: str = ADF_REGRESSION
    autolag: str = ADF_AUTOLAG
    label: str = ""

    def __post_init__(self) -> None:
        self.critical_values = {
            str(key): float(value) for key, value in self.critical_values.items()
        }
        self.adf_statistic = float(self.adf_statistic)
        self.p_value = float(self.p_value)

    @property
    def is_stationary(self) -> bool:
        """True when the p-value is below the significance level.

        In other words: we reject the "random walk" hypothesis and the series
        behaves like a stable, mean-reverting level.
        """
        return self.p_value < self.significance_level

    def critical_value(self, level: str = "5%") -> float:
        """The critical value for a significance level such as '5%'."""
        if level not in self.critical_values:
            raise KeyError(
                f"'{level}' is not available. Known levels: "
                f"{', '.join(self.critical_values)}"
            )
        return self.critical_values[level]

    def summary(self) -> str:
        """One line telling whether the series is stationary."""
        verdict = "STATIONARY" if self.is_stationary else "NOT STATIONARY"
        name = f"{self.label} " if self.label else ""
        return (
            f"{name}is {verdict} at the {self.significance_level:.0%} level "
            f"(ADF statistic {self.adf_statistic:.3f}, p-value {self.p_value:.4f})."
        )

    def explanation(self) -> str:
        """The same result explained in simple words."""
        compare = "smaller than" if self.is_stationary else "greater than or equal to"
        decision = (
            "we can reject the idea that the series wanders off randomly"
            if self.is_stationary
            else "we cannot reject the idea that the series wanders off randomly"
        )
        meaning = (
            "the average level stays roughly the same over time, so the series "
            "keeps coming back to its mean instead of drifting away"
            if self.is_stationary
            else "the average level drifts over time, so the series does not stay "
            "around a fixed mean"
        )
        subject = self.label or "The series"
        caution = (
            "Stationarity does not mean a trading strategy will be profitable, "
            "but it is the usual first check before looking for one."
        )
        return (
            "What the test does: it checks whether a series stays around a "
            "stable average (stationary) or wanders away over time "
            "(a random walk).\n"
            f"{subject}: the p-value ({self.p_value:.4f}) is {compare} the "
            f"significance level ({self.significance_level:.2f}), so {decision}.\n"
            f"In plain words: {meaning}.\n"
            f"Note: {caution}"
        )

    def to_dict(self) -> dict:
        """Plain dictionary, handy for saving to CSV or JSON."""
        data = asdict(self)
        data["is_stationary"] = self.is_stationary
        data["summary"] = self.summary()
        return data


def adf_test(
    series: pd.Series,
    regression: str = ADF_REGRESSION,
    autolag: str = ADF_AUTOLAG,
    maxlag: int | None = None,
    significance_level: float = ADF_SIGNIFICANCE_LEVEL,
    label: str = "",
) -> ADFResult:
    """Run the Augmented Dickey-Fuller test on a single series.

    Args:
        series: The values to test, for example a price ratio. Missing values
            are ignored.
        regression: "c" for a constant, "ct" to add a trend, "ctt" for a trend
            and a trend squared.
        autolag: How many lags to use: "AIC", "BIC" or "t-statistic".
        maxlag: Maximum number of lags. statsmodels chooses it when None.
        significance_level: Level used to call the series stationary, 0.05 by
            default.
        label: Name of the series, used in the explanation text.

    Returns:
        An ADFResult with the statistic, the p-value, the critical values and a
        plain language explanation.

    Raises:
        StatisticalError: If there is not enough data, the series is constant
            or statsmodels cannot run the test.
    """
    values = _as_series(series).dropna().astype("float64")

    if values.empty:
        raise StatisticalError("There is no data left to test.")
    if len(values) < ADF_MIN_OBSERVATIONS:
        raise StatisticalError(
            f"The ADF test needs at least {ADF_MIN_OBSERVATIONS} observations, "
            f"got {len(values)}."
        )
    if values.nunique() < 2:
        raise StatisticalError(
            "The series does not change at all, so it cannot be tested."
        )

    logger.info(
        "Running the ADF test on %s (%d observations, regression=%s, autolag=%s).",
        label or "the series",
        len(values),
        regression,
        autolag,
    )

    try:
        # statsmodels returns a plain tuple here; the positions are stable.
        # SingularMatrixWarning comes from the internal search for the best
        # number of lags, not from the final model, so it is only logged.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            outcome = adfuller(
                values.to_numpy(),
                regression=regression,
                autolag=autolag,
                maxlag=maxlag,
            )
        for warning in caught:
            logger.debug("statsmodels warning: %s", warning.message)
    except StatisticalError:
        raise
    except Exception as error:  # statsmodels raises ValueError and friends
        raise StatisticalError(
            f"The ADF test could not run: {type(error).__name__}: {error}"
        ) from error

    result = ADFResult(
        adf_statistic=outcome[0],
        p_value=outcome[1],
        used_lag=int(outcome[2]),
        observations=int(outcome[3]),
        critical_values=outcome[4],
        significance_level=significance_level,
        regression=regression,
        autolag=autolag,
        label=label,
    )
    logger.info(result.summary())
    return result


# ---------------------------------------------------------------------------
# Price ratio between two stocks
# ---------------------------------------------------------------------------


def _closes_of(df: pd.DataFrame, ticker: str, column: str = "Close") -> pd.Series:
    """Return one ticker's prices indexed by date, sorted by date."""
    if TICKER_COLUMN not in df.columns:
        raise ValueError("The data needs a Ticker column. Use load_market_data().")
    rows = df[df[TICKER_COLUMN].astype(str) == str(ticker)]
    if rows.empty:
        available = ", ".join(sorted(df[TICKER_COLUMN].astype(str).unique()))
        raise ValueError(f"'{ticker}' is not in the data. Available: {available}")
    if column not in rows.columns:
        raise ValueError(f"Column '{column}' is not in the data.")

    prices = rows[[DATE_COLUMN, column]].copy()
    prices[DATE_COLUMN] = pd.to_datetime(prices[DATE_COLUMN], errors="coerce")
    prices = prices.dropna(subset=[DATE_COLUMN, column])
    prices = prices.sort_values(DATE_COLUMN).set_index(DATE_COLUMN)[column]
    return prices.rename(ticker)


def align_prices(
    df: pd.DataFrame,
    ticker_a: str,
    ticker_b: str,
    column: str = "Close",
) -> pd.DataFrame:
    """Line up the prices of two tickers on their shared dates.

    Args:
        df: Market data holding a Ticker column.
        ticker_a: First ticker, the numerator of the ratio.
        ticker_b: Second ticker, the denominator of the ratio.
        column: Price column to use.

    Returns:
        A frame indexed by date with one column per ticker.

    Raises:
        ValueError: If a ticker or the column is missing, or the two tickers
            have no date in common.
    """
    prices_a = _closes_of(df, ticker_a, column)
    prices_b = _closes_of(df, ticker_b, column)

    aligned = pd.concat([prices_a, prices_b], axis=1, join="inner")
    dropped = len(prices_a.index.union(prices_b.index)) - len(aligned)
    if dropped:
        logger.info(
            "Kept %d shared date(s) for %s and %s, dropped %d.",
            len(aligned),
            ticker_a,
            ticker_b,
            dropped,
        )

    if aligned.empty:
        raise ValueError(
            f"{ticker_a} and {ticker_b} have no date in common, so no ratio can "
            "be calculated."
        )
    aligned.columns = [str(ticker_a), str(ticker_b)]
    return aligned


def price_ratio(
    df: pd.DataFrame,
    ticker_a: str,
    ticker_b: str,
    column: str = "Close",
) -> pd.Series:
    """Ratio of the closing price of two stocks: price of A divided by price of B.

    A rising ratio means A became more expensive relative to B.

    Args:
        df: Market data holding a Ticker column.
        ticker_a: Numerator ticker.
        ticker_b: Denominator ticker.
        column: Price column to use.

    Returns:
        A Series indexed by date, named "Price_Ratio".
    """
    aligned = align_prices(df, ticker_a, ticker_b, column)
    ratio = aligned.iloc[:, 0] / aligned.iloc[:, 1]
    return ratio.replace([np.inf, -np.inf], np.nan).dropna().rename(RATIO_COLUMN)


# ---------------------------------------------------------------------------
# Everything together
# ---------------------------------------------------------------------------


def pairs_ratio_analysis(
    df: pd.DataFrame,
    ticker_a: str,
    ticker_b: str,
    window: int = DEFAULT_ROLLING_WINDOW,
    column: str = "Close",
    regression: str = ADF_REGRESSION,
    autolag: str = ADF_AUTOLAG,
    significance_level: float = ADF_SIGNIFICANCE_LEVEL,
) -> dict:
    """Compare two stocks: price ratio, ADF test and rolling statistics.

    Args:
        df: Market data holding a Ticker column.
        ticker_a: First ticker, the numerator of the ratio.
        ticker_b: Second ticker, the denominator of the ratio.
        window: Window for the rolling mean, standard deviation and Z-score.
        column: Price column to use.
        regression: ADF regression, see adf_test().
        autolag: ADF lag selection, see adf_test().
        significance_level: Level used to call the series stationary.

    Returns:
        A dictionary with the keys ticker_a, ticker_b, label, prices, ratio,
        rolling_mean, rolling_std, z_score, adf, summary and explanation.
    """
    _check_window(window)
    aligned = align_prices(df, ticker_a, ticker_b, column)
    ratio = price_ratio(df, ticker_a, ticker_b, column)
    label = f"The {ticker_a} / {ticker_b} price ratio"

    result = adf_test(
        ratio,
        regression=regression,
        autolag=autolag,
        significance_level=significance_level,
        label=label,
    )

    return {
        "ticker_a": str(ticker_a),
        "ticker_b": str(ticker_b),
        "label": label,
        "prices": aligned,
        "ratio": ratio,
        "rolling_mean": rolling_mean(ratio, window),
        "rolling_std": rolling_std(ratio, window),
        "z_score": z_score_window(ratio, window),
        "adf": result,
        "summary": result.summary(),
        "explanation": result.explanation(),
    }
