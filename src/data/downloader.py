"""Download and store historical OHLCV market data using yfinance.

The module is split into small functions so each step can be reused on its
own from a notebook, a script or the dashboard:

    validate_ticker      -> is the symbol valid?
    validate_tickers     -> clean a list of symbols
    validate_date_range  -> are the dates usable?
    clean_dataframe      -> standardise one ticker's raw data
    download_stock_data  -> download one ticker
    download_market_data -> download many tickers and save them
    raw_file_path        -> where a ticker's CSV is stored
    save_to_csv          -> write a DataFrame to disk
    load_from_csv        -> read a saved CSV back

Nothing here deletes or rewrites data: files are written to data/raw/ and are
only overwritten when a new download for the same ticker and dates is run.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Callable, Iterable, Sequence

import pandas as pd
import yfinance as yf

from src.config import (
    DATE_COLUMN,
    DEFAULT_INTERVAL,
    DEFAULT_START,
    DEFAULT_TICKERS,
    OHLCV_COLUMNS,
    RAW_DATA_DIR,
    TICKER_COLUMN,
)
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

# A Yahoo Finance symbol looks like RELIANCE.NS, BRK-B, EURUSD=X or ^GSPC.
TICKER_PATTERN = re.compile(r"(?:\^[A-Z0-9][A-Z0-9.\-]*|[A-Z0-9][A-Z0-9.\-^=]*)")
MAX_TICKER_LENGTH = 25

# Any callable with the yf.download signature (used to make tests offline).
DownloadFunction = Callable[..., pd.DataFrame]


class DataDownloadError(Exception):
    """Base error for every problem in this module."""


class InvalidTickerError(DataDownloadError):
    """The ticker symbol is empty or does not look like a Yahoo symbol."""


class DownloadFailedError(DataDownloadError):
    """yfinance could not fetch the data (network error, bad request...)."""


class EmptyDataError(DataDownloadError):
    """The ticker is valid but no rows came back for the chosen dates."""


class MissingColumnsError(DataDownloadError):
    """The downloaded frame is missing one of the required OHLCV columns."""


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def validate_ticker(ticker: str) -> str:
    """Return the cleaned, upper-case ticker symbol.

    Args:
        ticker: Symbol such as "reliance.ns".

    Returns:
        The cleaned symbol, for example "RELIANCE.NS".

    Raises:
        InvalidTickerError: If the symbol is not a valid Yahoo Finance symbol.
    """
    if not isinstance(ticker, str):
        raise InvalidTickerError(
            f"Ticker must be a string, got {type(ticker).__name__}."
        )

    cleaned = ticker.strip().upper()
    if not cleaned:
        raise InvalidTickerError("Ticker cannot be empty.")
    if len(cleaned) > MAX_TICKER_LENGTH or not TICKER_PATTERN.fullmatch(cleaned):
        raise InvalidTickerError(
            f"'{ticker}' is not a valid ticker symbol. "
            "Example of a valid symbol: RELIANCE.NS"
        )
    return cleaned


def validate_tickers(tickers: Iterable[str]) -> list[str]:
    """Clean a list of tickers, dropping empty, invalid and repeated symbols.

    Args:
        tickers: Symbols to clean, for example ["RELIANCE.NS", "tcs.ns"].

    Returns:
        Valid symbols in the original order, without duplicates.
    """
    valid: list[str] = []
    seen: set[str] = set()
    invalid: list[str] = []

    for ticker in tickers:
        try:
            symbol = validate_ticker(ticker)
        except InvalidTickerError as error:
            invalid.append(str(error))
            continue
        if symbol in seen:
            logger.debug("Ignoring duplicate ticker %s.", symbol)
            continue
        seen.add(symbol)
        valid.append(symbol)

    for message in invalid:
        logger.warning("Skipping invalid ticker: %s", message)

    if not valid:
        logger.warning("No valid tickers left to download.")
    else:
        logger.info("Tickers to download (%d): %s", len(valid), ", ".join(valid))
    return valid


def validate_date_range(
    start: str | None, end: str | None
) -> tuple[str | None, str | None]:
    """Validate the dates and return them as "YYYY-MM-DD" strings.

    Args:
        start: First day to download (inclusive). None means "as early as possible".
        end: Last day to download (exclusive in yfinance). None means "up to today".

    Returns:
        The start and end dates as strings.

    Raises:
        ValueError: If a date cannot be parsed or start is not before end.
    """
    start_date = _parse_date(start, "start") if start is not None else None
    end_date = _parse_date(end, "end") if end is not None else None

    if start_date is not None and end_date is not None and start_date >= end_date:
        raise ValueError(
            f"start date ({start_date}) must be earlier than end date ({end_date})."
        )
    return start_date, end_date


def _parse_date(value: str, label: str) -> str:
    """Convert a date-like value to "YYYY-MM-DD" or raise ValueError."""
    try:
        return pd.Timestamp(value).date().isoformat()
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Invalid {label} date: {value!r}. Use the format YYYY-MM-DD."
        ) from error


# ---------------------------------------------------------------------------
# Cleaning helpers
# ---------------------------------------------------------------------------


def clean_dataframe(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Turn one ticker's raw yfinance frame into a clean OHLCV table.

    Steps: rename columns, keep only the required ones, parse dates, sort by
    date, drop duplicate dates and drop rows with missing values.

    Args:
        df: Raw frame coming from yfinance.
        ticker: The symbol, used for log messages only.

    Returns:
        A DataFrame with the columns Date, Open, High, Low, Close, Volume.

    Raises:
        EmptyDataError: If the frame is empty or empty after cleaning.
        MissingColumnsError: If a required column is absent.
    """
    if df is None or df.empty:
        raise EmptyDataError(f"No data returned for '{ticker}'.")

    df = df.copy()

    # With a MultiIndex the first level holds the field (Close, Volume...).
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [str(level[0]) for level in df.columns]

    # The date usually sits in the index; move it to a "Date" column.
    # Some sources give it as a column already, so only touch the index then.
    if not _has_column(df, DATE_COLUMN):
        index_name_is_date = (
            str(df.index.name or "").strip().lower() == DATE_COLUMN.lower()
        )
        if isinstance(df.index, pd.DatetimeIndex) or index_name_is_date:
            df.index.name = DATE_COLUMN

    df = df.reset_index()
    df = _rename_columns(df)

    missing = [
        column for column in [DATE_COLUMN, *OHLCV_COLUMNS] if column not in df.columns
    ]
    if missing:
        raise MissingColumnsError(
            f"'{ticker}' is missing required column(s): {', '.join(missing)}."
        )

    extra = [
        column for column in df.columns if column not in [DATE_COLUMN, *OHLCV_COLUMNS]
    ]
    if extra:
        logger.debug(
            "Ignoring extra column(s) for %s: %s", ticker, ", ".join(map(str, extra))
        )

    df = df[[DATE_COLUMN, *OHLCV_COLUMNS]].copy()

    df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN], errors="coerce")
    invalid_dates = int(df[DATE_COLUMN].isna().sum())
    if invalid_dates:
        logger.warning(
            "%s: dropped %d row(s) with an unreadable date.", ticker, invalid_dates
        )
        df = df.dropna(subset=[DATE_COLUMN])

    df = df.sort_values(DATE_COLUMN, kind="stable")

    duplicates = int(df[DATE_COLUMN].duplicated().sum())
    if duplicates:
        logger.warning(
            "%s: removed %d duplicate date(s), kept the last row.", ticker, duplicates
        )
        df = df.drop_duplicates(subset=[DATE_COLUMN], keep="last")

    for column in OHLCV_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    missing_rows = int(df[list(OHLCV_COLUMNS)].isna().any(axis=1).sum())
    if missing_rows:
        logger.warning(
            "%s: dropped %d row(s) with missing values.", ticker, missing_rows
        )
        df = df.dropna(subset=OHLCV_COLUMNS)

    if df.empty:
        raise EmptyDataError(f"No usable rows left for '{ticker}' after cleaning.")

    logger.debug("%s: %d clean row(s) ready.", ticker, len(df))
    return df.reset_index(drop=True)


def _has_column(df: pd.DataFrame, column: str) -> bool:
    """True if the frame already has a column with that name, ignoring case."""
    return any(str(name).strip().lower() == column.lower() for name in df.columns)


def _rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename columns to their canonical names, ignoring letter case."""
    lookup = {str(column).strip().lower(): column for column in df.columns}
    rename_map = {}
    for wanted in [DATE_COLUMN, *OHLCV_COLUMNS]:
        actual = lookup.get(wanted.lower())
        if actual is not None:
            rename_map[actual] = wanted
    return df.rename(columns=rename_map)


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------


def download_stock_data(
    ticker: str,
    start: str = DEFAULT_START,
    end: str | None = None,
    interval: str = DEFAULT_INTERVAL,
    downloader: DownloadFunction | None = None,
) -> pd.DataFrame:
    """Download the price history of a single ticker.

    Args:
        ticker: Symbol to download, for example "RELIANCE.NS".
        start: First day to download (inclusive).
        end: Last day to download (exclusive, as in yfinance). None = today.
        interval: Bar size, "1d" by default.
        downloader: Optional replacement for yf.download (used by tests).

    Returns:
        A clean DataFrame with Date, Open, High, Low, Close, Volume.

    Raises:
        InvalidTickerError: If the symbol is not valid.
        ValueError: If the date range is not valid.
        DownloadFailedError: If yfinance raises an error.
        EmptyDataError: If no rows come back.
        MissingColumnsError: If the OHLCV columns are incomplete.
    """
    symbol = validate_ticker(ticker)
    start_date, end_date = validate_date_range(start, end)
    fetch = downloader if downloader is not None else yf.download

    logger.info(
        "Downloading %s from %s to %s...",
        symbol,
        start_date or "start",
        end_date or "today",
    )
    try:
        raw = fetch(
            symbol,
            start=start_date,
            end=end_date,
            interval=interval,
            auto_adjust=False,
            actions=False,
            progress=False,
            multi_level_index=False,
        )
    except Exception as error:  # yfinance raises many different error types
        raise DownloadFailedError(
            f"Download failed for '{symbol}': {type(error).__name__}: {error}"
        ) from error

    if raw is None or raw.empty:
        raise EmptyDataError(
            f"No data for '{symbol}' between {start_date or 'the beginning'} and {end_date or 'today'}."
        )

    df = clean_dataframe(raw, symbol)
    logger.info(
        "Downloaded %s: %d rows (%s to %s).",
        symbol,
        len(df),
        df[DATE_COLUMN].iloc[0].date(),
        df[DATE_COLUMN].iloc[-1].date(),
    )
    return df


def download_market_data(
    tickers: Sequence[str] | None = None,
    start: str = DEFAULT_START,
    end: str | None = None,
    output_dir: str | Path = RAW_DATA_DIR,
    save: bool = True,
    save_combined: bool = True,
    interval: str = DEFAULT_INTERVAL,
    downloader: DownloadFunction | None = None,
) -> pd.DataFrame:
    """Download several tickers, save them to data/raw/ and combine the results.

    A ticker that fails is logged and skipped so the other tickers still work.

    Args:
        tickers: Symbols to download. Defaults to the project's Indian stocks.
        start: First day to download (inclusive).
        end: Last day to download (exclusive). None = today.
        output_dir: Folder for the CSV files, data/raw/ by default.
        save: Set to False to download without writing files.
        save_combined: Also write one CSV holding every ticker.
        interval: Bar size, "1d" by default.
        downloader: Optional replacement for yf.download (used by tests).

    Returns:
        One DataFrame with Date, Open, High, Low, Close, Volume and Ticker.
    """
    symbols = validate_tickers(tickers if tickers is not None else DEFAULT_TICKERS)
    start_date, end_date = validate_date_range(start, end)

    frames: list[pd.DataFrame] = []
    for symbol in symbols:
        try:
            df = download_stock_data(
                symbol, start_date or DEFAULT_START, end_date, interval, downloader
            )
        except (DataDownloadError, ValueError) as error:
            logger.error("Giving up on '%s': %s", symbol, error)
            continue

        df[TICKER_COLUMN] = symbol
        if save:
            save_to_csv(df, raw_file_path(symbol, start_date, end_date, output_dir))
        frames.append(df)

    if not frames:
        logger.error("No data could be downloaded for any ticker.")
        return _empty_combined_frame()

    combined = (
        pd.concat(frames, ignore_index=True)
        .sort_values([TICKER_COLUMN, DATE_COLUMN])
        .reset_index(drop=True)
    )

    if save and save_combined:
        save_to_csv(combined, combined_file_path(start_date, end_date, output_dir))

    logger.info(
        "Finished: %d of %d ticker(s) downloaded, %d rows in total.",
        len(frames),
        len(symbols),
        len(combined),
    )
    return combined


def _empty_combined_frame() -> pd.DataFrame:
    """Return an empty frame with the expected columns."""
    return pd.DataFrame(columns=[DATE_COLUMN, *OHLCV_COLUMNS, TICKER_COLUMN])


# ---------------------------------------------------------------------------
# Storage helpers
# ---------------------------------------------------------------------------


def raw_file_path(
    ticker: str,
    start: str | None = None,
    end: str | None = None,
    output_dir: str | Path = RAW_DATA_DIR,
) -> Path:
    """Build the CSV path for one ticker.

    Args:
        ticker: Symbol, used to build a safe file name.
        start: Start date of the download, added to the file name.
        end: End date of the download, added to the file name.
        output_dir: Folder that will hold the file.

    Returns:
        For example data/raw/RELIANCE_NS_2018-01-01_2024-01-01.csv
    """
    symbol = validate_ticker(ticker)
    parts = [
        symbol.replace(".", "_")
        .replace("-", "_")
        .replace("^", "IDX_")
        .replace("=", "_")
    ]
    if start:
        parts.append(_parse_date(start, "start"))
    if end:
        parts.append(_parse_date(end, "end"))
    return Path(output_dir) / f"{'_'.join(parts)}.csv"


def combined_file_path(
    start: str | None = None,
    end: str | None = None,
    output_dir: str | Path = RAW_DATA_DIR,
) -> Path:
    """Build the CSV path that holds every ticker in one table."""
    parts = ["all_tickers"]
    if start:
        parts.append(_parse_date(start, "start"))
    if end:
        parts.append(_parse_date(end, "end"))
    return Path(output_dir) / f"{'_'.join(parts)}.csv"


def save_to_csv(df: pd.DataFrame, path: str | Path) -> Path:
    """Write a DataFrame to a CSV file and log the result."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(file_path, index=False)
    logger.info("Saved %d row(s) to %s", len(df), file_path)
    return file_path


def load_from_csv(path: str | Path) -> pd.DataFrame:
    """Read a CSV file written by save_to_csv back into a DataFrame."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"No such file: {file_path}")
    df = pd.read_csv(file_path)
    if DATE_COLUMN in df.columns:
        df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN], errors="coerce")
    logger.debug("Loaded %d row(s) from %s", len(df), file_path)
    return df
