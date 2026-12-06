"""Load downloaded market data so the analysis step can use it.

`load_market_data()` reads the CSV files created in Phase 2 and, when a file is
missing, downloads it with the Phase 2 downloader.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import (
    DATE_COLUMN,
    DEFAULT_START,
    DEFAULT_TICKERS,
    OHLCV_COLUMNS,
    RAW_DATA_DIR,
    TICKER_COLUMN,
)
from src.data.downloader import (
    DataDownloadError,
    download_stock_data,
    load_from_csv,
    raw_file_path,
    save_to_csv,
    validate_tickers,
)
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

REQUIRED_COLUMNS = [DATE_COLUMN, *OHLCV_COLUMNS]


def load_market_data(
    tickers: list[str] | None = None,
    start: str = DEFAULT_START,
    end: str | None = None,
    output_dir: str | Path = RAW_DATA_DIR,
    download_if_missing: bool = True,
) -> pd.DataFrame:
    """Load one table holding every requested ticker.

    Args:
        tickers: Symbols to load. Defaults to the project's Indian stocks.
        start: Start date, used to find the right CSV file and to download it.
        end: End date, used the same way. None means up to today.
        output_dir: Folder holding the CSV files (data/raw/ by default).
        download_if_missing: Download and save a ticker when its file is absent.

    Returns:
        A DataFrame with Date, Open, High, Low, Close, Volume and Ticker,
        sorted by ticker and date.
    """
    symbols = validate_tickers(tickers if tickers is not None else DEFAULT_TICKERS)
    frames: list[pd.DataFrame] = []

    for symbol in symbols:
        path = raw_file_path(symbol, start, end, output_dir)
        if path.exists():
            df = load_from_csv(path)
            logger.info("Loaded %s from %s (%d rows).", symbol, path.name, len(df))
        elif download_if_missing:
            logger.info("No CSV for %s yet, downloading it now.", symbol)
            try:
                df = download_stock_data(symbol, start, end)
            except DataDownloadError as error:
                logger.error("Giving up on '%s': %s", symbol, error)
                continue
            save_to_csv(df.assign(**{TICKER_COLUMN: symbol}), path)
        else:
            logger.warning("Missing file for %s: %s", symbol, path)
            continue

        frames.append(prepare_frame(df, symbol))

    if not frames:
        raise FileNotFoundError(
            f"No market data available for {', '.join(symbols)}. Run scripts/download_data.py first."
        )

    combined = (
        pd.concat(frames, ignore_index=True)
        .sort_values([TICKER_COLUMN, DATE_COLUMN])
        .reset_index(drop=True)
    )
    logger.info(
        "Loaded %d row(s) for %d ticker(s).",
        len(combined),
        combined[TICKER_COLUMN].nunique(),
    )
    return combined


def prepare_frame(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Return one ticker's rows with the Ticker column added and dates parsed."""
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"'{ticker}' is missing column(s): {', '.join(missing)}.")

    df = df.copy()
    df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN], errors="coerce")
    df = df.dropna(subset=[DATE_COLUMN])
    df[TICKER_COLUMN] = ticker
    df = df.sort_values(DATE_COLUMN).reset_index(drop=True)
    return df[[DATE_COLUMN, *OHLCV_COLUMNS, TICKER_COLUMN]]


def split_by_ticker(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Split a combined table into one DataFrame per ticker.

    Args:
        df: Table with a Ticker column.

    Returns:
        A dictionary of ticker -> DataFrame.
    """
    if TICKER_COLUMN not in df.columns:
        return {"": df.reset_index(drop=True)}
    return {
        str(ticker): group.reset_index(drop=True)
        for ticker, group in df.groupby(TICKER_COLUMN, sort=True)
    }
