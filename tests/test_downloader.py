"""Unit tests for the market data downloader.

The tests never touch the internet: a small fake replaces yf.download.
"""

import logging

import pandas as pd
import pytest

from src.config import DATE_COLUMN, OHLCV_COLUMNS, TICKER_COLUMN
from src.data import downloader as dl
from src.utils.logging_config import setup_logging

# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------


def build_frame(rows):
    """Build a yfinance-like frame (Date index + OHLCV columns) from dict rows."""
    if not rows:
        empty = pd.DataFrame(columns=OHLCV_COLUMNS)
        empty.index = pd.DatetimeIndex([], name=DATE_COLUMN)
        return empty
    df = pd.DataFrame(rows)
    df.index = pd.DatetimeIndex(pd.to_datetime(df.pop(DATE_COLUMN)))
    df.index.name = DATE_COLUMN
    return df


def make_row(date, close=100.0, volume=1000):
    """Return one OHLCV row."""
    return {
        DATE_COLUMN: date,
        "Open": close - 1,
        "High": close + 2,
        "Low": close - 3,
        "Close": close,
        "Volume": volume,
    }


def sample_rows(start="2024-01-01", days=3, ticker_offset=0):
    """Return a few consecutive trading days as raw rows."""
    dates = pd.bdate_range(start=start, periods=days)
    return [
        make_row(date.date(), close=100 + ticker_offset + i)
        for i, date in enumerate(dates)
    ]


class FakeDownloader:
    """Stand-in for yf.download that returns canned frames."""

    def __init__(self, frames=None, errors=None):
        self.frames = frames or {}
        self.errors = errors or {}
        self.calls = []

    def __call__(self, ticker, **kwargs):
        self.calls.append((ticker, kwargs))
        if ticker in self.errors:
            raise self.errors[ticker]
        return self.frames.get(ticker)


@pytest.fixture(autouse=True)
def quiet_logging():
    """Keep test output clean but still allow assertions on log records."""
    logger = setup_logging(log_level="DEBUG")
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    logger.addHandler(handler)
    yield records
    logger.removeHandler(handler)


# ---------------------------------------------------------------------------
# validate_ticker
# ---------------------------------------------------------------------------


def test_validate_ticker_cleans_symbol():
    assert dl.validate_ticker("  reliance.ns ") == "RELIANCE.NS"
    assert dl.validate_ticker("TCS.NS") == "TCS.NS"


@pytest.mark.parametrize(
    "bad_ticker",
    ["", "   ", "RELIANCE NS", "R3L!ANCE", "^", "A" * 40, None, 123],
)
def test_validate_ticker_rejects_invalid_symbols(bad_ticker):
    with pytest.raises(dl.InvalidTickerError):
        dl.validate_ticker(bad_ticker)


def test_validate_tickers_drops_invalid_and_duplicates():
    symbols = dl.validate_tickers(
        ["RELIANCE.NS", "reliance.ns", "BAD SYMBOL", "TCS.NS"]
    )
    assert symbols == ["RELIANCE.NS", "TCS.NS"]


def test_validate_tickers_logs_skipped_symbols(quiet_logging):
    dl.validate_tickers(["RELIANCE.NS", "BAD SYMBOL"])
    messages = [record.getMessage() for record in quiet_logging]
    assert any("BAD SYMBOL" in message for message in messages)


# ---------------------------------------------------------------------------
# validate_date_range
# ---------------------------------------------------------------------------


def test_validate_date_range_normalises_dates():
    assert dl.validate_date_range("2020-1-5", "2021-02-03") == (
        "2020-01-05",
        "2021-02-03",
    )


def test_validate_date_range_allows_open_end():
    assert dl.validate_date_range("2020-01-05", None) == ("2020-01-05", None)
    assert dl.validate_date_range(None, None) == (None, None)


@pytest.mark.parametrize(
    "start,end",
    [("2021-01-01", "2020-01-01"), ("2021-01-01", "2021-01-01")],
)
def test_validate_date_range_rejects_reversed_range(start, end):
    with pytest.raises(ValueError, match="earlier"):
        dl.validate_date_range(start, end)


def test_validate_date_range_rejects_unparsable_date():
    with pytest.raises(ValueError, match="Invalid start date"):
        dl.validate_date_range("not-a-date", None)


# ---------------------------------------------------------------------------
# clean_dataframe
# ---------------------------------------------------------------------------


def test_clean_dataframe_keeps_only_ohlcv_columns():
    raw = build_frame(sample_rows())
    raw["Adj Close"] = 99.0
    df = dl.clean_dataframe(raw, "TCS.NS")
    assert list(df.columns) == [DATE_COLUMN, *OHLCV_COLUMNS]
    assert "Adj Close" not in list(df.columns)


def test_clean_dataframe_is_sorted_and_typed():
    rows = list(reversed(sample_rows()))
    df = dl.clean_dataframe(build_frame(rows), "TCS.NS")
    assert df[DATE_COLUMN].is_monotonic_increasing
    assert pd.api.types.is_numeric_dtype(df["Close"])
    assert pd.api.types.is_numeric_dtype(df["Volume"])


def test_clean_dataframe_removes_duplicate_dates():
    rows = sample_rows(days=2)
    duplicated = rows + [make_row(rows[0][DATE_COLUMN], close=999)]
    df = dl.clean_dataframe(build_frame(duplicated), "TCS.NS")
    assert len(df) == 2
    # The last row of a duplicated date wins.
    duplicate_close = df.loc[
        df[DATE_COLUMN] == pd.Timestamp(rows[0][DATE_COLUMN]), "Close"
    ]
    assert duplicate_close.iloc[0] == 999


def test_clean_dataframe_drops_missing_values():
    rows = sample_rows(days=3)
    rows[1]["Close"] = None
    df = dl.clean_dataframe(build_frame(rows), "TCS.NS")
    assert len(df) == 2
    assert not df.isna().any().any()


def test_clean_dataframe_handles_multiindex_columns():
    raw = build_frame(sample_rows())
    raw.columns = pd.MultiIndex.from_tuples(
        [(column, "TCS.NS") for column in raw.columns]
    )
    df = dl.clean_dataframe(raw, "TCS.NS")
    assert list(df.columns) == [DATE_COLUMN, *OHLCV_COLUMNS]
    assert len(df) == 3


def test_clean_dataframe_accepts_date_column_instead_of_index():
    raw = build_frame(sample_rows())
    raw = raw.reset_index()  # Date becomes a normal column
    df = dl.clean_dataframe(raw, "TCS.NS")
    assert len(df) == 3


def test_clean_dataframe_reports_missing_columns():
    raw = build_frame(sample_rows()).drop(columns=["Volume"])
    with pytest.raises(dl.MissingColumnsError, match="Volume"):
        dl.clean_dataframe(raw, "TCS.NS")


@pytest.mark.parametrize("bad_frame", [None, pd.DataFrame()])
def test_clean_dataframe_rejects_empty_input(bad_frame):
    with pytest.raises(dl.EmptyDataError):
        dl.clean_dataframe(bad_frame, "TCS.NS")


# ---------------------------------------------------------------------------
# download_stock_data
# ---------------------------------------------------------------------------


def test_download_stock_data_returns_clean_frame():
    fake = FakeDownloader({"TCS.NS": build_frame(sample_rows(days=4))})
    df = dl.download_stock_data("tcs.ns", "2024-01-01", "2024-02-01", downloader=fake)

    assert len(df) == 4
    assert list(df.columns) == [DATE_COLUMN, *OHLCV_COLUMNS]

    ticker, kwargs = fake.calls[0]
    assert ticker == "TCS.NS"
    assert kwargs["start"] == "2024-01-01"
    assert kwargs["end"] == "2024-02-01"
    assert kwargs["auto_adjust"] is False
    assert kwargs["progress"] is False


def test_download_stock_data_uses_unadjusted_prices():
    """auto_adjust=False keeps the raw Open/High/Low/Close values."""
    fake = FakeDownloader({"TCS.NS": build_frame(sample_rows(days=1))})
    dl.download_stock_data("TCS.NS", "2024-01-01", "2024-02-01", downloader=fake)
    assert fake.calls[0][1]["auto_adjust"] is False


def test_download_stock_data_wraps_network_errors():
    fake = FakeDownloader(errors={"TCS.NS": ConnectionError("network is down")})
    with pytest.raises(dl.DownloadFailedError, match="network is down"):
        dl.download_stock_data("TCS.NS", "2024-01-01", "2024-02-01", downloader=fake)


def test_download_stock_data_raises_on_empty_response():
    fake = FakeDownloader({"TCS.NS": None})
    with pytest.raises(dl.EmptyDataError):
        dl.download_stock_data("TCS.NS", "2024-01-01", "2024-02-01", downloader=fake)


def test_download_stock_data_validates_ticker_before_calling_yfinance():
    fake = FakeDownloader()
    with pytest.raises(dl.InvalidTickerError):
        dl.download_stock_data(
            "NOT A TICKER", "2024-01-01", "2024-02-01", downloader=fake
        )
    assert fake.calls == []


def test_download_stock_data_validates_dates():
    fake = FakeDownloader()
    with pytest.raises(ValueError):
        dl.download_stock_data("TCS.NS", "2024-02-01", "2024-01-01", downloader=fake)
    assert fake.calls == []


# ---------------------------------------------------------------------------
# Paths and storage
# ---------------------------------------------------------------------------


def test_raw_file_path_is_inside_output_dir_and_filesafe(tmp_path):
    path = dl.raw_file_path("RELIANCE.NS", "2018-01-01", "2024-01-01", tmp_path)
    assert path.parent == tmp_path
    assert path.name == "RELIANCE_NS_2018-01-01_2024-01-01.csv"


def test_raw_file_path_without_dates_uses_only_the_ticker(tmp_path):
    assert dl.raw_file_path("INFY.NS", None, None, tmp_path).name == "INFY_NS.csv"


def test_combined_file_path_mentions_all_tickers(tmp_path):
    assert (
        dl.combined_file_path("2020-01-01", None, tmp_path).name
        == "all_tickers_2020-01-01.csv"
    )


def test_save_and_load_csv_roundtrip(tmp_path):
    df = dl.clean_dataframe(build_frame(sample_rows()), "TCS.NS")
    path = dl.save_to_csv(df, tmp_path / "TCS_NS.csv")

    assert path.exists()
    loaded = dl.load_from_csv(path)
    assert list(loaded.columns) == [DATE_COLUMN, *OHLCV_COLUMNS]
    assert len(loaded) == len(df)
    assert pd.api.types.is_datetime64_any_dtype(loaded[DATE_COLUMN])


def test_load_from_csv_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        dl.load_from_csv(tmp_path / "does_not_exist.csv")


# ---------------------------------------------------------------------------
# download_market_data
# ---------------------------------------------------------------------------


def two_ticker_fake():
    return FakeDownloader(
        {
            "RELIANCE.NS": build_frame(sample_rows(days=3, ticker_offset=0)),
            "TCS.NS": build_frame(sample_rows(days=2, ticker_offset=1000)),
        }
    )


def test_download_market_data_combines_and_saves_all_tickers(tmp_path):
    df = dl.download_market_data(
        ["RELIANCE.NS", "TCS.NS"],
        "2024-01-01",
        "2024-02-01",
        output_dir=tmp_path,
        downloader=two_ticker_fake(),
    )

    assert sorted(df[TICKER_COLUMN].unique()) == ["RELIANCE.NS", "TCS.NS"]
    assert list(df.columns) == [DATE_COLUMN, *OHLCV_COLUMNS, TICKER_COLUMN]
    assert len(df) == 5

    files = sorted(path.name for path in tmp_path.glob("*.csv"))
    assert files == [
        "RELIANCE_NS_2024-01-01_2024-02-01.csv",
        "TCS_NS_2024-01-01_2024-02-01.csv",
        "all_tickers_2024-01-01_2024-02-01.csv",
    ]


def test_download_market_data_skips_failures_and_continues(tmp_path):
    fake = FakeDownloader(
        frames={"TCS.NS": build_frame(sample_rows(days=2))},
        errors={"RELIANCE.NS": ConnectionError("timeout")},
    )
    df = dl.download_market_data(
        ["RELIANCE.NS", "BAD SYMBOL", "TCS.NS"],
        "2024-01-01",
        "2024-02-01",
        output_dir=tmp_path,
        downloader=fake,
    )

    assert df[TICKER_COLUMN].unique().tolist() == ["TCS.NS"]
    assert [path.name for path in tmp_path.glob("TCS*.csv")] == [
        "TCS_NS_2024-01-01_2024-02-01.csv"
    ]


def test_download_market_data_logs_each_failure(quiet_logging):
    fake = FakeDownloader(
        frames={"TCS.NS": build_frame(sample_rows(days=1))},
        errors={"RELIANCE.NS": ConnectionError("timeout")},
    )
    dl.download_market_data(
        ["RELIANCE.NS", "TCS.NS"],
        "2024-01-01",
        "2024-02-01",
        output_dir=None,
        save=False,
        downloader=fake,
    )
    errors = [
        record.getMessage()
        for record in quiet_logging
        if record.levelno >= logging.ERROR
    ]
    assert any("RELIANCE.NS" in message for message in errors)


def test_download_market_data_returns_empty_frame_when_everything_fails(tmp_path):
    fake = FakeDownloader(errors={"RELIANCE.NS": ConnectionError("timeout")})
    df = dl.download_market_data(
        ["RELIANCE.NS"],
        "2024-01-01",
        "2024-02-01",
        output_dir=tmp_path,
        downloader=fake,
    )

    assert df.empty
    assert list(df.columns) == [DATE_COLUMN, *OHLCV_COLUMNS, TICKER_COLUMN]
    assert list(tmp_path.glob("*.csv")) == []


def test_download_market_data_without_save_writes_no_files(tmp_path):
    dl.download_market_data(
        ["RELIANCE.NS", "TCS.NS"],
        "2024-01-01",
        "2024-02-01",
        output_dir=tmp_path,
        save=False,
        downloader=two_ticker_fake(),
    )
    assert list(tmp_path.glob("*.csv")) == []


def test_download_market_data_rejects_bad_date_range(tmp_path):
    fake = FakeDownloader()
    with pytest.raises(ValueError):
        dl.download_market_data(
            ["TCS.NS"], "2024-02-01", "2024-01-01", output_dir=tmp_path, downloader=fake
        )
    assert fake.calls == []


def test_default_tickers_are_valid_indian_symbols():
    assert dl.DEFAULT_TICKERS == [
        "RELIANCE.NS",
        "TCS.NS",
        "INFY.NS",
        "HDFCBANK.NS",
        "ICICIBANK.NS",
    ]
    assert dl.validate_tickers(dl.DEFAULT_TICKERS) == dl.DEFAULT_TICKERS
