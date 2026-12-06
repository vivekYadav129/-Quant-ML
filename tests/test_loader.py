"""Unit tests for loading the data downloaded in Phase 2."""

import pandas as pd
import pytest

from src.config import DATE_COLUMN, OHLCV_COLUMNS, TICKER_COLUMN
from src.data.downloader import raw_file_path
from src.data.loader import load_market_data, prepare_frame, split_by_ticker

CLOSES = [100.0, 101.0, 99.0]
START = "2024-01-01"
END = "2024-02-01"


def write_csv(directory, ticker="TCS.NS", closes=CLOSES):
    """Write a small CSV file named exactly like a Phase 2 download."""
    path = raw_file_path(ticker, START, END, directory)
    pd.DataFrame(
        {
            DATE_COLUMN: ["2024-01-01", "2024-01-02", "2024-01-03"],
            "Open": closes,
            "High": [value + 1 for value in closes],
            "Low": [value - 1 for value in closes],
            "Close": closes,
            "Volume": [100, 200, 300],
            TICKER_COLUMN: ticker,
        }
    ).to_csv(path, index=False)
    return path


def test_prepare_frame_adds_the_ticker_and_parses_dates():
    raw = pd.DataFrame(
        {
            DATE_COLUMN: ["2024-01-02", "2024-01-01"],
            "Open": [1, 2],
            "High": [1, 2],
            "Low": [1, 2],
            "Close": CLOSES[:2],
            "Volume": [1, 2],
        }
    )
    result = prepare_frame(raw, "INFY.NS")

    assert result[TICKER_COLUMN].unique().tolist() == ["INFY.NS"]
    assert list(result.columns) == [DATE_COLUMN, *OHLCV_COLUMNS, TICKER_COLUMN]
    assert result[DATE_COLUMN].is_monotonic_increasing
    assert pd.api.types.is_datetime64_any_dtype(result[DATE_COLUMN])


def test_prepare_frame_rejects_missing_columns():
    with pytest.raises(ValueError, match="Volume"):
        prepare_frame(pd.DataFrame({"Date": ["2024-01-01"], "Close": [1.0]}), "TCS.NS")


def test_load_market_data_reads_existing_files(tmp_path):
    write_csv(tmp_path, "TCS.NS")
    write_csv(tmp_path, "INFY.NS")
    data = load_market_data(
        ["TCS.NS", "INFY.NS"],
        start=START,
        end=END,
        output_dir=tmp_path,
        download_if_missing=False,
    )

    assert sorted(data[TICKER_COLUMN].unique()) == ["INFY.NS", "TCS.NS"]
    assert len(data) == 6
    assert list(data.columns) == [DATE_COLUMN, *OHLCV_COLUMNS, TICKER_COLUMN]


def test_load_market_data_sorts_by_ticker_and_date(tmp_path):
    write_csv(tmp_path, "TCS.NS")
    data = load_market_data(
        ["TCS.NS"], start=START, end=END, output_dir=tmp_path, download_if_missing=False
    )
    assert data[DATE_COLUMN].is_monotonic_increasing
    assert data["Close"].tolist() == CLOSES  # the CSV was written in order


def test_load_market_data_can_fail_instead_of_downloading(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_market_data(
            ["TCS.NS"],
            start=START,
            end=END,
            output_dir=tmp_path,
            download_if_missing=False,
        )


def test_load_market_data_skips_unknown_tickers(tmp_path):
    write_csv(tmp_path, "TCS.NS")
    with pytest.raises(FileNotFoundError):
        load_market_data(
            ["NOPE.NS"],
            start=START,
            end=END,
            output_dir=tmp_path,
            download_if_missing=False,
        )


def test_load_market_data_downloads_missing_files(tmp_path, monkeypatch):
    from src.data import loader

    def fake_download(symbol, start, end):
        return pd.DataFrame(
            {
                DATE_COLUMN: ["2024-01-01", "2024-01-02"],
                "Open": [1.0, 2.0],
                "High": [2.0, 3.0],
                "Low": [0.5, 1.0],
                "Close": [1.5, 2.5],
                "Volume": [10, 20],
            }
        )

    monkeypatch.setattr(loader, "download_stock_data", fake_download)
    data = load_market_data(
        ["TCS.NS"], start=START, end=END, output_dir=tmp_path, download_if_missing=True
    )

    assert data[TICKER_COLUMN].unique().tolist() == ["TCS.NS"]
    assert raw_file_path("TCS.NS", START, END, tmp_path).exists()


def test_split_by_ticker_returns_one_frame_each(tmp_path):
    write_csv(tmp_path, "TCS.NS")
    write_csv(tmp_path, "INFY.NS")
    data = load_market_data(
        ["TCS.NS", "INFY.NS"],
        start=START,
        end=END,
        output_dir=tmp_path,
        download_if_missing=False,
    )
    groups = split_by_ticker(data)

    assert sorted(groups) == ["INFY.NS", "TCS.NS"]
    assert len(groups["TCS.NS"]) == 3
    assert groups["TCS.NS"].index.tolist() == [0, 1, 2]


def test_split_by_ticker_without_ticker_column():
    frame = pd.DataFrame({"Close": [1.0, 2.0]})
    assert list(split_by_ticker(frame)) == [""]
