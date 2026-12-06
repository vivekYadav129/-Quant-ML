"""Command line tool to download historical market data.

Examples:
    python scripts/download_data.py
    python scripts/download_data.py --tickers RELIANCE.NS TCS.NS --start 2020-01-01
    python scripts/download_data.py --end 2024-01-01 --no-save
"""

import argparse
import sys
from pathlib import Path

# Allow "python scripts/download_data.py" from anywhere in the project.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# The imports below must come after the path setup above.
from src.config import (  # noqa: E402
    DATE_COLUMN,
    DEFAULT_START,
    DEFAULT_TICKERS,
    RAW_DATA_DIR,
    TICKER_COLUMN,
)
from src.data.downloader import download_market_data  # noqa: E402
from src.utils.logging_config import setup_logging  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Create the command line parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Download historical OHLCV data with yfinance and store it in data/raw/."
        )
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=DEFAULT_TICKERS,
        help="Ticker symbols to download (default: the 5 Indian stocks).",
    )
    parser.add_argument(
        "--start",
        default=DEFAULT_START,
        help="First day to download, YYYY-MM-DD (default: %(default)s).",
    )
    parser.add_argument(
        "--end",
        default=None,
        help="Last day to download, YYYY-MM-DD (exclusive). Default: today.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(RAW_DATA_DIR),
        help="Folder for the CSV files (default: data/raw).",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Download the data but do not write any file.",
    )
    parser.add_argument(
        "--no-combined",
        action="store_true",
        help="Do not write the extra CSV that holds every ticker.",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging level (default: %(default)s).",
    )
    parser.add_argument(
        "--log-file",
        default=None,
        help="Optional path for a log file, for example logs/downloader.log.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the downloader. Returns 0 on success and 1 if nothing was downloaded."""
    args = build_parser().parse_args(argv)
    setup_logging(log_level=args.log_level, log_file=args.log_file)

    data = download_market_data(
        tickers=args.tickers,
        start=args.start,
        end=args.end,
        output_dir=args.output_dir,
        save=not args.no_save,
        save_combined=not args.no_combined,
    )

    if data.empty:
        print("No data was downloaded. Check the log messages above.")
        return 1

    print()
    print(f"Rows downloaded : {len(data)}")
    print(f"Tickers         : {', '.join(sorted(data[TICKER_COLUMN].unique()))}")
    print(
        f"Date range      : {data[DATE_COLUMN].min().date()}"
        f" to {data[DATE_COLUMN].max().date()}"
    )
    if not args.no_save:
        print(f"Files written to: {args.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
