"""Command line helper for the Phase 6 trading signals.

    python scripts/generate_signals.py --tickers TCS.NS INFY.NS
    python scripts/generate_signals.py --pair TCS.NS INFY.NS --save

Signals are printed only. No order is ever placed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

# Make the project importable when the script is run directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analysis.signals import (  # noqa: E402
    SignalError,
    combine_signals,
    count_signals,
    crossover_signals,
    pair_signals,
    zscore_signals,
)
from src.config import (  # noqa: E402
    DEFAULT_ROLLING_WINDOW,
    DEFAULT_START,
    DEFAULT_TICKERS,
    FAST_MA_WINDOW,
    REPORTS_DIR,
    SIGNAL_COLUMNS,
    SLOW_MA_WINDOW,
    ZSCORE_BUY_THRESHOLD,
    ZSCORE_SELL_THRESHOLD,
)
from src.data.loader import load_market_data  # noqa: E402
from src.utils.logging_config import get_logger, setup_logging  # noqa: E402

logger = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Create the command line parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Generate Golden Cross, Death Cross and Z-score signals. "
            "Nothing is bought or sold, only reported."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=DEFAULT_TICKERS,
        help="Tickers to scan (default: the 5 Indian stocks).",
    )
    parser.add_argument(
        "--pair",
        nargs=2,
        default=None,
        metavar=("TICKER_A", "TICKER_B"),
        help="Also run the Z-score strategy on the price ratio of these two.",
    )
    parser.add_argument(
        "--start",
        default=DEFAULT_START,
        help="Start date of the data to use, YYYY-MM-DD (default: %(default)s).",
    )
    parser.add_argument(
        "--end",
        default=None,
        help="End date of the data to use, YYYY-MM-DD. Default: today.",
    )
    parser.add_argument(
        "--fast",
        type=int,
        default=FAST_MA_WINDOW,
        help="Days of the quick moving average (default: %(default)s).",
    )
    parser.add_argument(
        "--slow",
        type=int,
        default=SLOW_MA_WINDOW,
        help="Days of the slow moving average (default: %(default)s).",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=DEFAULT_ROLLING_WINDOW,
        help="Days for the rolling Z-score (default: %(default)s).",
    )
    parser.add_argument(
        "--buy-threshold",
        type=float,
        default=ZSCORE_BUY_THRESHOLD,
        help="Z-score below this value is a BUY (default: %(default)s).",
    )
    parser.add_argument(
        "--sell-threshold",
        type=float,
        default=ZSCORE_SELL_THRESHOLD,
        help="Z-score above this value is a SELL (default: %(default)s).",
    )
    parser.add_argument(
        "--include-hold",
        action="store_true",
        help="Also print the HOLD rows of the Z-score strategy.",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save the signals as CSV files in the reports folder.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(REPORTS_DIR),
        help="Where --save writes the files (default: reports).",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=15,
        help="Signals printed per strategy (default: %(default)s).",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Fail instead of downloading a ticker whose CSV file is missing.",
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
        help="Optional path for a log file, for example logs/signals.log.",
    )
    return parser


def print_signals(title: str, signals: pd.DataFrame, rows: int) -> None:
    """Print a short, readable view of a signal table."""
    print()
    print(f"== {title} ==")
    if signals.empty:
        print("No signals for this period.")
        return
    counts = ", ".join(
        f"{name}: {number}" for name, number in count_signals(signals).items()
    )
    print(f"{len(signals)} signal(s) ({counts})")
    columns = list(SIGNAL_COLUMNS)
    for extra in ("Event", "Window"):
        if extra in signals.columns:
            columns.append(extra)
    with pd.option_context("display.width", 200, "display.max_colwidth", 60):
        print(signals[columns].head(rows).to_string(index=False))
    if len(signals) > rows:
        print(f"... {len(signals) - rows} more row(s)")


def main(argv: list[str] | None = None) -> int:
    """Run the signal generation. Returns 0 on success and 1 on failure."""
    args = build_parser().parse_args(argv)
    setup_logging(log_level=args.log_level, log_file=args.log_file)

    tickers = list(args.tickers)
    if args.pair:
        tickers += [ticker for ticker in args.pair if ticker not in tickers]

    logger.info("Loading data for %s.", ", ".join(tickers))
    try:
        data = load_market_data(
            tickers=tickers,
            start=args.start,
            end=args.end,
            download_if_missing=not args.no_download,
        )
    except FileNotFoundError as error:
        print(error)
        return 1

    try:
        crossovers = crossover_signals(data, args.fast, args.slow)
        zscores = zscore_signals(
            data,
            window=args.window,
            buy_threshold=args.buy_threshold,
            sell_threshold=args.sell_threshold,
            include_hold=args.include_hold,
        )
        signals = {"crossovers": crossovers, "zscore": zscores}

        if args.pair:
            ticker_a, ticker_b = args.pair
            signals["pair"] = pair_signals(
                data,
                ticker_a,
                ticker_b,
                window=args.window,
                buy_threshold=args.buy_threshold,
                sell_threshold=args.sell_threshold,
            )

        combined = combine_signals(*signals.values())
    except (ValueError, SignalError) as error:
        print(f"The signals could not be generated: {error}")
        return 1

    print()
    print(
        f"Moving averages: {args.fast} days against {args.slow} days. "
        f"Z-score window: {args.window} days "
        f"(BUY below {args.buy_threshold}, SELL above {args.sell_threshold})."
    )
    labels = {
        "crossovers": "Golden Cross and Death Cross",
        "zscore": "Z-score signals",
    }
    # Built here rather than in the loop: the pair is optional, and formatting
    # its label eagerly would read args.pair[0] when no pair was asked for.
    if args.pair:
        labels["pair"] = f"Price ratio signals ({args.pair[0]} / {args.pair[1]})"

    for name, frame in signals.items():
        print_signals(labels[name], frame, args.rows)

    if args.save:
        target = Path(args.output_dir) / "signals"
        target.mkdir(parents=True, exist_ok=True)
        written = []
        for name, frame in {**signals, "combined": combined}.items():
            if frame.empty:
                continue
            path = target / f"{name}_signals.csv"
            frame.to_csv(path, index=False)
            written.append(path)
        print()
        print("Files written:")
        for path in written:
            print(f"  {path}")

    print()
    print("These are observations, not orders. No trade was placed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
