"""Command line tool for the quantitative analysis.

Examples:
    python scripts/analyze_market.py
    python scripts/analyze_market.py --tickers RELIANCE.NS --start 2024-01-01
    python scripts/analyze_market.py --targets 1.0 1.05 --tolerance 0.02
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

# Allow "python scripts/analyze_market.py" from anywhere in the project.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# The imports below must come after the path setup above.
from src.analysis.reports import run_analysis  # noqa: E402
from src.analysis.ratios import resolve_targets  # noqa: E402
from src.config import (  # noqa: E402
    DEFAULT_RATIO_TARGETS,
    DEFAULT_RATIO_TOLERANCE,
    DEFAULT_START,
    DEFAULT_TICKERS,
    PROCESSED_DATA_DIR,
    RATIO_DEFINITIONS,
    RATIO_HISTOGRAM_BINS,
    REPORTS_DIR,
)
from src.data.loader import load_market_data  # noqa: E402
from src.utils.logging_config import get_logger, setup_logging  # noqa: E402

logger = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Create the command line parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Analyse downloaded market data: OHLC ratios, target frequencies "
            "and return metrics."
        )
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=DEFAULT_TICKERS,
        help="Ticker symbols to analyse (default: the 5 Indian stocks).",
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
        "--ratios",
        nargs="+",
        default=list(RATIO_DEFINITIONS),
        choices=list(RATIO_DEFINITIONS),
        help="Ratios to analyse (default: all four).",
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        type=float,
        default=None,
        help=(
            "Target values for every ratio, for example --targets 1.0 1.05. "
            "Default: the values in src/config.py."
        ),
    )
    parser.add_argument(
        "--ratio-targets",
        default=None,
        help=(
            "Per-ratio targets, for example "
            "'Open/Close=1.0;High/Low=1.1'. Overrides --targets."
        ),
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=DEFAULT_RATIO_TOLERANCE,
        help=(
            "How close a ratio must be to a target, as a fraction of the "
            "target (default: %(default)s = 5%%)."
        ),
    )
    parser.add_argument(
        "--bins",
        type=int,
        default=RATIO_HISTOGRAM_BINS,
        help="Number of histogram bins (default: %(default)s).",
    )
    parser.add_argument(
        "--output-dir",
        default=str(REPORTS_DIR),
        help="Folder for the tables and charts (default: reports).",
    )
    parser.add_argument(
        "--data-dir",
        default=str(PROCESSED_DATA_DIR),
        help="Folder for the enriched analysis table (default: data/processed).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip the histograms.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Print the tables but do not write any file.",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Fail instead of downloading a ticker whose CSV file is missing.",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=10,
        help="Rows to print per table (default: %(default)s).",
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
        help="Optional path for a log file, for example logs/analysis.log.",
    )
    return parser


def parse_ratio_targets(text: str) -> dict[str, list[float]]:
    """Turn 'Open/Close=1.0;High/Low=1.1' into {'Open/Close': [1.0], ...}."""
    targets: dict[str, list[float]] = {}
    for part in text.split(";"):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"Expected 'Ratio=value', got '{part}'.")
        ratio, _, values = part.partition("=")
        ratio = ratio.strip()
        if ratio not in RATIO_DEFINITIONS:
            raise ValueError(
                f"Unknown ratio '{ratio}'. Available: {', '.join(RATIO_DEFINITIONS)}"
            )
        targets[ratio] = [float(value) for value in values.split(",") if value.strip()]
    if not targets:
        raise ValueError("No ratio targets given.")
    return targets


def print_table(title: str, df, rows: int) -> None:
    """Print a short, readable view of a table."""
    print()
    print(f"== {title} ==")
    with pd.option_context("display.width", 200, "display.max_columns", 50):
        print(df.head(rows).to_string(index=False))
    if len(df) > rows:
        print(f"... {len(df) - rows} more row(s)")


def main(argv: list[str] | None = None) -> int:
    """Run the analysis. Returns 0 on success and 1 on failure."""
    args = build_parser().parse_args(argv)
    setup_logging(log_level=args.log_level, log_file=args.log_file)

    targets = (
        parse_ratio_targets(args.ratio_targets) if args.ratio_targets else args.targets
    )
    resolved = resolve_targets(
        args.ratios, targets if targets is not None else DEFAULT_RATIO_TARGETS
    )
    logger.info("Targets: %s", resolved)

    try:
        data = load_market_data(
            tickers=args.tickers,
            start=args.start,
            end=args.end,
            download_if_missing=not args.no_download,
        )
    except FileNotFoundError as error:
        print(error)
        return 1

    results = run_analysis(
        data,
        ratios=args.ratios,
        targets=targets,
        tolerance=args.tolerance,
        bins=args.bins,
        output_dir=args.output_dir,
        data_dir=args.data_dir,
        save_tables=not args.no_save,
        make_plots=not args.no_plots,
    )

    print_table("Summary (one row per ticker)", results["summary_table"], args.rows)
    print_table("Ratio target frequencies", results["ratio_targets"], args.rows)
    print_table("Ratio distributions (first bins)", results["distributions"], args.rows)
    print_table(
        "Descriptive statistics", results["descriptive_stats"].reset_index(), args.rows
    )

    if not args.no_save:
        print()
        print("Files written:")
        for path in results["files"]:
            print(f"  {path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
