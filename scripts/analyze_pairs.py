"""Command line helper for the Phase 5 pairs analysis.

Run one ADF test on the price ratio of two stocks:

    python scripts/analyze_pairs.py RELIANCE.NS TCS.NS
    python scripts/analyze_pairs.py RELIANCE.NS TCS.NS --window 30 --save
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

# Make the project importable when the script is run directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analysis.statistics import StatisticalError, pairs_ratio_analysis  # noqa: E402
from src.analysis.visualization import ratio_chart  # noqa: E402
from src.config import (  # noqa: E402
    ADF_AUTOLAG,
    ADF_REGRESSION,
    ADF_SIGNIFICANCE_LEVEL,
    DEFAULT_ROLLING_WINDOW,
    DEFAULT_START,
    REPORTS_DIR,
)
from src.data.loader import load_market_data  # noqa: E402
from src.utils.logging_config import get_logger, setup_logging  # noqa: E402

logger = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the ADF test on the price ratio of two stocks.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "ticker_a",
        help="First ticker, the numerator of the ratio, for example RELIANCE.NS",
    )
    parser.add_argument(
        "ticker_b",
        help="Second ticker, the denominator of the ratio, for example TCS.NS",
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
        "--window",
        type=int,
        default=DEFAULT_ROLLING_WINDOW,
        help="Days used by the rolling mean, standard deviation and Z-score",
    )
    parser.add_argument(
        "--column",
        default="Close",
        choices=["Open", "High", "Low", "Close"],
        help="Price column to build the ratio from",
    )
    parser.add_argument(
        "--regression",
        default=ADF_REGRESSION,
        choices=["c", "ct", "ctt"],
        help="ADF regression: constant, constant and trend, or both plus trend^2",
    )
    parser.add_argument(
        "--autolag",
        default=ADF_AUTOLAG,
        choices=["AIC", "BIC", "t-statistic"],
        help="How the number of lags is chosen",
    )
    parser.add_argument(
        "--significance",
        type=float,
        default=ADF_SIGNIFICANCE_LEVEL,
        help="Level used to call the series stationary",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Fail instead of downloading a ticker whose CSV file is missing.",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help=(
            "Also save the ratio, its rolling statistics and a chart to the "
            "reports folder"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=str(REPORTS_DIR),
        help="Where --save writes the CSV file (default: reports).",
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
        help="Optional path for a log file, for example logs/pairs.log.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(log_level=args.log_level, log_file=args.log_file)

    if args.ticker_a == args.ticker_b:
        print("Please choose two different stocks.")
        return 1

    tickers = [args.ticker_a, args.ticker_b]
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
        analysis = pairs_ratio_analysis(
            data,
            args.ticker_a,
            args.ticker_b,
            window=args.window,
            column=args.column,
            regression=args.regression,
            autolag=args.autolag,
            significance_level=args.significance,
        )
    except (ValueError, StatisticalError) as error:
        print(f"The analysis could not run: {error}")
        return 1

    adf = analysis["adf"]
    ratio = analysis["ratio"]

    logger.info(
        "Ratio %s/%s over %d observations.",
        args.ticker_a,
        args.ticker_b,
        len(ratio),
    )

    print()
    print(f"Price ratio: {args.ticker_a} divided by {args.ticker_b}")
    print(f"  Observations used : {len(ratio)}")
    print(f"  Average ratio     : {ratio.mean():.4f}")
    print(f"  Minimum / maximum : {ratio.min():.4f} / {ratio.max():.4f}")
    print()
    print("Augmented Dickey-Fuller test")
    print(f"  ADF statistic : {adf.adf_statistic:.4f}")
    print(f"  p-value       : {adf.p_value:.4f}")
    print(f"  Lags used     : {adf.used_lag}")
    print(f"  Observations  : {adf.observations}")
    print("  Critical values:")
    for level, value in adf.critical_values.items():
        print(f"    {level:>4} : {value:.4f}")
    print()
    print(
        f"Stationary at {args.significance:.0%}: {'Yes' if adf.is_stationary else 'No'}"
    )
    print()
    print("In simple words")
    print("----------------")
    print(adf.explanation())
    print()

    if args.save:
        target = Path(args.output_dir) / "analysis"
        target.mkdir(parents=True, exist_ok=True)
        path = target / f"ratio_{args.ticker_a}_{args.ticker_b}.csv"
        frame = pd.DataFrame(
            {
                "Ratio": analysis["ratio"],
                "Rolling_Mean": analysis["rolling_mean"],
                "Rolling_Std": analysis["rolling_std"],
                "Rolling_Z_Score": analysis["z_score"],
            }
        )
        frame.to_csv(path, index_label="Date")
        print(f"Saved {path}")

        figure = ratio_chart(
            analysis["ratio"],
            window=args.window,
            title=f"{args.ticker_a} / {args.ticker_b} price ratio",
        )
        chart_path = target / f"ratio_{args.ticker_a}_{args.ticker_b}.html"
        figure.write_html(str(chart_path), include_plotlyjs="cdn")
        print(f"Saved {chart_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
