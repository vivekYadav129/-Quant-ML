"""Command line helper for the Phase 7 machine learning models.

    python scripts/train_models.py
    python scripts/train_models.py --tickers TCS.NS INFY.NS --start 2023-01-01
    python scripts/train_models.py --test-size 0.3 --importance --save

Predicts whether tomorrow's close is above today's, trains on the older days
and reports how the models did on the newer days.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

# Make the project importable when the script is run directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (  # noqa: E402
    DEFAULT_START,
    DEFAULT_TICKERS,
    FEATURE_COLUMNS,
    RANDOM_FOREST_MAX_DEPTH,
    RANDOM_FOREST_TREES,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COLUMN,
    TEST_SIZE,
)
from src.data.loader import load_market_data  # noqa: E402
from src.features import build_dataset  # noqa: E402
from src.models.logistic import (  # noqa: E402
    create_logistic_regression,
    describe as describe_logistic,
)
from src.models.random_forest import (  # noqa: E402
    create_random_forest,
    describe as describe_forest,
)
from src.models import split_report, train_and_evaluate  # noqa: E402
from src.utils.logging_config import get_logger, setup_logging  # noqa: E402

logger = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Create the command line parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Predict whether tomorrow's close is above today's with Logistic "
            "Regression and a Random Forest."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=DEFAULT_TICKERS,
        help="Tickers to use (default: the 5 Indian stocks).",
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
        "--test-size",
        type=float,
        default=TEST_SIZE,
        help=(
            "Share of the newest days kept aside for testing, between 0 and 1 "
            "(default: %(default)s). The split is chronological."
        ),
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=RANDOM_STATE,
        help="Seed, so the results do not change between runs.",
    )
    parser.add_argument(
        "--trees",
        type=int,
        default=RANDOM_FOREST_TREES,
        help="Number of trees in the Random Forest (default: %(default)s).",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=RANDOM_FOREST_MAX_DEPTH,
        help="Depth limit for each tree (default: %(default)s).",
    )
    parser.add_argument(
        "--importance",
        action="store_true",
        help="Print which features each model used the most.",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save the metrics and the dataset as CSV files.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(REPORTS_DIR),
        help="Where --save writes the files (default: reports).",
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
        help="Optional path for a log file, for example logs/models.log.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Train the models and print the results. Returns 0 on success."""
    args = build_parser().parse_args(argv)
    setup_logging(log_level=args.log_level, log_file=args.log_file)

    logger.info("Loading data for %s.", ", ".join(args.tickers))
    try:
        data = load_market_data(
            tickers=args.tickers,
            start=args.start,
            end=args.end,
            download_if_missing=not args.no_download,
        )
        dataset = build_dataset(data)
    except (FileNotFoundError, ValueError) as error:
        print(f"The dataset could not be built: {error}")
        return 1

    if len(dataset) < 50:
        print(
            f"Only {len(dataset)} usable rows were found, which is too few to "
            "train anything. Use a longer date range or more tickers."
        )
        return 1

    models = {
        "logistic_regression": create_logistic_regression(
            random_state=args.random_state
        ),
        "random_forest": create_random_forest(
            n_estimators=args.trees,
            max_depth=args.max_depth,
            random_state=args.random_state,
        ),
    }

    try:
        results = train_and_evaluate(
            dataset,
            test_size=args.test_size,
            random_state=args.random_state,
            models=models,
        )
    except ValueError as error:
        print(f"The models could not be trained: {error}")
        return 1

    print()
    print("What is being predicted")
    print("----------------------")
    print(
        f"Target  : {TARGET_COLUMN} = 1 when tomorrow's Close is above today's, "
        "0 otherwise."
    )
    print(f"Features: {len(FEATURE_COLUMNS)} numbers describing today only")
    for name in FEATURE_COLUMNS:
        print(f"  - {name}")
    print()

    print("Models")
    print("------")
    print(f"1. {describe_logistic()}")
    print(f"2. {describe_forest()}")
    print()

    print("Data split (oldest days first, no shuffling)")
    print("-----------------------------------------")
    with pd.option_context("display.width", 200):
        print(split_report(results).to_string(index=False))
    print()

    print("Results on the unseen days")
    print("--------------------------")
    table = results["metrics_table"].round(4)
    with pd.option_context("display.width", 220):
        print(table.to_string(index=False))
    print()
    print(
        f"Baseline accuracy (always answer the most common outcome in the "
        f"training days, which was {results['baseline_prediction']}): "
        f"{results['baseline_accuracy']:.4f}"
    )
    print(
        f"For context, {results['test_share_up']:.1%} of the test days went up, "
        f"so a perfect guess of the test set's majority would have scored "
        f"{results['test_majority_accuracy']:.4f}. That number peeks at the "
        "answers, so it is only here as a warning: a model below it has not "
        "learned anything."
    )
    for name, matrix in results["confusion_matrices"].items():
        print()
        print(f"Confusion matrix - {name}")
        print(matrix.to_string())

    if args.importance:
        for name, importance in results["feature_importance"].items():
            print()
            print(f"Most important features - {name}")
            with pd.option_context("display.width", 200):
                print(importance.head(8).round(4).to_string(index=False))

    print()
    print(
        "Reading the numbers: accuracy is the share of days called right, "
        "precision is how reliable an 'up' call is, recall is how many of the "
        "real up days were found, and F1 mixes the two. A model that does not "
        "beat the baseline has learned nothing useful."
    )

    if args.save:
        target = Path(args.output_dir) / "models"
        target.mkdir(parents=True, exist_ok=True)
        metrics_path = target / "metrics.csv"
        dataset_path = target / "dataset.csv"
        results["metrics_table"].round(6).to_csv(metrics_path, index=False)
        dataset.to_csv(dataset_path, index=False)
        print()
        print("Files written:")
        print(f"  {metrics_path}")
        print(f"  {dataset_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
