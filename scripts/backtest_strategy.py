"""Command line tool for Phase 8: backtest the ML strategy against buy and hold.

    python scripts/backtest_strategy.py
    python scripts/backtest_strategy.py --tickers TCS.NS INFY.NS
    python scripts/backtest_strategy.py --model logistic_regression --capital 500000
    python scripts/backtest_strategy.py --test-size 0.3 --save

Nothing here connects to a broker and nothing here places an order. The tool
only adds up numbers from a table of past prices.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

# Make the project importable when the script is run directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.backtesting import (  # noqa: E402
    average_summary,
    comparison_table,
    equity_curves,
    results_table,
    run_backtests,
    trades_frame,
    verdict,
)
from src.backtesting.comparison import ML_LABEL  # noqa: E402
from src.backtesting.strategy import BUY_AND_HOLD  # noqa: E402
from src.config import (  # noqa: E402
    ANNUAL_RISK_FREE_RATE,
    DEFAULT_START,
    DEFAULT_TICKERS,
    MIN_TRAIN_ROWS,
    MODEL_LOGISTIC,
    MODEL_RANDOM_FOREST,
    RANDOM_STATE,
    REPORTS_DIR,
    REFIT_EVERY,
    STARTING_CAPITAL,
    TEST_SIZE,
    TRANSACTION_COST,
)
from src.data.loader import load_market_data  # noqa: E402
from src.features import build_dataset  # noqa: E402
from src.models.logistic import describe as describe_logistic  # noqa: E402
from src.models.random_forest import describe as describe_forest  # noqa: E402
from src.models.walk_forward import create_model  # noqa: E402
from src.utils.logging_config import get_logger, setup_logging  # noqa: E402

logger = get_logger(__name__)

DESCRIPTIONS = {
    MODEL_RANDOM_FOREST: describe_forest(),
    MODEL_LOGISTIC: describe_logistic(),
}


def build_parser() -> argparse.ArgumentParser:
    """Create the command line parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Backtest the machine learning strategy against buy and hold, "
            "using walk-forward predictions and no future data."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=DEFAULT_TICKERS,
        help="Tickers to trade (default: the 5 Indian stocks).",
    )
    parser.add_argument(
        "--start",
        default=DEFAULT_START,
        help="Start date of the data, YYYY-MM-DD (default: %(default)s).",
    )
    parser.add_argument(
        "--end",
        default=None,
        help="End date of the data, YYYY-MM-DD. Default: today.",
    )
    parser.add_argument(
        "--model",
        choices=[MODEL_RANDOM_FOREST, MODEL_LOGISTIC],
        default=MODEL_RANDOM_FOREST,
        help="Which model makes the predictions.",
    )
    parser.add_argument(
        "--capital",
        type=float,
        default=STARTING_CAPITAL,
        help="Starting money per ticker, in rupees (default: %(default)s).",
    )
    parser.add_argument(
        "--transaction-cost",
        type=float,
        default=TRANSACTION_COST,
        help=(
            "Brokerage and duty charged on every buy and sell, as a fraction "
            "of the traded amount (default: %(default)s). Use 0 to turn it off."
        ),
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=TEST_SIZE,
        help=(
            "Share of the newest trading days used for the backtest "
            "(default: %(default)s). The split is chronological."
        ),
    )
    parser.add_argument(
        "--refit-every",
        type=int,
        default=REFIT_EVERY,
        help=(
            "Trading days between two model retrainings during the backtest "
            "(default: %(default)s)."
        ),
    )
    parser.add_argument(
        "--min-train-rows",
        type=int,
        default=MIN_TRAIN_ROWS,
        help="Rows needed before the first prediction is made.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=RANDOM_STATE,
        help="Seed, so the results do not change between runs.",
    )
    parser.add_argument(
        "--risk-free-rate",
        type=float,
        default=ANNUAL_RISK_FREE_RATE,
        help="Yearly risk-free rate used in the Sharpe ratio (default: %(default)s).",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save the tables as CSV files.",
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
        help="Optional path for a log file, for example logs/backtest.log.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Backtest the strategy and print the comparison. Returns 0 on success."""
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

    if len(dataset) < 100:
        print(
            f"Only {len(dataset)} usable row(s) were found, which is too few to "
            "train a model. Use a longer date range or more tickers."
        )
        return 1

    print()
    print("The strategy")
    print("------------")
    print("Prediction 1 -> BUY if flat, HOLD_LONG if already long")
    print("Prediction 0 -> EXIT if long, HOLD_CASH if already flat")
    print(f"Model       -> {args.model}: {DESCRIPTIONS[args.model]}")
    print(f"Capital     -> Rs {args.capital:,.0f} per ticker")
    print(
        f"Costs       -> {args.transaction_cost:.3%} of the traded amount on every "
        "buy and every sell"
    )
    print(
        f"Refit       -> the model is retrained every {args.refit_every} trading "
        "days on the data available at the time"
    )
    print()

    try:
        report = run_backtests(
            dataset,
            data,
            model=create_model(args.model, random_state=args.random_state),
            model_name=args.model,
            test_size=args.test_size,
            refit_every=args.refit_every,
            min_train_rows=args.min_train_rows,
            capital=args.capital,
            transaction_cost=args.transaction_cost,
            random_state=args.random_state,
            tickers=args.tickers,
            risk_free_rate=args.risk_free_rate,
        )
    except ValueError as error:
        print(f"The backtest could not be run: {error}")
        return 1

    print()
    print("Backtest window")
    print("---------------")
    print(
        f"{report['start_date'].date()} to {report['end_date'].date()}, "
        f"{report['days']} trading days"
    )
    print(
        f"Direction accuracy over the window: {report['accuracy_pct']:.2f}% "
        "(a coin guess scores 50%)"
    )
    print()

    print("ML Strategy, one row per ticker")
    print("-------------------------------")
    with pd.option_context("display.width", 240):
        print(
            results_table(report["ml"], "ML Strategy").round(2).to_string(index=False)
        )
    print()

    print("Buy and Hold, one row per ticker")
    print("--------------------------------")
    with pd.option_context("display.width", 240):
        print(
            results_table(report["buy_hold"], BUY_AND_HOLD)
            .round(2)
            .to_string(index=False)
        )
    print()

    average_ml = average_summary(
        {ticker: result["summary"] for ticker, result in report["ml"].items()}
    )
    average_bh = average_summary(
        {ticker: result["summary"] for ticker, result in report["buy_hold"].items()}
    )

    print("ML Strategy vs Buy and Hold (average across tickers)")
    print("----------------------------------------------------")
    print(
        "Each ticker is simulated on its own with the starting capital, so the "
        "average below is what equal money in every stock would have produced."
    )
    print(
        comparison_table({ML_LABEL: average_ml, BUY_AND_HOLD: average_bh}).to_string(
            index=False
        )
    )
    print()
    print(verdict(average_ml, average_bh))
    print()

    print("How to read this")
    print("----------------")
    print(
        "Total return is the money made or lost over the whole window. The "
        "annualized return is the yearly rate the same growth would have "
        "produced. Volatility is how much the portfolio value jumps around, "
        "scaled to a year. Sharpe is the return earned per unit of that "
        "volatility, so a negative Sharpe means the jumps were bigger than the "
        "gains. Max drawdown is the worst fall from a high before recovering: "
        "it is what the strategy would have felt like at its worst moment."
    )
    print(
        f"The ML strategy also paid Rs {average_ml['Total_Costs']:,.0f} of "
        f"brokerage per ticker, about {average_ml['Total_Costs'] / args.capital:.1%} "
        "of the starting money, because it traded "
        f"{average_ml['Number_Of_Trades']:.0f} times. Turn costs off with "
        "--transaction-cost 0 to see the difference."
    )
    print()
    print("What to make of it")
    print("------------------")
    print(
        "The model called the next day's direction right "
        f"{report['accuracy_pct']:.1f}% of the time, against 50% for a coin "
        "guess."
    )
    if average_ml["Total_Return_%"] > average_bh["Total_Return_%"]:
        print(
            "Over this window the strategy did beat buy and hold, but an "
            "accuracy that close to a coin flip means the edge is small and easy "
            "to lose by luck. Much of the gap comes from holding cash on some "
            "days, which shows up as lower volatility and a smaller drawdown "
            "rather than as better stock picking. A different window could "
            "easily reverse the ranking."
        )
    else:
        print(
            "Over this window the strategy did not beat buy and hold. Being "
            f"right {report['accuracy_pct']:.1f}% of the time is barely better "
            "than a coin, and every trade costs money, so the costs push the "
            "result down. The lower volatility and the smaller drawdown are real, "
            "but they come from holding cash on some days, not from knowing "
            "where the price was going."
        )
    print()
    print(
        "No broker was contacted and no order was placed: this is arithmetic "
        "on past prices only."
    )

    if args.save:
        target = Path(args.output_dir) / "backtest"
        target.mkdir(parents=True, exist_ok=True)
        written = {
            "ml_results.csv": results_table(report["ml"], "ML Strategy"),
            "buy_hold_results.csv": results_table(report["buy_hold"], BUY_AND_HOLD),
            "comparison.csv": comparison_table(
                {ML_LABEL: average_ml, BUY_AND_HOLD: average_bh}
            ),
            "equity_curves.csv": pd.concat(
                [
                    equity_curves(report["ml"], "ML Strategy"),
                    equity_curves(report["buy_hold"], BUY_AND_HOLD),
                ],
                ignore_index=True,
            ),
            "trades.csv": pd.concat(
                [
                    trades_frame(report["ml"], "ML Strategy"),
                    trades_frame(report["buy_hold"], BUY_AND_HOLD),
                ],
                ignore_index=True,
            ),
            "predictions.csv": report["predictions"],
        }
        for name, table in written.items():
            path = target / name
            # float_format rounds the numbers on the way out and leaves the
            # date columns alone, which DataFrame.round would not do.
            table.to_csv(path, index=False, float_format="%.6f")
            logger.info("Wrote %s", path)
        print()
        print("Files written:")
        for name in written:
            print(f"  {target / name}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
