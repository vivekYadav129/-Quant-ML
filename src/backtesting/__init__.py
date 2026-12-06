"""Backtesting: does the machine learning strategy actually make money?

The package runs the strategy against history and compares it with simply
buying the stock and holding it.

    from src.backtesting import comparison_table, run_backtests

    report = run_backtests(dataset, prices)
    print(comparison_table({"ML Strategy": report["ml"]["TCS.NS"]["summary"],
                             "Buy & Hold": report["buy_hold"]["TCS.NS"]["summary"]}))

Nothing here connects to a broker and nothing here places an order. Every number
is arithmetic on a table of prices.
"""

from src.backtesting.comparison import (
    average_summary,
    compare_summaries,
    comparison_table,
    equity_curves,
    results_table,
    trades_frame,
    verdict,
)
from src.backtesting.engine import build_action_labels, extract_trades, run_backtest
from src.backtesting.metrics import SUMMARY_ORDER, summarize, summary_table
from src.backtesting.strategy import (
    BUY_AND_HOLD,
    attach_predictions,
    buy_and_hold,
    ml_strategy,
    run_backtests,
)

__all__ = [
    "BUY_AND_HOLD",
    "SUMMARY_ORDER",
    "attach_predictions",
    "average_summary",
    "build_action_labels",
    "buy_and_hold",
    "compare_summaries",
    "comparison_table",
    "equity_curves",
    "extract_trades",
    "ml_strategy",
    "results_table",
    "run_backtest",
    "run_backtests",
    "summarize",
    "summary_table",
    "trades_frame",
    "verdict",
]
