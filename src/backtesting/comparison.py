"""ML Strategy or Buy and Hold? Put the two side by side and say which is better.

The point of a benchmark is an honest answer, so the comparison keeps the same
days, the same starting money and the same costs for both strategies. Only the
decision rule changes.

    from src.backtesting.comparison import comparison_table

    print(comparison_table({"ML Strategy": ml["summary"],
                             "Buy & Hold": bh["summary"]}))
"""

from __future__ import annotations

import pandas as pd

from src.backtesting.metrics import SUMMARY_ORDER
from src.backtesting.strategy import BUY_AND_HOLD
from src.config import DATE_COLUMN, TICKER_COLUMN
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

ML_LABEL = "ML Strategy"

# Metrics where a bigger number is better. Max_Drawdown_% belongs here because
# it is reported as a negative percent: -10% is a better drawdown than -40%, so
# the bigger (less negative) number wins.
HIGHER_IS_BETTER = [
    "Total_Return_%",
    "Annualized_Return_%",
    "Sharpe_Ratio",
    "Win_Rate_%",
    "Max_Drawdown_%",
]
# Metrics where a smaller number is better, such as the yearly volatility.
LOWER_IS_BETTER = ["Annualized_Volatility_%"]

AVERAGE_KEYS = [
    "Starting_Capital",
    "Final_Portfolio_Value",
    "Days",
    "Total_Return_%",
    "Annualized_Return_%",
    "Annualized_Volatility_%",
    "Sharpe_Ratio",
    "Max_Drawdown_%",
    "Number_Of_Trades",
    "Winning_Trades",
    "Losing_Trades",
    "Win_Rate_%",
    "Time_In_Market_%",
    "Prediction_Accuracy_%",
]


def _format(value) -> str:
    """One readable cell: money, percent or a plain number."""
    if value is None or pd.isna(value):
        return "n/a"
    if isinstance(value, (int,)) and not isinstance(value, bool):
        return f"{value:d}"
    number = float(value)
    if abs(number) >= 1000:
        return f"{number:,.0f}"
    return f"{number:,.4g}"


def comparison_table(summaries: dict[str, dict]) -> pd.DataFrame:
    """Put several strategies side by side, one metric per row.

    Args:
        summaries: Strategy name -> summary dictionary, for example
            {"ML Strategy": ml["summary"], "Buy & Hold": bh["summary"]}.

    Returns:
        A frame with a Metric column and one column per strategy.
    """
    if not summaries:
        raise ValueError("There is no summary to compare.")

    rows = []
    for metric in SUMMARY_ORDER:
        row = {"Metric": metric.replace("_", " ")}
        for name, summary in summaries.items():
            row[name] = _format(summary.get(metric))
        rows.append(row)

    rows.append(
        {
            "Metric": "Total costs paid",
            **{
                name: _format(summary.get("Total_Costs"))
                for name, summary in summaries.items()
            },
        }
    )

    return pd.DataFrame(rows)


def average_summary(summaries: dict[str, dict]) -> dict:
    """Average the per-ticker numbers, ignoring anything missing.

    Every number is a plain mean across tickers, costs included. The average
    return is what an equal amount of money in every stock would have produced:
    each ticker is simulated on its own with its own `capital`, so the mean of
    the final values is the value of a portfolio holding `capital` in each name.

    Args:
        summaries: Ticker -> summary dictionary.

    Returns:
        A dictionary of averaged numbers, keyed like SUMMARY_ORDER.
    """
    numbers: dict[str, float] = {}
    for key in AVERAGE_KEYS:
        values = [
            float(summary[key])
            for summary in summaries.values()
            if summary.get(key) is not None and not pd.isna(summary.get(key))
        ]
        numbers[key] = sum(values) / len(values) if values else float("nan")

    costs = [
        float(summary["Total_Costs"])
        for summary in summaries.values()
        if summary.get("Total_Costs") is not None
    ]
    numbers["Total_Costs"] = sum(costs) / len(costs) if costs else float("nan")
    return numbers


def compare_summaries(ml_summary: dict, benchmark_summary: dict) -> dict:
    """Say which strategy won, metric by metric.

    Returns:
        A dictionary with the winners of every metric, the count of metrics each
        strategy won, and one plain sentence for the report.
    """
    winners = {}
    for metric in HIGHER_IS_BETTER + LOWER_IS_BETTER:
        ml_value = ml_summary.get(metric)
        bh_value = benchmark_summary.get(metric)
        if ml_value is None or bh_value is None:
            continue
        if pd.isna(ml_value) or pd.isna(bh_value):
            winners[metric] = "tie"
            continue
        if ml_value == bh_value:
            winners[metric] = "tie"
        elif metric in LOWER_IS_BETTER:
            winners[metric] = ML_LABEL if ml_value < bh_value else BUY_AND_HOLD
        else:
            winners[metric] = ML_LABEL if ml_value > bh_value else BUY_AND_HOLD

    ml_wins = sum(1 for winner in winners.values() if winner == ML_LABEL)
    bh_wins = sum(1 for winner in winners.values() if winner == BUY_AND_HOLD)
    if ml_wins > bh_wins:
        sentence = f"{ML_LABEL} came out ahead on {ml_wins} of {len(winners)} measures."
    elif bh_wins > ml_wins:
        sentence = (
            f"{BUY_AND_HOLD} came out ahead on {bh_wins} of {len(winners)} measures."
        )
    else:
        sentence = f"Neither strategy won: {ml_wins} measures each."

    return {
        "winners": winners,
        "ml_wins": ml_wins,
        "benchmark_wins": bh_wins,
        "sentence": sentence,
    }


def verdict(ml_summary: dict, benchmark_summary: dict) -> str:
    """One honest sentence about who won, and on what."""
    result = compare_summaries(ml_summary, benchmark_summary)
    ml_return = ml_summary.get("Total_Return_%", float("nan"))
    bh_return = benchmark_summary.get("Total_Return_%", float("nan"))
    return (
        f"{result['sentence']} "
        f"Total return: ML Strategy {ml_return:+.2f}% against "
        f"{BUY_AND_HOLD} {bh_return:+.2f}%."
    )


def results_table(results_by_ticker: dict[str, dict], label: str) -> pd.DataFrame:
    """One row per ticker for a strategy, for a compact overview.

    Args:
        results_by_ticker: Ticker -> run_backtest() result.
        label: Column name to use for the strategy.

    Returns:
        A sorted frame with one row per ticker.
    """
    rows = []
    for ticker, result in results_by_ticker.items():
        summary = result["summary"]
        rows.append(
            {
                "Ticker": ticker,
                "Strategy": label,
                "Final_Value": summary["Final_Portfolio_Value"],
                "Total_Return_%": summary["Total_Return_%"],
                "Annualized_Return_%": summary["Annualized_Return_%"],
                "Annualized_Volatility_%": summary["Annualized_Volatility_%"],
                "Sharpe_Ratio": summary["Sharpe_Ratio"],
                "Max_Drawdown_%": summary["Max_Drawdown_%"],
                "Trades": summary["Number_Of_Trades"],
                "Wins": summary["Winning_Trades"],
                "Losses": summary["Losing_Trades"],
                "Win_Rate_%": summary.get("Win_Rate_%", float("nan")),
            }
        )
    return pd.DataFrame(rows).sort_values("Ticker").reset_index(drop=True)


def equity_curves(results_by_ticker: dict[str, dict], label: str) -> pd.DataFrame:
    """The daily portfolio value of each ticker, ready for a chart or a CSV."""
    frames = []
    for ticker, result in results_by_ticker.items():
        history = result["history"]
        frames.append(
            pd.DataFrame(
                {
                    DATE_COLUMN: history[DATE_COLUMN],
                    TICKER_COLUMN: ticker,
                    "Strategy": label,
                    "Portfolio_Value": history["Portfolio_Value"],
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def trades_frame(results_by_ticker: dict[str, dict], label: str) -> pd.DataFrame:
    """Every round trip of every ticker in one table."""
    frames = []
    for ticker, result in results_by_ticker.items():
        trades = result["trades"]
        if trades.empty:
            continue
        combined = trades.copy()
        combined.insert(0, TICKER_COLUMN, ticker)
        combined.insert(1, "Strategy", label)
        frames.append(combined)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


__all__ = [
    "AVERAGE_KEYS",
    "ML_LABEL",
    "average_summary",
    "compare_summaries",
    "comparison_table",
    "equity_curves",
    "results_table",
    "trades_frame",
    "verdict",
]
