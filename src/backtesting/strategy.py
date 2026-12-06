"""The trading strategy: one prediction, one decision, every day.

The rules are deliberately simple, exactly as the assignment asks:

```
Prediction = 1  ->  BUY (if flat)  or HOLD_LONG (if already long)
Prediction = 0  ->  EXIT (if long) or HOLD_CASH (if already flat)
```

Everything is long or cash. No short selling, no leverage, no broker, and no
order is ever sent anywhere: `run_backtest()` only adds up numbers in a table.

No future data: the predictions come from src/models/walk_forward.py, where each
day is predicted by a model trained on earlier days only.

    from src.backtesting.strategy import ml_strategy, buy_and_hold

    ml = ml_strategy(prices, predictions)
    bh = buy_and_hold(prices)
    print(ml["summary"]["Final_Portfolio_Value"])
"""

from __future__ import annotations

import pandas as pd

from src.backtesting.engine import CLOSE_COLUMN, run_backtest
from src.backtesting.metrics import exposure_pct
from src.config import (
    ANNUAL_RISK_FREE_RATE,
    DATE_COLUMN,
    MIN_TRAIN_ROWS,
    MODEL_RANDOM_FOREST,
    POSITION_LONG,
    RANDOM_STATE,
    REFIT_EVERY,
    STARTING_CAPITAL,
    TARGET_COLUMN,
    TEST_SIZE,
    TICKER_COLUMN,
    TRANSACTION_COST,
)
from src.models.trainer import chronological_split
from src.models.walk_forward import (
    PREDICTION_COLUMN,
    PROBABILITY_COLUMN,
    TRAINED_THROUGH_COLUMN,
    accuracy_of,
    walk_forward_predictions,
)
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

BUY_AND_HOLD = "Buy & Hold"

KEEP_COLUMNS = [
    DATE_COLUMN,
    TICKER_COLUMN,
    CLOSE_COLUMN,
    PREDICTION_COLUMN,
    PROBABILITY_COLUMN,
    TARGET_COLUMN,
    TRAINED_THROUGH_COLUMN,
]


def attach_predictions(
    prices: pd.DataFrame,
    predictions: pd.DataFrame,
    close_column: str = CLOSE_COLUMN,
    date_column: str = DATE_COLUMN,
    ticker_column: str = TICKER_COLUMN,
) -> pd.DataFrame:
    """Put each prediction next to the price of the same day.

    Days without a prediction are dropped, because a day with no prediction is a
    day the strategy cannot trade.

    Args:
        prices: The market data with Date, Close and Ticker.
        predictions: The output of walk_forward_predictions().
        close_column, date_column, ticker_column: Column names to join on.

    Returns:
        A frame sorted by date, ready for run_backtest().
    """
    for column in (date_column, close_column):
        if column not in prices.columns:
            raise ValueError(f"Column '{column}' is not in the price data.")
    if PREDICTION_COLUMN not in predictions.columns:
        raise ValueError(
            f"Column '{PREDICTION_COLUMN}' is not in the predictions. Build them "
            "with src.models.walk_forward.walk_forward_predictions()."
        )

    wanted = [
        column
        for column in KEEP_COLUMNS
        if column in predictions.columns and column != close_column
    ]
    left = prices[[date_column, close_column]].copy()
    if ticker_column in prices.columns and ticker_column in predictions.columns:
        left = prices[[date_column, ticker_column, close_column]].copy()
        keys = [date_column, ticker_column]
    else:
        keys = [date_column]

    merged = left.merge(
        predictions[wanted], on=keys, how="inner", validate="one_to_one"
    )
    merged = merged.sort_values(date_column).reset_index(drop=True)
    if merged.empty:
        raise ValueError(
            "No day in common between the prices and the predictions. Check the "
            "dates and tickers of both."
        )
    logger.debug(
        "Matched %d price/prediction row(s) over %d day(s).",
        len(merged),
        merged[date_column].nunique(),
    )
    return merged


def _add_prediction_context(result: dict, frame: pd.DataFrame) -> dict:
    """Copy the prediction columns into the daily table and the summary."""
    history = result["history"].reset_index(drop=True)
    for column in (PREDICTION_COLUMN, PROBABILITY_COLUMN, TARGET_COLUMN):
        if column in frame.columns:
            history[column] = frame[column].to_numpy()
    result["history"] = history

    summary = result["summary"]
    summary["Days_In_Market"] = int((history[PREDICTION_COLUMN] == 1).sum())
    summary["Days_In_Cash"] = int((history[PREDICTION_COLUMN] == 0).sum())
    summary["Time_In_Market_%"] = exposure_pct(history[PREDICTION_COLUMN])
    if TARGET_COLUMN in history.columns:
        correct = history[PREDICTION_COLUMN] == history[TARGET_COLUMN]
        summary["Prediction_Accuracy_%"] = float(correct.mean() * 100)
        summary["Correct_Up_Days"] = int(
            ((history[PREDICTION_COLUMN] == 1) & (history[TARGET_COLUMN] == 1)).sum()
        )
        summary["Correct_Down_Days"] = int(
            ((history[PREDICTION_COLUMN] == 0) & (history[TARGET_COLUMN] == 0)).sum()
        )
    return result


def ml_strategy(
    prices: pd.DataFrame,
    predictions: pd.DataFrame,
    capital: float = STARTING_CAPITAL,
    transaction_cost: float = TRANSACTION_COST,
    close_column: str = CLOSE_COLUMN,
    date_column: str = DATE_COLUMN,
    ticker: str | None = None,
    risk_free_rate: float = ANNUAL_RISK_FREE_RATE,
) -> dict:
    """Backtest the machine learning strategy on one price series.

    The position is simply the prediction: hold the stock when the model says it
    will go up, hold the cash when it does not.

    Args:
        prices: The market data for one ticker.
        predictions: walk_forward_predictions() output for that ticker.
        capital: Starting money in rupees.
        transaction_cost: Fraction charged on every buy and every sell.
        close_column, date_column, ticker_column: Column names to join on.
        ticker: Ticker name used in the report.
        risk_free_rate: Yearly risk-free rate behind the Sharpe ratio.

    Returns:
        The dictionary built by run_backtest(), with the prediction columns and
        a few extra numbers in the summary.
    """
    frame = attach_predictions(prices, predictions, close_column, date_column)
    positions = frame[PREDICTION_COLUMN]

    result = run_backtest(
        frame[[date_column, close_column]],
        positions,
        capital=capital,
        transaction_cost=transaction_cost,
        close_column=close_column,
        date_column=date_column,
        ticker=ticker,
        risk_free_rate=risk_free_rate,
    )
    result = _add_prediction_context(result, frame)
    logger.info(
        "%s ML strategy: %+.2f%% in %d day(s), %.1f%% of them in the market, "
        "direction accuracy %.1f%%.",
        ticker or "data",
        result["summary"]["Total_Return_%"],
        result["summary"]["Days"],
        result["summary"]["Time_In_Market_%"],
        result["summary"].get("Prediction_Accuracy_%", float("nan")),
    )
    return result


def buy_and_hold(
    prices: pd.DataFrame,
    capital: float = STARTING_CAPITAL,
    transaction_cost: float = TRANSACTION_COST,
    close_column: str = CLOSE_COLUMN,
    date_column: str = DATE_COLUMN,
    ticker: str | None = None,
    risk_free_rate: float = ANNUAL_RISK_FREE_RATE,
) -> dict:
    """Backtest the simplest benchmark: buy on day one and never sell again.

    It runs through the same engine as the ML strategy, with the same days, the
    same starting money and the same costs. That is what makes the comparison
    fair.

    Args:
        prices: The market data for one ticker, covering the same days as the
            ML strategy.
        capital: Starting money in rupees.
        transaction_cost: Fraction charged on the single purchase.
        close_column, date_column: Column names to read.
        ticker: Ticker name used in the report.
        risk_free_rate: Yearly risk-free rate behind the Sharpe ratio.

    Returns:
        The dictionary built by run_backtest().
    """
    frame = (
        prices.reset_index(drop=True).sort_values(date_column).reset_index(drop=True)
    )
    positions = pd.Series(POSITION_LONG, index=frame.index, dtype=int)

    result = run_backtest(
        frame[[date_column, close_column]],
        positions,
        capital=capital,
        transaction_cost=transaction_cost,
        close_column=close_column,
        date_column=date_column,
        ticker=ticker or BUY_AND_HOLD,
        risk_free_rate=risk_free_rate,
    )
    result["summary"]["Time_In_Market_%"] = 100.0
    logger.info(
        "%s buy and hold: %+.2f%%.",
        ticker or "data",
        result["summary"]["Total_Return_%"],
    )
    return result


def run_backtests(
    dataset: pd.DataFrame,
    prices: pd.DataFrame,
    model=None,
    model_name: str = MODEL_RANDOM_FOREST,
    feature_columns: list[str] | None = None,
    test_size: float = TEST_SIZE,
    refit_every: int = REFIT_EVERY,
    min_train_rows: int = MIN_TRAIN_ROWS,
    capital: float = STARTING_CAPITAL,
    transaction_cost: float = TRANSACTION_COST,
    random_state: int = RANDOM_STATE,
    tickers: list[str] | None = None,
    close_column: str = CLOSE_COLUMN,
    risk_free_rate: float = ANNUAL_RISK_FREE_RATE,
) -> dict:
    """Backtest the strategy against buy and hold for every ticker.

    The backtest window is the newest `test_size` share of the trading days, the
    same unseen period Phase 7 scored the models on. Inside that window the
    model is retrained every `refit_every` trading days on the data available at
    the time, so nothing in the future is ever used.

    Args:
        dataset: The feature table from src.features.build_dataset().
        prices: The market data with Date, Close and Ticker.
        model: An estimator to use. A project model by default.
        model_name: Which model to build when `model` is None.
        feature_columns: The columns the model may see.
        test_size: Share of the newest days used for the backtest.
        refit_every: Trading days between two retrainings.
        min_train_rows: Rows needed before the first prediction.
        capital: Starting money per ticker, in rupees.
        transaction_cost: Fraction charged on every buy and every sell.
        random_state: Seed for the model.
        tickers: Which tickers to run. All of them by default.
        close_column: Column holding the price.
        risk_free_rate: Yearly risk-free rate behind the Sharpe ratio.

    Returns:
        A dictionary with the walk-forward predictions, the direction accuracy,
        and one ML and one buy-and-hold result per ticker.
    """
    _, test_window = chronological_split(dataset, test_size)
    window_dates = set(test_window[DATE_COLUMN])

    predictions = walk_forward_predictions(
        dataset,
        model=model,
        feature_columns=feature_columns,
        refit_every=refit_every,
        min_train_rows=min_train_rows,
        random_state=random_state,
        predict_from=min(window_dates),
    )
    window = predictions[predictions[DATE_COLUMN].isin(window_dates)].copy()
    if window.empty:
        raise ValueError(
            "No predictions landed inside the backtest window. Use more data, a "
            "smaller test_size or a smaller min_train_rows."
        )
    logger.info(
        "Backtest window: %d day(s) from %s to %s.",
        window[DATE_COLUMN].nunique(),
        pd.Timestamp(window[DATE_COLUMN].min()).date(),
        pd.Timestamp(window[DATE_COLUMN].max()).date(),
    )

    available = sorted(window[TICKER_COLUMN].dropna().unique())
    chosen = tickers or available
    unknown = [name for name in chosen if name not in available]
    if unknown:
        raise ValueError(
            f"No predictions for {', '.join(unknown)}. Available tickers: "
            f"{', '.join(available)}."
        )

    ml_results: dict[str, dict] = {}
    benchmark_results: dict[str, dict] = {}
    for name in chosen:
        ticker_predictions = window[window[TICKER_COLUMN] == name]
        ticker_prices = prices[prices[TICKER_COLUMN] == name]
        frame = attach_predictions(ticker_prices, ticker_predictions, close_column)

        ml_results[name] = ml_strategy(
            frame,
            ticker_predictions,
            capital=capital,
            transaction_cost=transaction_cost,
            close_column=close_column,
            ticker=name,
            risk_free_rate=risk_free_rate,
        )
        # The benchmark is run on exactly the days the strategy traded.
        benchmark_results[name] = buy_and_hold(
            frame,
            capital=capital,
            transaction_cost=transaction_cost,
            close_column=close_column,
            ticker=name,
            risk_free_rate=risk_free_rate,
        )

    return {
        "model_name": model_name,
        "predictions": window,
        "accuracy_pct": accuracy_of(window),
        "days": int(window[DATE_COLUMN].nunique()),
        "start_date": pd.Timestamp(window[DATE_COLUMN].min()),
        "end_date": pd.Timestamp(window[DATE_COLUMN].max()),
        "ml": ml_results,
        "buy_hold": benchmark_results,
    }


__all__ = [
    "BUY_AND_HOLD",
    "attach_predictions",
    "buy_and_hold",
    "ml_strategy",
    "run_backtests",
]
