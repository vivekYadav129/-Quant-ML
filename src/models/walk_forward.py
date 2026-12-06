"""Walk-forward prediction: the only safe way to trade a model day by day.

Phase 7 trained a model on the old days and tested it on the new ones. That is
the right way to measure a model, but it is not yet a strategy: a live trader
does not get to see tomorrow when today's prediction is made.

So the model is retrained as the backtest walks forward in time:

```
train on everything up to day D  ->  predict days D+1 ... D+20
train on everything up to day D+20 ->  predict days D+21 ... D+40
```

Every prediction is made by a model that only ever saw rows dated before the day
it predicts. The date each model was trained up to is kept in the `Trained_Through`
column, so the claim can be checked instead of believed:

    from src.models.walk_forward import walk_forward_predictions

    predictions = walk_forward_predictions(dataset)
    (predictions["Trained_Through"] < predictions["Date"]).all()

No future data, no shuffling, no hidden peeking.
"""

from __future__ import annotations

import pandas as pd

from src.config import (
    DATE_COLUMN,
    FEATURE_COLUMNS,
    MIN_TRAIN_ROWS,
    MODEL_LOGISTIC,
    MODEL_RANDOM_FOREST,
    RANDOM_STATE,
    REFIT_EVERY,
    TARGET_COLUMN,
    TICKER_COLUMN,
)
from src.features import features_and_target
from src.models.logistic import create_logistic_regression
from src.models.random_forest import create_random_forest
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

PREDICTION_COLUMN = "Prediction"
PROBABILITY_COLUMN = "Probability_Up"
TRAINED_THROUGH_COLUMN = "Trained_Through"

PREDICTION_COLUMNS = [
    DATE_COLUMN,
    TICKER_COLUMN,
    TARGET_COLUMN,
    PREDICTION_COLUMN,
    PROBABILITY_COLUMN,
    TRAINED_THROUGH_COLUMN,
]


def create_model(name: str = MODEL_RANDOM_FOREST, random_state: int = RANDOM_STATE):
    """Build one of the two project models by name.

    Args:
        name: MODEL_RANDOM_FOREST or MODEL_LOGISTIC.
        random_state: Seed for reproducible results.

    Returns:
        An untrained scikit-learn estimator.
    """
    if name == MODEL_RANDOM_FOREST:
        return create_random_forest(random_state=random_state)
    if name == MODEL_LOGISTIC:
        return create_logistic_regression(random_state=random_state)
    raise ValueError(
        f"Unknown model '{name}'. Use '{MODEL_RANDOM_FOREST}' or "
        f"'{MODEL_LOGISTIC}'."
    )


def walk_forward_predictions(
    dataset: pd.DataFrame,
    model=None,
    feature_columns: list[str] | None = None,
    refit_every: int = REFIT_EVERY,
    min_train_rows: int = MIN_TRAIN_ROWS,
    random_state: int = RANDOM_STATE,
    predict_from: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Predict day by day, retraining on the way with no future data.

    The days are read in date order and cut into blocks of `refit_every` days.
    Before each block the model is fitted on every row dated **before** the block
    starts, then asked for a prediction on each row of the block. Rows before
    there is enough training data are left out.

    Args:
        dataset: The table built by src.features.build_dataset(), sorted by date.
        model: An estimator to reuse. A fresh copy is cloned per block, so the
            caller's model is left untouched. A Random Forest by default.
        feature_columns: The columns to predict from, FEATURE_COLUMNS by default.
        refit_every: Trading days between two retrainings.
        min_train_rows: Rows needed before the first prediction is made.
        random_state: Seed for the default model.
        predict_from: Optional date. Days before it are not predicted at all,
            which saves the fitting time when only the backtest window matters.
            Training still uses everything dated before each block.

    Returns:
        A frame with DATE_COLUMN, TICKER_COLUMN, TARGET_COLUMN, Prediction,
        Probability_Up and Trained_Through, sorted by date and ticker.
    """
    from sklearn.base import clone

    if refit_every < 1:
        raise ValueError(f"refit_every must be at least 1, got {refit_every}.")
    for column in (DATE_COLUMN, TARGET_COLUMN):
        if column not in dataset.columns:
            raise ValueError(f"Column '{column}' is not in the dataset.")

    columns = feature_columns or FEATURE_COLUMNS
    ordered = dataset.sort_values([DATE_COLUMN, TICKER_COLUMN]).reset_index(drop=True)
    dates = sorted(pd.to_datetime(ordered[DATE_COLUMN]).unique())
    first_needed = pd.Timestamp(predict_from) if predict_from is not None else None

    if len(ordered) <= min_train_rows:
        raise ValueError(
            f"Only {len(ordered)} row(s) available, so nothing is left to "
            f"predict after the first {min_train_rows} training row(s). Use "
            "more data or a smaller min_train_rows."
        )

    estimator = create_model(random_state=random_state) if model is None else model
    X_all, y_all = features_and_target(ordered, columns)
    day_of_row = pd.to_datetime(ordered[DATE_COLUMN])

    rows: list[pd.Series] = []
    fitted_through = None

    for start in range(0, len(dates), refit_every):
        block = dates[start : start + refit_every]
        first_day = block[0]
        if first_needed is not None and first_day < first_needed:
            continue

        # Train on every row dated strictly before the block: that is all the
        # information a real trader would hold at the first close of the block.
        train_mask = day_of_row < first_day
        if train_mask.sum() < min_train_rows:
            logger.debug(
                "Skipping %s: only %d row(s) to train on.",
                pd.Timestamp(first_day).date(),
                int(train_mask.sum()),
            )
            continue

        estimator_now = clone(estimator)
        estimator_now.fit(X_all.loc[train_mask], y_all.loc[train_mask])
        trained_through = max(day_of_row.loc[train_mask])
        fitted_through = trained_through

        block_mask = day_of_row.isin(block)
        block_features = X_all.loc[block_mask]
        predicted = estimator_now.predict(block_features)
        try:
            probability = estimator_now.predict_proba(block_features)[:, 1]
        except AttributeError:  # a model without probabilities, such as SVC
            probability = [float("nan")] * len(block_features)

        for (_, row), label, chance in zip(
            ordered.loc[block_mask].iterrows(), predicted, probability
        ):
            rows.append(
                pd.Series(
                    {
                        DATE_COLUMN: row[DATE_COLUMN],
                        TICKER_COLUMN: row.get(TICKER_COLUMN),
                        TARGET_COLUMN: row[TARGET_COLUMN],
                        PREDICTION_COLUMN: int(label),
                        PROBABILITY_COLUMN: float(chance),
                        TRAINED_THROUGH_COLUMN: trained_through,
                    }
                )
            )

    if not rows:
        if first_needed is not None:
            raise ValueError(
                f"No day at or after {pd.Timestamp(first_needed).date()} could be "
                "predicted, because the data ends before it. Use an earlier "
                "predict_from, more data, or a smaller min_train_rows."
            )
        raise ValueError(
            "No days could be predicted. Lower min_train_rows or use more data."
        )

    predictions = pd.DataFrame(rows)
    predictions = predictions.sort_values([DATE_COLUMN, TICKER_COLUMN]).reset_index(
        drop=True
    )

    logger.info(
        "Walk-forward predictions: %d row(s) over %d day(s), last trained %s.",
        len(predictions),
        predictions[DATE_COLUMN].nunique(),
        fitted_through,
    )
    if not (predictions[TRAINED_THROUGH_COLUMN] < predictions[DATE_COLUMN]).all():
        raise AssertionError(
            "A prediction was made using data from its own day or later."
        )
    return predictions[PREDICTION_COLUMNS]


def accuracy_of(predictions: pd.DataFrame) -> float:
    """Share of predicted days that turned out right, as a percent."""
    correct = (predictions[PREDICTION_COLUMN] == predictions[TARGET_COLUMN]).mean()
    return float(correct * 100)


__all__ = [
    "PREDICTION_COLUMNS",
    "PREDICTION_COLUMN",
    "PROBABILITY_COLUMN",
    "TRAINED_THROUGH_COLUMN",
    "accuracy_of",
    "create_model",
    "walk_forward_predictions",
]
