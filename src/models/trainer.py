"""Training the models and testing them on data they have never seen.

The order of the data matters more than anything else here.

A random split would put day 1 next to day 900 in the training set and let the
model learn from the future. Instead the days are kept in order: the first 80%
of the trading days train the model, the last 20% test it. Every date in the
test set is later than every date in the training set, so the test really shows
how the model behaves on new days.

    from src.models import chronological_split, train_and_evaluate

    train, test = chronological_split(dataset)
    results = train_and_evaluate(dataset)
    print(results["metrics_table"])
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (
    DATE_COLUMN,
    FEATURE_COLUMNS,
    RANDOM_STATE,
    TARGET_COLUMN,
    TARGET_UP,
    TEST_SIZE,
    TICKER_COLUMN,
)
from src.features import features_and_target
from src.models.evaluate import (
    METRIC_NAMES,
    baseline_accuracy,
    baseline_predictions,
    classification_report,
    confusion_matrix_frame,
)
from src.models.logistic import create_logistic_regression
from src.models.random_forest import create_random_forest
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
}


def chronological_split(
    dataset: pd.DataFrame,
    test_size: float = TEST_SIZE,
    date_column: str = DATE_COLUMN,
    ticker_column: str = TICKER_COLUMN,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by date, oldest days first, without any shuffling.

    The cut is made on the list of unique dates, so all tickers of one day stay
    together: no date can appear in both halves.

    Args:
        dataset: The table built by src.features.build_dataset().
        test_size: Share of the trading days to keep for testing, 0.2 by
            default.
        date_column: Column holding the date.
        ticker_column: Column holding the ticker.

    Returns:
        The training frame and the test frame.
    """
    if not 0 < test_size < 1:
        raise ValueError(f"test_size must be between 0 and 1, got {test_size}.")
    for column in (date_column, ticker_column):
        if column not in dataset.columns:
            raise ValueError(f"Column '{column}' is not in the dataset.")

    dates = sorted(pd.to_datetime(dataset[date_column]).unique())
    cut = int(len(dates) * (1 - test_size))
    cut = min(max(cut, 1), len(dates) - 1)
    boundary = dates[cut]

    ordered = dataset.sort_values([date_column, ticker_column])
    train = ordered[ordered[date_column] < boundary].reset_index(drop=True)
    test = ordered[ordered[date_column] >= boundary].reset_index(drop=True)

    if train.empty or test.empty:
        raise ValueError(
            "The split left one side empty. Try a different test_size or more days."
        )
    logger.info(
        "Chronological split: %d training day(s) up to %s, %d test day(s) from %s.",
        train[date_column].nunique(),
        boundary,
        test[date_column].nunique(),
        test[date_column].min(),
    )
    return train, test


def default_models(random_state: int = RANDOM_STATE) -> dict:
    """The two models this project uses, ready to be trained."""
    return {
        "logistic_regression": create_logistic_regression(random_state=random_state),
        "random_forest": create_random_forest(random_state=random_state),
    }


def _predict(model, X: pd.DataFrame) -> pd.Series:
    """Predicted labels for a feature matrix."""
    return pd.Series(model.predict(X), index=X.index)


def _feature_importance(model, feature_columns: list[str]) -> pd.DataFrame:
    """How much each feature mattered, largest first.

    A Random Forest reports importances directly. A Pipeline hides them behind
    its last step, and there the absolute weight of each coefficient is used, so
    a big number always means the feature moved the prediction a long way.
    """
    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
    elif hasattr(model, "steps") and hasattr(model.steps[-1][1], "coef_"):
        values = np.abs(model.steps[-1][1].coef_[0])
    else:
        return pd.DataFrame(columns=["Feature", "Importance"])

    return (
        pd.DataFrame({"Feature": feature_columns, "Importance": values})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )


def train_and_evaluate(
    dataset: pd.DataFrame,
    feature_columns: list[str] | None = None,
    models: dict | None = None,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> dict:
    """Train every model on the early days and score it on the later ones.

    Args:
        dataset: The table built by src.features.build_dataset().
        feature_columns: The columns to use, FEATURE_COLUMNS by default.
        models: The models to compare, default_models() by default.
        test_size: Share of the days kept aside for testing.
        random_state: Seed handed to the models.

    Returns:
        A dictionary with the keys train, test, models, metrics_table,
        baseline, baseline_accuracy, baseline_prediction, test_share_up,
        test_majority_accuracy, confusion_matrices, predictions and
        feature_importance.
    """
    columns = feature_columns or FEATURE_COLUMNS
    train, test = chronological_split(dataset, test_size)

    X_train, y_train = features_and_target(train, columns)
    X_test, y_test = features_and_target(test, columns)

    # The baseline is the "always predict the majority" rule. The majority is
    # read from the training days only, then scored on the test days, exactly
    # like the models are, so the comparison is fair.
    baseline_prediction = int(baseline_predictions(y_train)[0])
    baseline = baseline_accuracy(y_test, baseline_prediction)
    logger.info(
        "Baseline accuracy on the test days (always predict %d): %.4f",
        baseline_prediction,
        baseline,
    )

    # A second, weaker reference number: what a perfect guess of the test set's
    # majority would have scored. It uses the test answers, so it can only be
    # used for reporting, never for training or for tuning anything.
    test_share_up = float((y_test == TARGET_UP).mean())
    test_majority = max(test_share_up, 1.0 - test_share_up)

    chosen = models if models is not None else default_models(random_state)
    rows = []
    matrices = {}
    predictions = {}
    importances = {}
    fitted = {}

    for name, model in chosen.items():
        label = MODEL_LABELS.get(name, name)
        model.fit(X_train, y_train)
        predicted = _predict(model, X_test)

        report = classification_report(y_test, predicted)
        report.insert(0, "Model", label)
        report["Baseline"] = baseline
        report["Beats_Baseline"] = bool(report["Accuracy"].iloc[0] > baseline)
        rows.append(report)
        matrices[label] = confusion_matrix_frame(y_test, predicted)
        predictions[label] = predicted
        importances[label] = _feature_importance(model, columns)
        fitted[name] = model

        accuracy = report["Accuracy"].iloc[0]
        logger.info("%s accuracy %.4f (baseline %.4f).", label, accuracy, baseline)

    metrics_table = pd.concat(rows, ignore_index=True)
    ordered = [column for column in METRIC_NAMES if column in metrics_table.columns]
    extra = [
        column
        for column in metrics_table.columns
        if column not in ordered and column != "Model"
    ]
    metrics_table = metrics_table[["Model", *ordered, *extra]]

    return {
        "train": train,
        "test": test,
        "models": fitted,
        "metrics_table": metrics_table,
        "baseline": baseline,
        "baseline_accuracy": baseline,
        "baseline_prediction": baseline_prediction,
        "test_share_up": test_share_up,
        "test_majority_accuracy": test_majority,
        "confusion_matrices": matrices,
        "predictions": predictions,
        "feature_importance": importances,
    }


def split_report(results: dict) -> pd.DataFrame:
    """A small table describing how the data was split and how balanced it is."""
    train, test = results["train"], results["test"]
    return pd.DataFrame(
        [
            {
                "Part": "train",
                "Rows": len(train),
                "Days": train[DATE_COLUMN].nunique(),
                "First date": train[DATE_COLUMN].min().date(),
                "Last date": train[DATE_COLUMN].max().date(),
                "Share of up days": f"{train[TARGET_COLUMN].mean():.1%}",
            },
            {
                "Part": "test",
                "Rows": len(test),
                "Days": test[DATE_COLUMN].nunique(),
                "First date": test[DATE_COLUMN].min().date(),
                "Last date": test[DATE_COLUMN].max().date(),
                "Share of up days": f"{test[TARGET_COLUMN].mean():.1%}",
            },
        ]
    )


__all__ = [
    "chronological_split",
    "default_models",
    "split_report",
    "train_and_evaluate",
]
