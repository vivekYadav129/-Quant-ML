"""Measuring how good a prediction was.

Four numbers are used, all computed the same way in every project:

accuracy
    How many of the days were called right, out of all the days.
precision
    Of the days the model called "up", how many really went up.
recall
    Of the days that really went up, how many the model spotted.
F1-score
    A single number between precision and recall, so both have to be good.

Plus the confusion matrix, which shows exactly where the mistakes are, and the
baseline: what a model gets if it simply always answers the most common
outcome. A model that cannot beat the baseline has learned nothing.
"""

from __future__ import annotations

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.config import TARGET_DOWN, TARGET_UP

METRIC_NAMES = ["Accuracy", "Precision", "Recall", "F1"]


def classification_metrics(y_true, y_pred) -> dict[str, float]:
    """Accuracy, precision, recall and F1 for a binary prediction.

    Args:
        y_true: The real outcomes, 0 or 1.
        y_pred: What the model predicted, 0 or 1.

    Returns:
        A dictionary with the four numbers, all between 0 and 1.
    """
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def confusion_matrix_frame(y_true, y_pred) -> pd.DataFrame:
    """The confusion matrix as a small table with readable labels.

    ```
                     predicted down   predicted up
    actually down          TN               FP
    actually up            FN               TP
    ```

    Args:
        y_true: The real outcomes.
        y_pred: What the model predicted.

    Returns:
        A 2x2 DataFrame indexed by the real outcome.
    """
    matrix = confusion_matrix(y_true, y_pred, labels=[TARGET_DOWN, TARGET_UP])
    return pd.DataFrame(
        matrix,
        index=[f"actually {TARGET_DOWN} (down)", f"actually {TARGET_UP} (up)"],
        columns=[f"predicted {TARGET_DOWN} (down)", f"predicted {TARGET_UP} (up)"],
    )


def baseline_predictions(y_train) -> list[int]:
    """The cheapest possible model: always predict the most common outcome.

    Args:
        y_train: The outcomes of the training days. Only these are read, so the
            rule is never built with knowledge of the test days.

    Returns:
        One repeated prediction, as long as the training data.
    """
    values = pd.Series(list(y_train))
    if values.empty:
        raise ValueError("There is no training data to build a baseline from.")
    return [int(values.value_counts().idxmax())] * len(values)


def baseline_accuracy(y_true, constant: int | None = None) -> float:
    """How accurate the cheapest model would be on the given days.

    Args:
        y_true: The outcomes to score the baseline on, usually the test days.
        constant: The answer to give every day. Taken from the training days by
            default, which is the fair way to build the rule.

    Returns:
        The share of days the fixed answer got right, between 0 and 1.

    This is the number to beat: if a model scores below it, the model is worse
    than answering with one fixed answer every day.
    """
    values = pd.Series(list(y_true))
    if values.empty:
        raise ValueError("There is no data to score the baseline on.")
    if constant is None:
        constant = baseline_predictions(values)[0]
    return float(accuracy_score(values, [int(constant)] * len(values)))


def classification_report(y_true, y_pred) -> pd.DataFrame:
    """Every number for one model in a single row, ready to print or save."""
    metrics = classification_metrics(y_true, y_pred)
    matrix = confusion_matrix(y_true, y_pred, labels=[TARGET_DOWN, TARGET_UP])
    metrics["True_Down"] = int(matrix[0, 0])
    metrics["False_Up"] = int(matrix[0, 1])
    metrics["False_Down"] = int(matrix[1, 0])
    metrics["True_Up"] = int(matrix[1, 1])
    return pd.DataFrame([metrics])


def summarize(y_true, y_pred, baseline: float | None = None) -> dict:
    """Metrics plus the confusion matrix and the baseline, for one model.

    Args:
        y_true: The real outcomes of the test set.
        y_pred: What the model predicted for the test set.
        baseline: Baseline accuracy from baseline_accuracy(), if known.

    Returns:
        A dictionary with the keys metrics, confusion_matrix and baseline.
    """
    summary = {
        "metrics": classification_metrics(y_true, y_pred),
        "confusion_matrix": confusion_matrix_frame(y_true, y_pred),
    }
    if baseline is not None:
        summary["baseline_accuracy"] = float(baseline)
        summary["beats_baseline"] = bool(summary["metrics"]["Accuracy"] > baseline)
    return summary
