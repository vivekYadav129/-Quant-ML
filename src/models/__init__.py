"""The machine learning models used by QuantEdge.

Two classical models live here, both explained in plain English in their own
module:

    from src.models import train_and_evaluate

    results = train_and_evaluate(dataset)
    print(results["metrics_table"])

No deep learning anywhere: the goal is a model a reader can follow.
"""

from src.models.evaluate import (
    baseline_accuracy,
    baseline_predictions,
    classification_metrics,
    classification_report,
    confusion_matrix_frame,
    summarize,
)
from src.models.logistic import create_logistic_regression
from src.models.random_forest import create_random_forest
from src.models.trainer import (
    chronological_split,
    default_models,
    split_report,
    train_and_evaluate,
)

__all__ = [
    "baseline_accuracy",
    "baseline_predictions",
    "chronological_split",
    "classification_metrics",
    "classification_report",
    "confusion_matrix_frame",
    "create_logistic_regression",
    "create_random_forest",
    "default_models",
    "split_report",
    "summarize",
    "train_and_evaluate",
]
