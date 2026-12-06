"""Logistic Regression: the simplest model that can still learn a boundary.

The model answers one question: given today's numbers, is tomorrow more likely
to go up (1) or down (0)? It draws a straight line between the two groups.

Because the features are on very different scales (a price around 1400 and a
Z-score around 1.5), the numbers are standardised first. The scaling and the
model are kept together in a Pipeline so the standardiser is fitted on the
training data only and never sees the test data.
"""

from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import RANDOM_STATE

MODEL_NAME = "Logistic Regression"


def create_logistic_regression(
    max_iter: int = 1000,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """Build an untrained Logistic Regression model.

    Args:
        max_iter: How many times the optimiser may try. 1000 is plenty for
            standardised inputs.
        random_state: Seed, so the results do not change from run to run.

    Returns:
        A Pipeline with two steps, "scaler" and "model".
    """
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    max_iter=max_iter,
                    random_state=random_state,
                ),
            ),
        ]
    )


def describe() -> str:
    """One line describing the model, used by the command line tool."""
    return (
        "Logistic Regression on standardised features. Predicts the "
        "probability that tomorrow's close is above today's."
    )
