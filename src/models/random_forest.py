"""Random Forest: a group of decision trees that vote together.

One tree asks a series of yes/no questions ("is today's return above zero?",
"is the RSI below 30?"). A single tree is too jumpy, so a forest grows a few
hundred of them on different samples and takes the majority vote.

The forest does not need the features to be on the same scale, and it also
reports how important each feature was, which is handy for explaining the
result.
"""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier

from src.config import RANDOM_FOREST_MAX_DEPTH, RANDOM_FOREST_TREES, RANDOM_STATE

MODEL_NAME = "Random Forest"


def create_random_forest(
    n_estimators: int = RANDOM_FOREST_TREES,
    max_depth: int | None = RANDOM_FOREST_MAX_DEPTH,
    random_state: int = RANDOM_STATE,
) -> RandomForestClassifier:
    """Build an untrained Random Forest.

    Args:
        n_estimators: How many trees to grow. 200 is a good balance.
        max_depth: How deep each tree may grow. Shallower trees are easier to
            read and less likely to memorise the training data.
        random_state: Seed, so the forest is identical from run to run.

    Returns:
        An untrained RandomForestClassifier.
    """
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        # class_weight="balanced" stops the model from ignoring the rarer of
        # the two outcomes when the market is mostly going one way.
        class_weight="balanced",
        n_jobs=-1,
    )


def describe() -> str:
    """One line describing the model, used by the command line tool."""
    return (
        f"Random Forest with {RANDOM_FOREST_TREES} trees up to "
        f"{RANDOM_FOREST_MAX_DEPTH} levels deep, voting together."
    )
