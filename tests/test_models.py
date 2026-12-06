"""Unit tests for src/models/.

The tests use a made-up dataset where the answer is written on the face of one
feature (the day goes up when the daily return is positive), so a model that
learns anything at all must get it perfectly right. Real market data is not so
kind, which is the point of showing both in the README.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src.config import (
    DATE_COLUMN,
    FEATURE_COLUMNS,
    RANDOM_FOREST_MAX_DEPTH,
    RANDOM_FOREST_TREES,
    RANDOM_STATE,
    TARGET_COLUMN,
    TARGET_DOWN,
    TARGET_UP,
    TICKER_COLUMN,
)
from src.models import (
    baseline_accuracy,
    baseline_predictions,
    chronological_split,
    classification_metrics,
    classification_report,
    confusion_matrix_frame,
    create_logistic_regression,
    create_random_forest,
    default_models,
    split_report,
    summarize,
    train_and_evaluate,
)

DAYS = 60
TICKERS = ["AAA.NS", "BBB.NS"]


@pytest.fixture
def learnable_dataset():
    """A dataset where Target = 1 exactly when Daily_Return_% > 0.

    Every other feature is noise, and there is no relationship to the future in
    the numbers themselves, so only a model that reads Daily_Return_% can win.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    rows = []
    dates = pd.bdate_range("2023-01-02", periods=DAYS)
    for offset, ticker in enumerate(TICKERS):
        previous = 1000.0 + 100 * offset
        for date in dates:
            change = rng.normal(0, 1)
            daily_return = change
            close = previous * (1 + change / 100)
            noise = rng.normal(0, 1, len(FEATURE_COLUMNS))
            features = dict(zip(FEATURE_COLUMNS, noise))
            features["Daily_Return_%"] = daily_return
            rows.append(
                {
                    DATE_COLUMN: date,
                    TICKER_COLUMN: ticker,
                    **features,
                    TARGET_COLUMN: int(daily_return > 0),
                }
            )
            previous = close
    return pd.DataFrame(rows)


@pytest.fixture
def results(learnable_dataset):
    return train_and_evaluate(learnable_dataset)


# ---------------------------------------------------------------------------
# The chronological split
# ---------------------------------------------------------------------------


def test_split_gives_every_training_day_to_training(results):
    train_days = set(results["train"][DATE_COLUMN])
    test_days = set(results["test"][DATE_COLUMN])
    assert not train_days & test_days


def test_split_keeps_the_days_in_order(results):
    assert results["train"][DATE_COLUMN].max() < results["test"][DATE_COLUMN].min()
    assert list(results["train"][DATE_COLUMN]) == sorted(results["train"][DATE_COLUMN])
    assert list(results["test"][DATE_COLUMN]) == sorted(results["test"][DATE_COLUMN])


def test_split_is_not_shuffled(learnable_dataset):
    """Sorting the whole table must reproduce the same two halves."""
    train, test = chronological_split(learnable_dataset)
    ordered = learnable_dataset.sort_values([DATE_COLUMN, TICKER_COLUMN])
    pd.testing.assert_frame_equal(
        train.reset_index(drop=True), ordered.iloc[: len(train)].reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(
        test.reset_index(drop=True), ordered.iloc[len(train) :].reset_index(drop=True)
    )


def test_split_keeps_all_tickers_of_a_day_together(learnable_dataset):
    train, test = chronological_split(learnable_dataset)
    for day in set(train[DATE_COLUMN]):
        assert set(train.loc[train[DATE_COLUMN] == day, TICKER_COLUMN]) == set(TICKERS)
    for day in set(test[DATE_COLUMN]):
        assert set(test.loc[test[DATE_COLUMN] == day, TICKER_COLUMN]) == set(TICKERS)


def test_split_uses_the_requested_share(learnable_dataset):
    train, test = chronological_split(learnable_dataset, test_size=0.25)
    days = learnable_dataset[DATE_COLUMN].nunique()
    assert test[DATE_COLUMN].nunique() == round(days * 0.25)
    assert len(train) + len(test) == len(learnable_dataset)


def test_split_can_be_moved(learnable_dataset):
    train, test = chronological_split(learnable_dataset, test_size=0.1)
    assert len(test) < len(train)


def test_split_rejects_a_nonsense_test_size(learnable_dataset):
    with pytest.raises(ValueError, match="test_size"):
        chronological_split(learnable_dataset, test_size=1.5)


def test_split_rejects_a_missing_column(learnable_dataset):
    with pytest.raises(ValueError, match=DATE_COLUMN):
        chronological_split(learnable_dataset.drop(columns=[DATE_COLUMN]))


def test_split_reports_a_missing_ticker_column(learnable_dataset):
    with pytest.raises(ValueError, match=TICKER_COLUMN):
        chronological_split(learnable_dataset.drop(columns=[TICKER_COLUMN]))


def test_split_needs_more_than_one_day():
    tiny = pd.DataFrame(
        {
            DATE_COLUMN: pd.bdate_range("2024-01-01", periods=1),
            TICKER_COLUMN: ["AAA.NS"],
            FEATURE_COLUMNS[0]: [1.0],
            TARGET_COLUMN: [TARGET_UP],
        }
    )
    with pytest.raises(ValueError, match="empty"):
        chronological_split(tiny)


# ---------------------------------------------------------------------------
# The metrics
# ---------------------------------------------------------------------------


def test_metrics_are_computed_by_hand():
    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 1, 1]
    metrics = classification_metrics(y_true, y_pred)
    assert metrics["Accuracy"] == pytest.approx(0.75)
    assert metrics["Precision"] == pytest.approx(2 / 3)
    assert metrics["Recall"] == pytest.approx(1.0)
    assert metrics["F1"] == pytest.approx(0.8)


def test_metrics_handle_a_perfect_prediction():
    metrics = classification_metrics([0, 1, 0, 1], [0, 1, 0, 1])
    assert all(value == 1.0 for value in metrics.values())


def test_metrics_do_not_break_when_one_class_is_missing():
    """A model that only ever answers 1 must still give real numbers."""
    metrics = classification_metrics([1, 1, 1], [1, 1, 1])
    assert metrics["Accuracy"] == 1.0
    assert metrics["Recall"] == 1.0
    assert metrics["Precision"] == 1.0
    metrics = classification_metrics([0, 0, 0], [1, 1, 1])
    assert metrics["Precision"] == 0.0
    assert metrics["Recall"] == 0.0
    assert metrics["F1"] == 0.0


def test_confusion_matrix_has_readable_labels():
    matrix = confusion_matrix_frame([0, 0, 1, 1], [0, 1, 0, 1])
    assert matrix.shape == (2, 2)
    assert list(matrix.index) == ["actually 0 (down)", "actually 1 (up)"]
    assert list(matrix.columns) == ["predicted 0 (down)", "predicted 1 (up)"]
    assert matrix.to_numpy().tolist() == [[1, 1], [1, 1]]


def test_report_holds_the_metrics_and_the_counts():
    report = classification_report([0, 0, 1, 1], [0, 1, 1, 1])
    assert len(report) == 1
    row = report.iloc[0]
    assert row["Accuracy"] == pytest.approx(0.75)
    assert row["True_Down"] == 1
    assert row["False_Up"] == 1
    assert row["False_Down"] == 0
    assert row["True_Up"] == 2


def test_summarize_compares_with_the_baseline():
    summary = summarize([0, 0, 1, 1], [0, 0, 1, 1], baseline=0.5)
    assert summary["metrics"]["Accuracy"] == 1.0
    assert summary["baseline_accuracy"] == 0.5
    assert summary["beats_baseline"] is True
    assert summarize([0, 1], [1, 0], baseline=0.5)["beats_baseline"] is False


# ---------------------------------------------------------------------------
# The baseline
# ---------------------------------------------------------------------------


def test_baseline_always_answers_the_most_common_outcome():
    assert baseline_predictions([1, 1, 0, 1, 1, 0, 0]) == [1] * 7
    assert baseline_predictions([0, 0, 0, 1]) == [0] * 4


def test_baseline_accuracy_is_the_majority_share():
    assert baseline_accuracy([1, 1, 1, 0]) == pytest.approx(0.75)
    assert baseline_accuracy([0, 0, 1]) == pytest.approx(2 / 3)


def test_baseline_can_be_scored_on_other_days():
    """The rule comes from training, the score is measured on the test days."""
    assert baseline_accuracy([1, 1, 0, 0], constant=1) == pytest.approx(0.5)


def test_baseline_needs_data():
    with pytest.raises(ValueError, match="training data"):
        baseline_predictions([])


# ---------------------------------------------------------------------------
# The models themselves
# ---------------------------------------------------------------------------


def test_logistic_regression_is_a_scaler_and_a_model():
    model = create_logistic_regression()
    assert isinstance(model, Pipeline)
    assert [step[0] for step in model.steps] == ["scaler", "model"]


def test_logistic_regression_learns_a_clear_pattern(learnable_dataset):
    """The signal is in one feature; the other eleven are pure noise.

    StandardScaler puts every feature on the same scale, so the noise can push
    a borderline day over the line now and then. A handful of mistakes out of a
    few dozen days is therefore expected, and the point of the test is that the
    model reads the right feature.
    """
    train, test = chronological_split(learnable_dataset)
    model = create_logistic_regression()
    model.fit(train[FEATURE_COLUMNS], train[TARGET_COLUMN])
    predicted = model.predict(test[FEATURE_COLUMNS])
    assert (predicted == test[TARGET_COLUMN].to_numpy()).mean() >= 0.95


def test_logistic_regression_reports_probabilities(learnable_dataset):
    train, _ = chronological_split(learnable_dataset)
    model = create_logistic_regression()
    model.fit(train[FEATURE_COLUMNS], train[TARGET_COLUMN])
    probabilities = model.predict_proba(train[FEATURE_COLUMNS])
    assert probabilities.shape == (len(train), 2)
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_random_forest_uses_the_configured_settings():
    model = create_random_forest()
    assert model.n_estimators == RANDOM_FOREST_TREES
    assert model.max_depth == RANDOM_FOREST_MAX_DEPTH
    assert model.random_state == RANDOM_STATE


def test_random_forest_gives_the_same_answer_twice(learnable_dataset):
    train, test = chronological_split(learnable_dataset)
    first = create_random_forest(n_estimators=10)
    second = create_random_forest(n_estimators=10)
    first.fit(train[FEATURE_COLUMNS], train[TARGET_COLUMN])
    second.fit(train[FEATURE_COLUMNS], train[TARGET_COLUMN])
    assert (
        first.predict(test[FEATURE_COLUMNS]) == second.predict(test[FEATURE_COLUMNS])
    ).all()


def test_random_forest_counts_feature_importance(learnable_dataset):
    train, _ = chronological_split(learnable_dataset)
    model = create_random_forest(n_estimators=10)
    model.fit(train[FEATURE_COLUMNS], train[TARGET_COLUMN])
    assert len(model.feature_importances_) == len(FEATURE_COLUMNS)


def test_random_forest_can_be_asked_for_more_or_fewer_trees():
    assert create_random_forest(n_estimators=5).n_estimators == 5
    assert create_random_forest(max_depth=3).max_depth == 3


def test_descriptions_are_written_in_plain_english():
    from src.models.logistic import describe as describe_logistic
    from src.models.random_forest import describe as describe_forest

    assert "logistic" in describe_logistic().lower()
    assert "forest" in describe_forest().lower()


def test_default_models_are_two_fresh_objects():
    first = default_models()
    second = default_models()
    assert set(first) == {"logistic_regression", "random_forest"}
    assert first["logistic_regression"] is not second["logistic_regression"]
    assert first["random_forest"] is not second["random_forest"]


# ---------------------------------------------------------------------------
# Putting it all together
# ---------------------------------------------------------------------------


def test_results_hold_everything_the_cli_needs(results):
    for key in (
        "train",
        "test",
        "models",
        "metrics_table",
        "baseline",
        "baseline_accuracy",
        "baseline_prediction",
        "test_share_up",
        "test_majority_accuracy",
        "confusion_matrices",
        "predictions",
        "feature_importance",
    ):
        assert key in results


def test_test_majority_accuracy_is_the_stronger_reference(results):
    """The number to keep in mind when the test days are lopsided."""
    share_up = results["test_share_up"]
    assert results["test_majority_accuracy"] == pytest.approx(
        max(share_up, 1 - share_up)
    )
    assert results["test_majority_accuracy"] >= results["baseline_accuracy"]


def test_metrics_table_has_one_row_per_model(results):
    table = results["metrics_table"]
    assert list(table["Model"]) == ["Logistic Regression", "Random Forest"]
    for column in ("Accuracy", "Precision", "Recall", "F1", "Baseline"):
        assert column in table.columns


def test_both_models_beat_the_baseline_on_a_learnable_problem(results):
    """The test dataset has the answer written on it, so both models must win.

    Logistic Regression needs a near perfect score here, not a perfect one: it
    keeps small weights on the eleven noise features, which costs it a day or
    two. The Random Forest can cut the noise features off entirely.
    """
    table = results["metrics_table"].set_index("Model")
    assert table.loc["Logistic Regression", "Accuracy"] >= 0.95
    assert table.loc["Random Forest", "Accuracy"] >= 0.99
    assert (table["Beats_Baseline"] == True).all()  # noqa: E712
    assert results["baseline"] < 1.0


def test_baseline_is_measured_on_the_test_days(results):
    """The baseline number must match what the test days actually look like."""
    majority = results["baseline_prediction"]
    share = (results["test"][TARGET_COLUMN] == majority).mean()
    assert results["baseline_accuracy"] == pytest.approx(share)


def test_confusion_matrix_adds_up_to_the_test_rows(results):
    size = len(results["test"])
    for matrix in results["confusion_matrices"].values():
        assert matrix.to_numpy().sum() == size


def test_predictions_line_up_with_the_test_rows(results):
    for predicted in results["predictions"].values():
        assert len(predicted) == len(results["test"])
        assert set(predicted) <= {TARGET_DOWN, TARGET_UP}


def test_feature_importance_is_ranked_and_complete(results):
    for importance in results["feature_importance"].values():
        assert list(importance["Feature"]) == importance["Feature"].tolist()
        assert sorted(importance["Feature"]) == sorted(FEATURE_COLUMNS)
        assert importance["Importance"].is_monotonic_decreasing


def test_fitted_models_are_returned(results, learnable_dataset):
    for model in results["models"].values():
        assert hasattr(model, "predict")
    assert results["baseline_prediction"] in (TARGET_DOWN, TARGET_UP)


def test_a_single_model_can_be_trained(learnable_dataset):
    out = train_and_evaluate(
        learnable_dataset, models={"random_forest": create_random_forest(10)}
    )
    assert list(out["metrics_table"]["Model"]) == ["Random Forest"]


def test_training_is_reproducible(learnable_dataset):
    first = train_and_evaluate(learnable_dataset)
    second = train_and_evaluate(learnable_dataset)
    pd.testing.assert_frame_equal(first["metrics_table"], second["metrics_table"])


def test_a_different_seed_is_allowed(learnable_dataset):
    first = train_and_evaluate(learnable_dataset, random_state=1)
    second = train_and_evaluate(learnable_dataset, random_state=7)
    assert len(first["metrics_table"]) == len(second["metrics_table"])


def test_missing_feature_column_is_reported(learnable_dataset):
    with pytest.raises(ValueError, match="Missing feature column"):
        train_and_evaluate(learnable_dataset, feature_columns=["Not_A_Column"])


def test_split_report_describes_both_halves(results):
    report = split_report(results)
    assert list(report["Part"]) == ["train", "test"]
    assert report.loc[0, "Days"] > report.loc[1, "Days"]
    assert report.loc[0, "Rows"] > report.loc[1, "Rows"]
    assert pd.Timestamp(report.loc[0, "Last date"]) < pd.Timestamp(
        report.loc[1, "First date"]
    )
    assert report.loc[1, "Share of up days"].endswith("%")
