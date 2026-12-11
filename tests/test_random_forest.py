import numpy as np
import pytest
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_classification

from src.models.random_forest import (
    build_random_forest
)

from src.evaluation.classification_metrics import (
    calculate_classification_metrics,
    calculate_binary_metrics,
    get_classification_report
)


def test_model_creation():

    model = build_random_forest()

    assert isinstance(model, RandomForestClassifier)
    assert model.n_estimators == 100
    assert model.random_state == 42
    assert model.class_weight is None


@pytest.mark.parametrize(
    "weight",
    [None, "balanced", {0: 0.5, 1: 2.0}]
)
def test_class_weight_configuration(weight):

    model = build_random_forest(
        class_weight=weight
    )

    assert model.class_weight == weight


def test_regularization_configuration():

    model = build_random_forest()

    model.set_params(
        max_depth=24,
        min_samples_leaf=2
    )

    assert model.max_depth == 24
    assert model.min_samples_leaf == 2

    original = build_random_forest()

    assert original.max_depth is None
    assert original.min_samples_leaf == 1


@pytest.mark.parametrize("n_classes", [2, 10])
def test_model_training_and_prediction(n_classes):

    X, y = make_classification(
        n_samples=300,
        n_features=12,
        n_informative=8,
        n_redundant=0,
        n_classes=n_classes,
        random_state=42
    )

    model = build_random_forest()

    model.set_params(
        n_estimators=5,
        n_jobs=1
    )

    model.fit(X, y)

    predictions = model.predict(X)

    probabilities = model.predict_proba(X)

    assert predictions.shape == (300,)
    assert probabilities.shape == (300, n_classes)
    assert len(model.classes_) == n_classes

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        1.0
    )


def test_classification_metrics():

    y_true = [0, 1, 2, 0, 1, 2]

    metrics = calculate_classification_metrics(
        y_true, y_true
    )

    assert metrics["accuracy"] == 1.0
    assert metrics["f1_macro"] == 1.0
    assert metrics["recall_macro"] == 1.0


def test_binary_metrics():

    y_true = [0, 0, 1, 1, 1]
    y_pred = [0, 1, 0, 1, 1]

    metrics = calculate_binary_metrics(
        y_true, y_pred
    )

    assert metrics["true_negatives"] == 1
    assert metrics["false_positives"] == 1
    assert metrics["false_negatives"] == 1
    assert metrics["true_positives"] == 2

    assert metrics["accuracy"] == pytest.approx(0.6)

    assert metrics["attack_recall"] == pytest.approx(
        2 / 3
    )

    assert metrics["false_positive_rate"] == (
        pytest.approx(0.5)
    )

    assert metrics["false_negative_rate"] == (
        pytest.approx(1 / 3)
    )


@pytest.mark.parametrize(
    "y_true,y_pred",
    [
        ([0, 2], [0, 1]),
        ([0, 1], [0, 2])
    ]
)
def test_invalid_binary_labels(y_true, y_pred):

    with pytest.raises(ValueError):
        calculate_binary_metrics(
            y_true, y_pred
        )


def test_classification_report():

    report = get_classification_report(
        [0, 0, 1, 1],
        [0, 1, 1, 1],
        labels=[0, 1],
        class_names=["Normal", "Attack"]
    )

    assert report["Normal"]["support"] == 2
    assert report["Attack"]["support"] == 2
    assert report["accuracy"] == 0.75


def test_model_serialization(tmp_path):

    X, y = make_classification(
        n_samples=100,
        n_features=8,
        random_state=42
    )

    model = build_random_forest()

    model.set_params(
        n_estimators=5,
        n_jobs=1
    )

    model.fit(X, y)

    original_predictions = model.predict(X)

    path = tmp_path / "test_model.joblib"

    joblib.dump(model, path)

    restored = joblib.load(path)

    restored_predictions = restored.predict(X)

    np.testing.assert_array_equal(
        original_predictions,
        restored_predictions
    )