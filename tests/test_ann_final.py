import os
import json
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from tensorflow import keras

from src.models.ann import build_ann

from src.evaluation.classification_metrics import (
    calculate_binary_metrics,
    calculate_classification_metrics,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = (
    PROJECT_ROOT
    / "reports"
    / "ann"
    / "final_ann_configuration.json"
)

MANIFEST_PATH = (
    PROJECT_ROOT
    / "reports"
    / "ann"
    / "final_ann_artifact_manifest.csv"
)

EXPECTED_CLASSES = [
    "Normal",
    "Analysis",
    "Backdoor",
    "DoS",
    "Exploits",
    "Fuzzers",
    "Generic",
    "Reconnaissance",
    "Shellcode",
    "Worms",
]

EXPECTED_THRESHOLDS = {
    "high_sensitivity": 0.51,
    "balanced": 0.63,
    "low_false_alarm": 0.64,
}


def file_sha256(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


@pytest.fixture(scope="module")
def final_artifacts():

    required = (
        os.getenv("ANN_REQUIRE_ARTIFACTS") == "1"
    )

    if not CONFIG_PATH.is_file():

        if required:
            pytest.fail("Missing final ANN configuration")

        pytest.skip("Final ANN configuration unavailable")

    config = json.loads(
        CONFIG_PATH.read_text(encoding="utf-8")
    )

    model_path = (
        PROJECT_ROOT / config["model_relative_path"]
    )

    preprocessor_path = (
        PROJECT_ROOT / config["preprocessor_relative_path"]
    )

    missing = [
        str(path)
        for path in [model_path, preprocessor_path]
        if not path.is_file()
    ]

    if missing:

        if required:
            pytest.fail(
                f"Missing ANN artifacts: {missing}"
            )

        pytest.skip(
            "Generated ANN artifacts unavailable"
        )

    model = keras.models.load_model(
        model_path,
        compile=False,
    )

    preprocessor = joblib.load(
        preprocessor_path
    )

    return {
        "config": config,
        "model": model,
        "preprocessor": preprocessor,
        "model_path": model_path,
        "preprocessor_path": preprocessor_path,
    }


# --------------------------------------------------
# ANN architecture tests
# --------------------------------------------------

def test_binary_ann_architecture():

    model = build_ann(
        input_dim=193,
        task="binary",
    )

    assert model.input_shape[-1] == 193
    assert model.output_shape[-1] == 1

    assert (
        model.layers[-1].activation.__name__
        == "sigmoid"
    )


def test_multiclass_ann_architecture():

    model = build_ann(
        input_dim=193,
        task="multiclass",
    )

    assert model.input_shape[-1] == 193
    assert model.output_shape[-1] == 10

    assert model.count_params() == 35498

    assert (
        model.layers[-1].activation.__name__
        == "softmax"
    )


def test_final_ann_hidden_layers():

    model = build_ann(
        input_dim=193,
        task="multiclass",
        model_overrides={
            "hidden_layers": [128, 64, 32],
            "dropout_rate": 0.1,
            "l2_regularization": 0.0,
        },
    )

    dense_layers = [
        layer
        for layer in model.layers
        if isinstance(layer, keras.layers.Dense)
    ]

    assert [
        layer.units
        for layer in dense_layers
    ] == [128, 64, 32, 10]


def test_final_ann_dropout():

    model = build_ann(
        input_dim=193,
        task="multiclass",
        model_overrides={
            "dropout_rate": 0.1,
        },
    )

    dropout_layers = [
        layer
        for layer in model.layers
        if isinstance(layer, keras.layers.Dropout)
    ]

    assert len(dropout_layers) == 3

    assert all(
        np.isclose(layer.rate, 0.1)
        for layer in dropout_layers
    )


# --------------------------------------------------
# Probability and prediction tests
# --------------------------------------------------

def test_binary_probability_output():

    model = build_ann(
        input_dim=193,
        task="binary",
    )

    inputs = np.zeros(
        (5, 193),
        dtype=np.float32,
    )

    probabilities = model(
        inputs,
        training=False,
    ).numpy()

    assert probabilities.shape == (5, 1)

    assert np.isfinite(probabilities).all()

    assert (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all()


def test_multiclass_probability_output():

    model = build_ann(
        input_dim=193,
        task="multiclass",
    )

    inputs = np.zeros(
        (5, 193),
        dtype=np.float32,
    )

    probabilities = model(
        inputs,
        training=False,
    ).numpy()

    assert probabilities.shape == (5, 10)

    assert np.isfinite(probabilities).all()

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-6,
    )


def test_attack_probability_aggregation():

    probabilities = np.array([
        [0.70] + [0.30 / 9] * 9,
        [0.20] + [0.80 / 9] * 9,
    ])

    attack_scores = 1.0 - probabilities[:, 0]

    np.testing.assert_allclose(
        attack_scores,
        [0.30, 0.80],
    )

    np.testing.assert_allclose(
        attack_scores,
        probabilities[:, 1:].sum(axis=1),
    )


def test_operating_threshold_boundary():

    attack_scores = np.array([
        0.20,
        0.51,
        0.62,
        0.63,
        0.64,
        0.90,
    ])

    predictions = (
        attack_scores >= 0.63
    ).astype(np.int32)

    np.testing.assert_array_equal(
        predictions,
        [0, 0, 0, 1, 1, 1],
    )


def test_operating_modes_monotonicity():

    scores = np.linspace(
        0,
        1,
        1001,
    )

    high_sensitivity = scores >= 0.51

    balanced = scores >= 0.63

    low_false_alarm = scores >= 0.64

    assert (
        high_sensitivity.sum()
        >= balanced.sum()
        >= low_false_alarm.sum()
    )

    assert np.all(
        low_false_alarm <= balanced
    )

    assert np.all(
        balanced <= high_sensitivity
    )


# --------------------------------------------------
# Evaluation metrics tests
# --------------------------------------------------

def test_binary_detection_metrics():

    actual = np.array([0, 0, 1, 1])

    predicted = np.array([0, 1, 0, 1])

    metrics = calculate_binary_metrics(
        actual,
        predicted,
    )

    assert metrics["true_positives"] == 1
    assert metrics["true_negatives"] == 1
    assert metrics["false_positives"] == 1
    assert metrics["false_negatives"] == 1

    assert metrics["accuracy"] == pytest.approx(0.5)

    assert metrics["attack_recall"] == pytest.approx(0.5)

    assert metrics["false_positive_rate"] == pytest.approx(0.5)


def test_perfect_multiclass_metrics():

    actual = np.arange(10)

    predicted = actual.copy()

    metrics = calculate_classification_metrics(
        actual,
        predicted,
    )

    assert metrics["accuracy"] == pytest.approx(1.0)

    assert metrics["f1_macro"] == pytest.approx(1.0)

    assert metrics["recall_macro"] == pytest.approx(1.0)


# --------------------------------------------------
# Model serialization test
# --------------------------------------------------

def test_ann_serialization(tmp_path):

    model = build_ann(
        input_dim=193,
        task="multiclass",
    )

    inputs = np.ones(
        (3, 193),
        dtype=np.float32,
    )

    expected = model(
        inputs,
        training=False,
    ).numpy()

    model_path = tmp_path / "test_ann.keras"

    model.save(model_path)

    restored_model = keras.models.load_model(
        model_path,
        compile=False,
    )

    actual = restored_model(
        inputs,
        training=False,
    ).numpy()

    np.testing.assert_allclose(
        actual,
        expected,
        atol=1e-6,
    )


# --------------------------------------------------
# Final trained artifact tests
# --------------------------------------------------

def test_final_configuration(final_artifacts):

    config = final_artifacts["config"]

    assert config["configuration"] == "ANN-07A Reference"

    assert config["random_seed"] == 42

    assert config["raw_features"] == 41

    assert config["input_features"] == 193

    assert config["output_classes"] == 10

    assert config["class_names"] == EXPECTED_CLASSES

    assert config["class_mapping"] == {
        name: index
        for index, name in enumerate(EXPECTED_CLASSES)
    }

    assert config["normal_class_index"] == 0

    assert config["operating_thresholds"] == EXPECTED_THRESHOLDS

    assert config["default_operating_mode"] == "balanced"

    assert config["default_threshold"] == 0.63

    assert config["official_test_evaluated"] is False


def test_final_model_integrity(final_artifacts):

    assert file_sha256(
        final_artifacts["model_path"]
    ) == final_artifacts["config"]["model_sha256"]


def test_final_preprocessor_integrity(final_artifacts):

    assert file_sha256(
        final_artifacts["preprocessor_path"]
    ) == final_artifacts["config"]["preprocessor_sha256"]


def test_final_saved_model_architecture(final_artifacts):

    model = final_artifacts["model"]

    assert model.input_shape[-1] == 193

    assert model.output_shape[-1] == 10

    assert model.count_params() == 35498


def test_final_end_to_end_prediction(final_artifacts):

    config = final_artifacts["config"]

    preprocessor = final_artifacts["preprocessor"]

    model = final_artifacts["model"]

    raw_features = config["raw_feature_names"]

    # Synthetic records for integration testing.
    record = {
        feature: 0.0
        for feature in raw_features
    }

    record.update({
        "proto": "tcp",
        "service": "http",
        "state": "FIN",
    })

    raw_inputs = pd.DataFrame(
        [record, record],
        columns=raw_features,
    )

    encoded_inputs = np.asarray(
        preprocessor.transform(raw_inputs),
        dtype=np.float32,
    )

    assert encoded_inputs.shape == (2, 193)

    assert np.isfinite(encoded_inputs).all()

    probabilities = model(
        encoded_inputs,
        training=False,
    ).numpy()

    assert probabilities.shape == (2, 10)

    assert np.isfinite(probabilities).all()

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-6,
    )

    attack_scores = np.clip(
        1.0 - probabilities[:, 0],
        0.0,
        1.0,
    )

    multiclass_predictions = np.argmax(
        probabilities,
        axis=1,
    )

    assert multiclass_predictions.shape == (2,)

    assert (
        (multiclass_predictions >= 0)
        & (multiclass_predictions < 10)
    ).all()

    for threshold in EXPECTED_THRESHOLDS.values():

        binary_predictions = (
            attack_scores >= threshold
        ).astype(np.int32)

        assert binary_predictions.shape == (2,)

        assert set(
            binary_predictions.tolist()
        ).issubset({0, 1})


def test_final_artifact_manifest(final_artifacts):

    assert MANIFEST_PATH.is_file()

    manifest = pd.read_csv(MANIFEST_PATH)

    assert len(manifest) == 25

    assert manifest["relative_path"].is_unique

    assert manifest["status"].eq("VERIFIED").all()

    for artifact in manifest.to_dict(
        orient="records"
    ):

        path = (
            PROJECT_ROOT
            / artifact["relative_path"]
        )

        assert path.is_file()

        assert path.stat().st_size == artifact["size_bytes"]

        assert file_sha256(path) == artifact["sha256"]