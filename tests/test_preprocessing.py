import numpy as np
import pandas as pd
import pytest
import joblib

from scipy.sparse import issparse

from src.data.data_loader import (
    load_config,
    load_dataset
)

from src.data.schema_validator import (
    EXPECTED_COLUMNS,
    validate_dataset_schema
)

from src.preprocessing.feature_selection import (
    select_features,
    get_feature_columns,
    get_numerical_features,
    get_categorical_features
)

from src.preprocessing.target_preparation import (
    ATTACK_CLASSES,
    prepare_targets,
    decode_attack_label
)

from src.preprocessing.data_splitter import (
    generate_feature_groups,
    split_dataset,
    validate_split
)

from src.preprocessing.preprocessor import (
    build_random_forest_preprocessor,
    build_ann_preprocessor
)


@pytest.fixture
def sample_dataset():
    """Create a small synthetic dataset for testing."""

    rows = []

    for class_id, attack in enumerate(ATTACK_CLASSES):

        for group_id in range(10):

            for repeat in range(2):

                row = dict.fromkeys(EXPECTED_COLUMNS, 0)

                row.update({
                    "id": len(rows) + 1,
                    "dur": class_id * 10 + group_id + 1,
                    "proto": "tcp" if group_id % 2 == 0 else "udp",
                    "service": "-",
                    "state": "FIN",
                    "spkts": group_id + 1,
                    "sbytes": (group_id + 1) ** 3,
                    "attack_cat": attack,
                    "label": int(class_id != 0)
                })

                rows.append(row)

    return pd.DataFrame(
        rows,
        columns=EXPECTED_COLUMNS
    )


# ==========================================
# Configuration and Data Loading
# ==========================================

def test_configuration():

    config = load_config()

    assert config["dataset"]["name"] == "UNSW-NB15"
    assert config["splitting"]["validation_size"] == 0.20


def test_data_loader(tmp_path, sample_dataset):

    path = tmp_path / "sample.csv"

    sample_dataset.to_csv(path, index=False)

    loaded = load_dataset(path)

    assert loaded.shape == sample_dataset.shape


def test_missing_dataset(tmp_path):

    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "missing.csv")


def test_empty_dataset(tmp_path, sample_dataset):

    path = tmp_path / "empty.csv"

    sample_dataset.iloc[:0].to_csv(path, index=False)

    with pytest.raises(ValueError):
        load_dataset(path)


# ==========================================
# Schema Validation
# ==========================================

def test_valid_schema(sample_dataset):

    validate_dataset_schema(sample_dataset)


def test_missing_column(sample_dataset):

    invalid = sample_dataset.drop(columns=["dur"])

    with pytest.raises(ValueError, match="Missing columns"):
        validate_dataset_schema(invalid)


def test_invalid_numerical_type(sample_dataset):

    invalid = sample_dataset.assign(dur="invalid")

    with pytest.raises(ValueError, match="must be numerical"):
        validate_dataset_schema(invalid)


def test_inconsistent_targets(sample_dataset):

    invalid = sample_dataset.copy()

    invalid.loc[0, "label"] = 1

    with pytest.raises(ValueError, match="Inconsistent"):
        validate_dataset_schema(invalid)


# ==========================================
# Features and Targets
# ==========================================

def test_feature_selection(sample_dataset):

    X = select_features(sample_dataset)

    excluded = {
        "id",
        "label",
        "attack_cat",
        "is_ftp_login"
    }

    assert X.shape == (200, 41)
    assert excluded.isdisjoint(X.columns)
    assert list(X.columns) == get_feature_columns()
    assert len(get_numerical_features()) == 38
    assert len(get_categorical_features()) == 3


def test_target_encoding(sample_dataset):

    y_binary, y_multi = prepare_targets(sample_dataset)

    assert set(y_binary.unique()) == {0, 1}
    assert set(y_multi.unique()) == set(range(10))

    decoded = y_multi.map(decode_attack_label)

    assert decoded.eq(sample_dataset["attack_cat"]).all()


# ==========================================
# Group Generation and Data Splitting
# ==========================================

def test_feature_groups(sample_dataset):

    X = select_features(sample_dataset)

    groups = generate_feature_groups(X)

    assert len(groups) == 200
    assert groups.nunique() == 100
    assert groups.iloc[0] == groups.iloc[1]


def test_group_based_split(sample_dataset):

    X = select_features(sample_dataset)

    _, y = prepare_targets(sample_dataset)

    train_idx, val_idx = split_dataset(X, y)

    report = validate_split(
        X, y, train_idx, val_idx
    )

    assert report["shared_records"] == 0
    assert report["shared_groups"] == 0
    assert report["missing_records"] == 0
    assert report["training_classes"] == 10
    assert report["validation_classes"] == 10


def test_reject_group_leakage(sample_dataset):

    X = select_features(sample_dataset)

    _, y = prepare_targets(sample_dataset)

    train_idx = np.array([0])

    val_idx = np.arange(1, len(X))

    with pytest.raises(
        ValueError,
        match="Feature group leakage"
    ):
        validate_split(X, y, train_idx, val_idx)


# ==========================================
# Encoding and Scaling
# ==========================================

def test_unknown_category(sample_dataset):

    X = select_features(sample_dataset)

    preprocessor = build_random_forest_preprocessor()

    preprocessor.fit(X)

    new_data = X.iloc[:1].copy()

    new_data["proto"] = "unknown_test_protocol"

    transformed = preprocessor.transform(new_data)

    assert transformed.shape[0] == 1

    assert transformed.shape[1] == len(
        preprocessor.get_feature_names_out()
    )

    encoder = preprocessor.named_transformers_[
        "categorical"
    ]

    encoded = encoder.transform(
        new_data[get_categorical_features()]
    ).toarray()

    protocol_count = len(encoder.categories_[0])

    assert np.all(encoded[:, :protocol_count] == 0)


def test_ann_standardization(sample_dataset):

    X = select_features(sample_dataset)

    preprocessor = build_ann_preprocessor()

    transformed = preprocessor.fit_transform(X)

    numerical_count = len(get_numerical_features())

    numerical = transformed[:, :numerical_count]

    assert np.isfinite(transformed).all()

    np.testing.assert_allclose(
        numerical.mean(axis=0),
        0,
        atol=1e-6
    )

    scaler = preprocessor.named_transformers_[
        "numerical"
    ].named_steps["scaler"]

    expected_std = np.where(
        scaler.var_ > 0, 1.0, 0.0
    )

    np.testing.assert_allclose(
        numerical.std(axis=0),
        expected_std,
        atol=1e-6
    )


def test_log_transformation(sample_dataset):

    X = select_features(sample_dataset)

    standard = build_ann_preprocessor(
        use_log_transform=False
    )

    logarithmic = build_ann_preprocessor(
        use_log_transform=True
    )

    standard_output = standard.fit_transform(X)

    log_output = logarithmic.fit_transform(X)

    assert standard_output.shape == log_output.shape
    assert np.isfinite(log_output).all()

    assert not np.allclose(
        standard_output,
        log_output
    )


# ==========================================
# Artifact Saving and Loading
# ==========================================

@pytest.mark.parametrize(
    "pipeline_name",
    ["rf", "ann_standard", "ann_log"]
)
def test_preprocessor_artifact(
    tmp_path,
    sample_dataset,
    pipeline_name
):

    X = select_features(sample_dataset)

    if pipeline_name == "rf":
        preprocessor = build_random_forest_preprocessor()
    else:
        preprocessor = build_ann_preprocessor(
            use_log_transform=pipeline_name == "ann_log"
        )

    original = preprocessor.fit_transform(X)

    path = tmp_path / "preprocessor.joblib"

    joblib.dump(preprocessor, path)

    loaded = joblib.load(path)

    restored = loaded.transform(X)

    if issparse(original):
        original = original.toarray()

    if issparse(restored):
        restored = restored.toarray()

    np.testing.assert_allclose(
        original,
        restored,
        rtol=1e-7,
        atol=1e-8
    )

    assert np.array_equal(
        preprocessor.get_feature_names_out(),
        loaded.get_feature_names_out()
    )