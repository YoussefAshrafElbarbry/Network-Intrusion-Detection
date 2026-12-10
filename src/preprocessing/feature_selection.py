import pandas as pd

from src.data.data_loader import load_config
from src.data.schema_validator import EXPECTED_COLUMNS


def get_feature_columns() -> list[str]:
    """Return the selected model input columns."""

    config = load_config()
    feature_config = config["features"]

    excluded_columns = {
        feature_config["identifier"],
        feature_config["binary_target"],
        feature_config["multiclass_target"],
        *feature_config["excluded_features"]
    }

    return [
        column for column in EXPECTED_COLUMNS
        if column not in excluded_columns
    ]


def select_features(
    dataframe: pd.DataFrame
) -> pd.DataFrame:
    """Select model input features in a consistent order."""

    feature_columns = get_feature_columns()

    missing_columns = set(feature_columns) - set(
        dataframe.columns
    )

    if missing_columns:
        raise ValueError(
            f"Missing input features: {sorted(missing_columns)}"
        )

    return dataframe[feature_columns].copy()


def get_categorical_features() -> list[str]:
    """Return selected categorical feature names."""

    config = load_config()

    feature_columns = get_feature_columns()

    return [
        column
        for column in config["features"]["categorical_features"]
        if column in feature_columns
    ]


def get_numerical_features() -> list[str]:
    """Return selected numerical feature names."""

    categorical_features = get_categorical_features()

    return [
        column for column in get_feature_columns()
        if column not in categorical_features
    ]