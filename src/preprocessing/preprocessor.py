import numpy as np

import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from sklearn.preprocessing import StandardScaler

from src.data.data_loader import load_config

from src.preprocessing.feature_selection import (
    get_numerical_features,
    get_categorical_features
)


def build_random_forest_preprocessor() -> ColumnTransformer:
    """Build the preprocessing pipeline for Random Forest."""

    config = load_config()

    numerical_features = get_numerical_features()
    categorical_features = get_categorical_features()

    categorical_encoder = OneHotEncoder(
        handle_unknown=config["preprocessing"]["handle_unknown"],
        sparse_output=True,
        dtype=np.float32
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                "passthrough",
                numerical_features
            ),
            (
                "categorical",
                categorical_encoder,
                categorical_features
            )
        ],
        remainder="drop",
        sparse_threshold=1.0,
        verbose_feature_names_out=False
    )

    return preprocessor


def build_ann_preprocessor(
    use_log_transform: bool = False
) -> ColumnTransformer:
    """Build the ANN preprocessing pipeline."""

    config = load_config()

    numerical_features = get_numerical_features()
    categorical_features = get_categorical_features()

    log_features = config["preprocessing"]["ann"]["log_features"]

    numerical_steps = []

    if use_log_transform:

        selected_log_features = [
            column for column in log_features
            if column in numerical_features
        ]

        numerical_steps.append((
            "log_transform",
            FunctionTransformer(
                log_selected_features,
                kw_args={
                    "columns": selected_log_features
                },
                feature_names_out="one-to-one"
            )
        ))

    numerical_steps.append((
        "scaler",
        StandardScaler()
    ))

    numerical_pipeline = Pipeline(
        numerical_steps
    )

    categorical_encoder = OneHotEncoder(
        handle_unknown=config["preprocessing"]["handle_unknown"],
        sparse_output=False,
        dtype=np.float32
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                numerical_features
            ),
            (
                "categorical",
                categorical_encoder,
                categorical_features
            )
        ],
        remainder="drop",
        sparse_threshold=0.0,
        verbose_feature_names_out=False
    )

    return preprocessor


def log_selected_features(
    dataframe: pd.DataFrame,
    columns: list[str]
) -> pd.DataFrame:
    """Apply log1p to selected numerical features."""

    result = dataframe.astype("float64").copy()

    if (result[columns] < 0).any().any():
        raise ValueError(
            "Log transformation requires non-negative values."
        )

    result[columns] = np.log1p(result[columns])

    return result