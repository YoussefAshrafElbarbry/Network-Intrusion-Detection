from pathlib import Path

import pandas as pd
import yaml
from src.data.schema_validator import validate_dataset_schema

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config() -> dict:
    """Load project configuration from YAML."""

    config_path = PROJECT_ROOT / "config.yaml"

    if not config_path.is_file():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}"
        )

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    return config


def load_dataset(file_path: str | Path) -> pd.DataFrame:
    """Load a CSV dataset from the given path."""

    dataset_path = PROJECT_ROOT / file_path

    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Dataset file not found: {dataset_path}"
        )

    dataframe = pd.read_csv(dataset_path)

    if dataframe.empty:
        raise ValueError(
            f"Dataset is empty: {dataset_path}"
        )

    return dataframe


def load_training_data() -> pd.DataFrame:
    """Load and validate the training dataset."""

    config = load_config()

    dataframe = load_dataset(
        config["dataset"]["train_path"]
    )

    validate_dataset_schema(dataframe)

    return dataframe


def load_testing_data() -> pd.DataFrame:
    """Load and validate the testing dataset."""

    config = load_config()

    dataframe = load_dataset(
        config["dataset"]["test_path"]
    )

    validate_dataset_schema(dataframe)

    return dataframe