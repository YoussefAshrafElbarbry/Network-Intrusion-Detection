import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold

from src.data.data_loader import load_config


def generate_feature_groups(
    features: pd.DataFrame
) -> pd.Series:
    """Assign identical feature rows to the same group."""

    if features.empty:
        raise ValueError("Input features are empty.")

    if features.columns.duplicated().any():
        raise ValueError("Duplicate feature names detected.")

    groups = features.groupby(
        list(features.columns),
        sort=False,
        dropna=False
    ).ngroup()

    return groups.astype("int64").rename("group_id")

def split_dataset(
    features: pd.DataFrame,
    target: pd.Series
) -> tuple[np.ndarray, np.ndarray]:
    """Create a stratified, group-aware train-validation split."""

    if len(features) != len(target):
        raise ValueError("Features and targets length mismatch.")

    if not features.index.equals(target.index):
        raise ValueError("Features and targets index mismatch.")

    config = load_config()

    validation_size = config["splitting"]["validation_size"]
    random_state = config["project"]["random_state"]

    if not 0 < validation_size <= 0.5:
        raise ValueError("Invalid validation size.")

    n_splits = round(1 / validation_size)

    if not np.isclose(1 / n_splits, validation_size):
        raise ValueError(
            "Validation size must match 1 / n_splits."
        )

    groups = generate_feature_groups(features)

    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state
    )

    overall_distribution = target.value_counts(
        normalize=True
    )

    all_classes = set(target.unique())

    best_score = float("inf")
    best_split = None

    for train_indices, val_indices in splitter.split(
        features, target, groups
    ):

        train_target = target.iloc[train_indices]
        val_target = target.iloc[val_indices]

        if set(train_target.unique()) != all_classes:
            continue

        if set(val_target.unique()) != all_classes:
            continue

        actual_val_size = len(val_indices) / len(features)

        size_error = abs(
            actual_val_size - validation_size
        )

        val_distribution = val_target.value_counts(
            normalize=True
        ).reindex(
            overall_distribution.index,
            fill_value=0
        )

        distribution_error = (
            val_distribution - overall_distribution
        ).abs().sum()

        score = size_error + distribution_error

        if score < best_score:
            best_score = score
            best_split = (train_indices, val_indices)

    if best_split is None:
        raise ValueError(
            "No suitable group-aware split was found."
        )

    return best_split


def validate_split(
    features: pd.DataFrame,
    target: pd.Series,
    train_indices: np.ndarray,
    val_indices: np.ndarray
) -> dict:
    """Validate split integrity and prevent feature-group leakage."""

    if not features.index.equals(target.index):
        raise ValueError("Features and targets index mismatch.")

    # Validate index integrity
    all_indices = np.concatenate([
        train_indices,
        val_indices
    ])

    if not np.array_equal(
        np.sort(all_indices),
        np.arange(len(features))
    ):
        raise ValueError(
            "Missing, duplicate, or invalid record indices."
        )

    # Check shared record indices
    shared_indices = np.intersect1d(
        train_indices,
        val_indices
    )

    if len(shared_indices) > 0:
        raise ValueError("Shared records detected.")

    # Generate feature groups
    groups = generate_feature_groups(features)

    train_groups = set(groups.iloc[train_indices])
    val_groups = set(groups.iloc[val_indices])

    shared_groups = train_groups.intersection(
        val_groups
    )

    if shared_groups:
        raise ValueError("Feature group leakage detected.")

    # Validate class coverage
    all_classes = set(target.unique())

    train_classes = set(
        target.iloc[train_indices].unique()
    )

    val_classes = set(
        target.iloc[val_indices].unique()
    )

    if train_classes != all_classes:
        raise ValueError("Missing training classes.")

    if val_classes != all_classes:
        raise ValueError("Missing validation classes.")

    return {
        "total_records": len(features),
        "training_records": len(train_indices),
        "validation_records": len(val_indices),
        "training_groups": len(train_groups),
        "validation_groups": len(val_groups),
        "shared_records": len(shared_indices),
        "shared_groups": len(shared_groups),
        "missing_records": 0,
        "training_classes": len(train_classes),
        "validation_classes": len(val_classes)
    }