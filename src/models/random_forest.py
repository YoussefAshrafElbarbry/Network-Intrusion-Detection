from sklearn.ensemble import RandomForestClassifier

from src.data.data_loader import load_config


def build_random_forest(
    class_weight=None
) -> RandomForestClassifier:
    """Build a configurable Random Forest classifier."""

    config = load_config()

    rf_config = config["training"]["random_forest"]

    model = RandomForestClassifier(
        **rf_config,
        random_state=config["project"]["random_state"],
        class_weight=class_weight
    )

    return model