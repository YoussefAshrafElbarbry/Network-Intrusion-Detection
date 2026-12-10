import pandas as pd

from src.data.data_loader import load_config


ATTACK_CLASSES = (
    "Normal",
    "Analysis",
    "Backdoor",
    "DoS",
    "Exploits",
    "Fuzzers",
    "Generic",
    "Reconnaissance",
    "Shellcode",
    "Worms"
)


ATTACK_TO_ID = {
    name: index
    for index, name in enumerate(ATTACK_CLASSES)
}


ID_TO_ATTACK = {
    index: name
    for name, index in ATTACK_TO_ID.items()
}


def prepare_binary_target(
    dataframe: pd.DataFrame
) -> pd.Series:
    """Prepare binary classification labels."""

    config = load_config()

    target_column = config["features"]["binary_target"]

    target = dataframe[target_column]

    if not target.isin([0, 1]).all():
        raise ValueError("Invalid binary target values.")

    return target.astype("int32").copy()


def prepare_multiclass_target(
    dataframe: pd.DataFrame
) -> pd.Series:
    """Encode attack categories using fixed class IDs."""

    config = load_config()

    target_column = config["features"]["multiclass_target"]

    target = dataframe[target_column]

    if not target.isin(ATTACK_CLASSES).all():
        raise ValueError("Unknown attack categories detected.")

    encoded_target = target.map(ATTACK_TO_ID)

    return encoded_target.astype("int32")


def prepare_targets(
    dataframe: pd.DataFrame
) -> tuple[pd.Series, pd.Series]:
    """Prepare binary and multi-class targets."""

    y_binary = prepare_binary_target(dataframe)

    y_multiclass = prepare_multiclass_target(dataframe)

    expected_binary = (y_multiclass != 0).astype("int32")

    if not y_binary.eq(expected_binary).all():
        raise ValueError("Inconsistent target values.")

    return y_binary, y_multiclass


def decode_attack_label(encoded_label: int) -> str:
    """Convert an encoded attack ID into its class name."""

    if encoded_label not in ID_TO_ATTACK:
        raise ValueError(
            f"Invalid attack class ID: {encoded_label}"
        )

    return ID_TO_ATTACK[encoded_label]