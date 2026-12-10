import numpy as np
import pandas as pd

from pandas.api.types import (
    is_numeric_dtype,
    is_string_dtype
)


EXPECTED_COLUMNS = [
    "id", "dur", "proto", "service", "state",
    "spkts", "dpkts", "sbytes", "dbytes",
    "rate", "sttl", "dttl", "sload", "dload",
    "sloss", "dloss", "sinpkt", "dinpkt",
    "sjit", "djit", "swin", "stcpb", "dtcpb",
    "dwin", "tcprtt", "synack", "ackdat",
    "smean", "dmean", "trans_depth",
    "response_body_len", "ct_srv_src",
    "ct_state_ttl", "ct_dst_ltm",
    "ct_src_dport_ltm", "ct_dst_sport_ltm",
    "ct_dst_src_ltm", "is_ftp_login",
    "ct_ftp_cmd", "ct_flw_http_mthd",
    "ct_src_ltm", "ct_srv_dst",
    "is_sm_ips_ports", "attack_cat", "label"
]


CATEGORICAL_COLUMNS = [
    "proto",
    "service",
    "state",
    "attack_cat"
]


NUMERICAL_COLUMNS = [
    column for column in EXPECTED_COLUMNS
    if column not in CATEGORICAL_COLUMNS
]


VALID_ATTACK_CATEGORIES = {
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
}


def validate_dataset_schema(
    dataframe: pd.DataFrame
) -> None:
    """Validate the raw UNSW-NB15 labeled dataset."""

    if dataframe.empty:
        raise ValueError("Dataset is empty.")

    if dataframe.columns.duplicated().any():
        raise ValueError("Duplicate column names detected.")

    # Validate column names
    missing_columns = set(EXPECTED_COLUMNS) - set(
        dataframe.columns
    )

    unexpected_columns = set(dataframe.columns) - set(
        EXPECTED_COLUMNS
    )

    if missing_columns:
        raise ValueError(
            f"Missing columns: {sorted(missing_columns)}"
        )

    if unexpected_columns:
        raise ValueError(
            f"Unexpected columns: {sorted(unexpected_columns)}"
        )

    # Validate numerical data types
    for column in NUMERICAL_COLUMNS:
        if not is_numeric_dtype(dataframe[column]):
            raise ValueError(
                f"Column '{column}' must be numerical."
            )

    # Validate categorical data types
    for column in CATEGORICAL_COLUMNS:
        if not is_string_dtype(dataframe[column]):
            raise ValueError(
                f"Column '{column}' must contain strings."
            )

    # Validate missing values
    if dataframe.isna().any().any():
        raise ValueError("Missing values detected.")

    # Validate numerical values
    numerical_data = dataframe[NUMERICAL_COLUMNS]

    if not np.isfinite(numerical_data.to_numpy()).all():
        raise ValueError("Infinite numerical values detected.")

    if (numerical_data < 0).any().any():
        raise ValueError("Negative numerical values detected.")

    # Validate binary labels
    if not dataframe["label"].isin([0, 1]).all():
        raise ValueError("Invalid binary labels detected.")

    # Validate attack categories
    if not dataframe["attack_cat"].isin(
        VALID_ATTACK_CATEGORIES
    ).all():
        raise ValueError("Invalid attack categories detected.")

    # Validate target consistency
    expected_labels = (
        dataframe["attack_cat"] != "Normal"
    ).astype(int)

    if not dataframe["label"].eq(expected_labels).all():
        raise ValueError("Inconsistent target labels detected.")