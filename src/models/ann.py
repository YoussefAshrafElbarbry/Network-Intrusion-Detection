import tensorflow as tf

from tensorflow import keras
from tensorflow.keras import layers, regularizers

from src.data.data_loader import load_config


def build_ann(
    input_dim: int,
    task: str = "binary",
    model_overrides: dict | None = None
) -> keras.Model:
    """Build a configurable artificial neural network."""

    if input_dim <= 0:
        raise ValueError("Input dimension must be positive.")

    if task not in ["binary", "multiclass"]:
        raise ValueError("Invalid classification task.")

    config = load_config()

    ann_config = config["training"]["ann"].copy()

    if model_overrides:
        ann_config.update(model_overrides)

    dropout_rate = ann_config["dropout_rate"]

    l2_strength = ann_config["l2_regularization"]

    kernel_regularizer = (
        regularizers.l2(l2_strength)
        if l2_strength > 0
        else None
    )

    model = keras.Sequential(
        name=f"ann_{task}"
    )

    model.add(
        keras.Input(
            shape=(input_dim,),
            name="network_features"
        )
    )

    # Hidden layers
    for index, units in enumerate(
        ann_config["hidden_layers"],
        start=1
    ):

        model.add(
            layers.Dense(
                units=units,
                activation=ann_config["activation"],
                kernel_regularizer=kernel_regularizer,
                name=f"hidden_{index}"
            )
        )

        if dropout_rate > 0:
            model.add(
                layers.Dropout(
                    rate=dropout_rate,
                    name=f"dropout_{index}"
                )
            )

    # Output layer and loss function
    if task == "binary":

        model.add(
            layers.Dense(
                units=1,
                activation="sigmoid",
                name="binary_output"
            )
        )

        loss_function = "binary_crossentropy"

    else:

        model.add(
            layers.Dense(
                units=10,
                activation="softmax",
                name="multiclass_output"
            )
        )

        loss_function = (
            "sparse_categorical_crossentropy"
        )

    optimizer = keras.optimizers.get(
        ann_config["optimizer"]
    )

    optimizer.learning_rate = (
        ann_config["learning_rate"]
    )

    model.compile(
        optimizer=optimizer,
        loss=loss_function,
        metrics=["accuracy"]
    )

    return model