from pathlib import Path

import numpy as np

from sklearn.metrics import f1_score

from tensorflow import keras

from src.data.data_loader import load_config


class ValidationMacroF1(keras.callbacks.Callback):
    """Calculate validation macro F1 after each epoch."""

    def __init__(
        self,
        X_val,
        y_val,
        batch_size=256
    ):
        super().__init__()

        self.X_val = X_val

        self.y_val = np.asarray(
            y_val
        ).ravel()

        self.batch_size = batch_size

    def on_epoch_end(self, epoch, logs=None):

        if logs is None:
            raise RuntimeError(
                "Epoch logs are unavailable."
            )

        probabilities = self.model.predict(
            self.X_val,
            batch_size=self.batch_size,
            verbose=0
        )

        if not np.isfinite(probabilities).all():
            raise ValueError(
                "Invalid validation probabilities."
            )

        if probabilities.shape[1] == 1:

            predictions = (
                probabilities.ravel() >= 0.5
            ).astype(np.int32)

            labels = [0, 1]

        else:

            predictions = np.argmax(
                probabilities,
                axis=1
            )

            labels = list(
                range(probabilities.shape[1])
            )

        score = f1_score(
            self.y_val,
            predictions,
            labels=labels,
            average="macro",
            zero_division=0
        )

        logs["val_f1_macro"] = float(score)

        print(
            f"\nValidation Macro F1: {score:.6f}"
        )


def build_ann_callbacks(
    model_path,
    history_path,
    patience=None,
    monitor="val_loss",
    validation_data=None,
    batch_size=256
):
    """Create reusable ANN training callbacks."""

    config = load_config()

    ann_config = config["training"]["ann"]

    model_path = Path(model_path)

    history_path = Path(history_path)

    model_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    history_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if patience is None:

        patience = ann_config[
            "early_stopping_patience"
        ]

    if monitor not in [
        "val_loss",
        "val_f1_macro"
    ]:

        raise ValueError(
            f"Unsupported monitor: {monitor}"
        )

    callbacks = []

    mode = (
        "max"
        if monitor == "val_f1_macro"
        else "min"
    )

    if monitor == "val_f1_macro":

        if validation_data is None:

            raise ValueError(
                "Validation data is required "
                "for macro F1 monitoring."
            )

        X_val, y_val = validation_data

        callbacks.append(

            ValidationMacroF1(
                X_val=X_val,
                y_val=y_val,
                batch_size=batch_size
            )
        )

    callbacks.extend([

        keras.callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor=monitor,
            mode=mode,
            save_best_only=True,
            verbose=1
        ),

        keras.callbacks.EarlyStopping(
            monitor=monitor,
            mode=mode,
            patience=patience,
            restore_best_weights=True,
            verbose=1
        ),

        keras.callbacks.CSVLogger(
            filename=str(history_path),
            append=False
        ),

        keras.callbacks.TerminateOnNaN()
    ])

    return callbacks