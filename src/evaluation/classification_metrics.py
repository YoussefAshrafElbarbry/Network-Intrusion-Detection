import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report
)


def calculate_classification_metrics(
    y_true,
    y_pred
) -> dict:
    """Calculate common classification metrics."""

    return {
        "accuracy": accuracy_score(
            y_true, y_pred
        ),

        "balanced_accuracy": balanced_accuracy_score(
            y_true, y_pred
        ),

        "precision_macro": precision_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        ),

        "recall_macro": recall_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        ),

        "f1_macro": f1_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        ),

        "f1_weighted": f1_score(
            y_true, y_pred,
            average="weighted",
            zero_division=0
        )
    }


def calculate_binary_metrics(
    y_true,
    y_pred
) -> dict:
    """Calculate binary intrusion detection metrics."""

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("Invalid binary targets.")

    if not np.isin(y_pred, [0, 1]).all():
        raise ValueError("Invalid binary predictions.")

    metrics = calculate_classification_metrics(
        y_true, y_pred
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    metrics.update({
        "attack_precision": precision_score(
            y_true, y_pred,
            zero_division=0
        ),

        "attack_recall": recall_score(
            y_true, y_pred,
            zero_division=0
        ),

        "attack_f1": f1_score(
            y_true, y_pred,
            zero_division=0
        ),

        "false_positive_rate": (
            fp / (fp + tn)
            if fp + tn > 0 else 0.0
        ),

        "false_negative_rate": (
            fn / (fn + tp)
            if fn + tp > 0 else 0.0
        ),

        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp)
    })

    return metrics


def get_classification_report(
    y_true,
    y_pred,
    labels,
    class_names
) -> dict:
    """Generate a detailed classification report."""

    return classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )