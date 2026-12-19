"""Evaluation metrics for wine classification."""

from sklearn.metrics import accuracy_score, f1_score


def calculate_metrics(
    y_true: list[int],
    y_pred: list[int],
) -> dict[str, float]:
    """Calculate accuracy and macro F1-score."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }
