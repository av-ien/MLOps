"""Evaluate the trained classification model."""

import json
from pathlib import Path

import joblib
import pandas as pd

from mlops.metrics import calculate_metrics


def evaluate_model() -> None:
    """Calculate and save test metrics."""
    test = pd.read_csv("data/processed/test.csv")

    X_test = test.drop(columns=["target"])
    y_test = test["target"]

    model = joblib.load("models/model.joblib")
    predictions = model.predict(X_test)

    metrics = calculate_metrics(
        y_test.tolist(),
        predictions.tolist(),
    )

    output_dir = Path("reports")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "metrics.json"

    output_path.write_text(json.dumps(metrics, indent=4) + "\n")

    print(json.dumps(metrics, indent=4))
    print(f"Metrics saved to {output_path}")


if __name__ == "__main__":
    evaluate_model()
