"""Evaluate the container-trained ONNX model."""

import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.model_selection import train_test_split

from mlops.config import DEFAULT_CONFIG
from mlops.metrics import calculate_metrics
from mlops.onnx_inference import ONNXPredictor


def main() -> None:
    """Evaluate the model on the held-out test split."""
    data = pd.read_csv("data/raw/wine.csv")

    features = data.drop(columns=["target"])
    targets = data["target"]

    _, X_test, _, y_test = train_test_split(
        features,
        targets,
        test_size=DEFAULT_CONFIG.test_size,
        random_state=DEFAULT_CONFIG.random_state,
        stratify=targets,
    )

    samples = X_test.to_numpy().tolist()

    baseline = ONNXPredictor("models/wine_classifier.onnx")

    trained = ONNXPredictor("models/container_wine_classifier.onnx")

    baseline_probs = baseline.predict_proba(samples)
    trained_probs = trained.predict_proba(samples)

    baseline_predictions = baseline.predict(samples)
    trained_predictions = trained.predict(samples)

    metrics = calculate_metrics(
        y_test.tolist(),
        trained_predictions,
    )

    source = json.loads(Path("reports/container_training.json").read_text())

    result = {
        "source_run_id": source["run_id"],
        "test_samples": len(y_test),
        "test_accuracy": metrics["accuracy"],
        "test_f1_macro": metrics["f1_macro"],
        "correct_predictions": int(
            np.sum(np.asarray(trained_predictions) == y_test.to_numpy())
        ),
        "same_classes_as_hw07": (baseline_predictions == trained_predictions),
        "probabilities_close": bool(
            np.allclose(
                baseline_probs,
                trained_probs,
                atol=1e-5,
                rtol=1e-4,
            )
        ),
        "max_probability_difference": float(
            np.abs(baseline_probs - trained_probs).max()
        ),
    }

    mlflow.set_tracking_uri("http://127.0.0.1:5002")

    client = MlflowClient()

    client.log_metric(
        source["run_id"],
        "test_accuracy",
        metrics["accuracy"],
    )

    client.log_metric(
        source["run_id"],
        "test_f1_macro",
        metrics["f1_macro"],
    )

    client.log_artifact(
        source["run_id"],
        "models/container_wine_classifier.onnx",
        artifact_path="onnx",
    )

    Path("reports/container_model_evaluation.json").write_text(
        json.dumps(result, indent=4) + "\n"
    )

    print(json.dumps(result, indent=4))


if __name__ == "__main__":
    main()
