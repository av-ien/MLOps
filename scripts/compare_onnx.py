"""Compare registered PyTorch and ONNX models."""

import json
from pathlib import Path

import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from mlops.config import DEFAULT_CONFIG
from mlops.metrics import calculate_metrics
from mlops.onnx_inference import ONNXPredictor


def main() -> None:
    """Compare predictions on the same test split."""
    mlflow.set_tracking_uri("http://127.0.0.1:5001")

    export_report = json.loads(Path("reports/onnx_export.json").read_text())

    version = export_report["model_version"]

    model = mlflow.pytorch.load_model(
        f"models:/WineClassifier/{version}",
        map_location="cpu",
    )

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

    test_array = X_test.to_numpy(
        dtype=np.float32,
        copy=True,
    )

    with torch.inference_mode():
        torch_probs = model(torch.from_numpy(test_array)).numpy()

    predictor = ONNXPredictor()

    onnx_probs = predictor.predict_proba(test_array.tolist())

    torch_predictions = torch_probs.argmax(axis=1)

    onnx_predictions = onnx_probs.argmax(axis=1)

    difference = np.abs(torch_probs - onnx_probs)

    torch_metrics = calculate_metrics(
        y_test.tolist(),
        torch_predictions.tolist(),
    )

    onnx_metrics = calculate_metrics(
        y_test.tolist(),
        onnx_predictions.tolist(),
    )

    report = {
        "model_version": version,
        "test_samples": len(y_test),
        "max_absolute_difference": float(difference.max()),
        "mean_absolute_difference": float(difference.mean()),
        "probabilities_close": bool(
            np.allclose(
                torch_probs,
                onnx_probs,
                atol=1e-5,
                rtol=1e-4,
            )
        ),
        "identical_predictions": bool(
            np.array_equal(
                torch_predictions,
                onnx_predictions,
            )
        ),
        "prediction_agreement": float(np.mean(torch_predictions == onnx_predictions)),
        "pytorch_metrics": torch_metrics,
        "onnx_metrics": onnx_metrics,
    }

    path = Path("reports/onnx_comparison.json")

    path.write_text(json.dumps(report, indent=4) + "\n")

    print(json.dumps(report, indent=4))

    assert report["probabilities_close"]
    assert report["identical_predictions"]

    print("ONNX conversion validation passed.")


if __name__ == "__main__":
    main()
