"""Export and validate the model produced by the Airflow pipeline."""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import onnx
import pandas as pd
import torch

from mlops.inference_model import WineInferenceModel
from mlops.model import WineClassifier
from mlops.onnx_inference import ONNXPredictor


def main() -> None:
    """Export the trained classifier with embedded preprocessing."""
    torch.set_num_threads(2)

    classifier = WineClassifier()

    classifier.load_state_dict(
        torch.load(
            "models/wine_classifier.pt",
            map_location="cpu",
            weights_only=True,
        )
    )

    scaler = joblib.load("data/processed/scaler.joblib")

    model = WineInferenceModel(
        classifier=classifier,
        mean=torch.tensor(scaler.mean_, dtype=torch.float32),
        scale=torch.tensor(scaler.scale_, dtype=torch.float32),
    )

    model.eval()

    output = Path("models/wine_classifier.onnx")

    torch.onnx.export(
        model,
        (torch.randn(4, 13),),
        str(output),
        input_names=["features"],
        output_names=["probabilities"],
        dynamic_shapes=({0: torch.export.Dim("batch")},),
        dynamo=True,
        opset_version=18,
        external_data=False,
    )

    onnx.checker.check_model(onnx.load(str(output)))

    test = pd.read_csv("data/processed/test.csv")

    scaled_features = test.drop(columns=["target"]).to_numpy()

    raw_features = scaler.inverse_transform(scaled_features)

    predictor = ONNXPredictor(output)

    probabilities = predictor.predict_proba(raw_features.tolist())

    predictions = predictor.predict(raw_features.tolist())

    with torch.inference_mode():
        expected = (
            classifier(
                torch.tensor(
                    scaled_features,
                    dtype=torch.float32,
                )
            )
            .argmax(dim=1)
            .tolist()
        )

    assert predictions == expected
    assert np.isfinite(probabilities).all()
    assert probabilities.shape == (len(test), 3)
    assert np.allclose(probabilities.sum(axis=1), 1.0)

    report = {
        "onnx_validated": True,
        "embedded_preprocessing": True,
        "prediction_agreement": True,
        "test_samples": len(test),
        "onnx_size_bytes": output.stat().st_size,
        "onnx_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }

    Path("reports/onnx_validation.json").write_text(json.dumps(report, indent=4) + "\n")

    print(json.dumps(report, indent=4))
    print("Airflow ONNX export: PASSED")


if __name__ == "__main__":
    main()
