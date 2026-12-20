"""Verify deployment of the container-trained model."""

import hashlib
import json
import subprocess
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from mlops.onnx_inference import ONNXPredictor


def main() -> None:
    """Compare local and deployed ONNX inference."""
    model_path = Path("models/container_wine_classifier.onnx")

    predictor = ONNXPredictor(model_path)

    data = pd.read_csv("data/raw/wine.csv")

    features = data.drop(columns=["target"]).to_numpy().tolist()

    local_probs = predictor.predict_proba(features)
    local_classes = predictor.predict(features)

    response = httpx.post(
        "http://127.0.0.1:8003/predict/batch",
        json={"features": features},
        timeout=30,
    )

    response.raise_for_status()

    result = response.json()

    assert result["count"] == len(features)

    docker_probs = np.asarray([item["probabilities"] for item in result["predictions"]])

    docker_classes = [item["predicted_class"] for item in result["predictions"]]

    local_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()

    docker_sha = subprocess.check_output(
        [
            "docker",
            "exec",
            "wine-api-hw10",
            "sha256sum",
            "/app/models/container_wine_classifier.onnx",
        ],
        text=True,
    ).split()[0]

    report = {
        "samples": len(features),
        "http_status": response.status_code,
        "identical_predictions": (local_classes == docker_classes),
        "probabilities_close": bool(
            np.allclose(
                local_probs,
                docker_probs,
                atol=1e-5,
                rtol=1e-4,
            )
        ),
        "max_absolute_difference": float(np.abs(local_probs - docker_probs).max()),
        "same_model_checksum": local_sha == docker_sha,
        "model_sha256": local_sha,
    }

    assert report["identical_predictions"]
    assert report["probabilities_close"]
    assert report["same_model_checksum"]

    Path("reports/container_deployment.json").write_text(
        json.dumps(report, indent=4) + "\n"
    )

    print(json.dumps(report, indent=4))
    print("Container-trained model deployment verified.")


if __name__ == "__main__":
    main()
