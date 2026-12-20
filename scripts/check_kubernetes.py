"""Verify Kubernetes inference and service connectivity."""

import json
import subprocess
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from mlops.onnx_inference import ONNXPredictor


def kubectl_json(*args: str) -> dict:
    """Read Kubernetes resource information."""
    output = subprocess.check_output(
        [
            "kubectl",
            "--context",
            "kind-mlops-lite",
            *args,
            "-o",
            "json",
        ],
        text=True,
    )

    return json.loads(output)


def main() -> None:
    """Validate the lightweight Kubernetes deployment."""
    api_url = "http://127.0.0.1:8004"
    mlflow_url = "http://127.0.0.1:5003"

    api_health = httpx.get(
        f"{api_url}/health",
        timeout=30,
    )
    api_health.raise_for_status()

    mlflow_health = httpx.get(
        f"{mlflow_url}/health",
        timeout=30,
    )
    mlflow_health.raise_for_status()

    data = pd.read_csv("data/raw/wine.csv")

    features = data.drop(columns=["target"]).to_numpy().tolist()

    predictor = ONNXPredictor("models/wine_classifier.onnx")

    local_probs = predictor.predict_proba(features)
    local_classes = predictor.predict(features)

    response = httpx.post(
        f"{api_url}/predict/batch",
        json={"features": features},
        timeout=60,
    )

    response.raise_for_status()

    result = response.json()

    assert result["count"] == len(features)

    cluster_classes = [item["predicted_class"] for item in result["predictions"]]

    cluster_probs = np.asarray(
        [item["probabilities"] for item in result["predictions"]]
    )

    invalid = httpx.post(
        f"{api_url}/predict",
        json={"features": [0.0] * 12},
        timeout=30,
    )

    nodes = kubectl_json("get", "nodes")
    pods = kubectl_json("get", "pods", "-n", "stage")

    ready_nodes = sum(
        any(
            condition["type"] == "Ready" and condition["status"] == "True"
            for condition in node["status"]["conditions"]
        )
        for node in nodes["items"]
    )

    pod_statuses = []

    for pod in pods["items"]:
        pod_statuses.append(
            {
                "name": pod["metadata"]["name"],
                "phase": pod["status"]["phase"],
                "ready": all(
                    item["ready"] for item in pod["status"]["containerStatuses"]
                ),
                "restarts": sum(
                    item["restartCount"] for item in pod["status"]["containerStatuses"]
                ),
            }
        )

    report = {
        "cluster": "mlops-lite",
        "total_nodes": len(nodes["items"]),
        "ready_nodes": ready_nodes,
        "api_health": api_health.status_code == 200,
        "mlflow_health": mlflow_health.status_code == 200,
        "samples": len(features),
        "identical_predictions": (local_classes == cluster_classes),
        "probabilities_close": bool(
            np.allclose(
                local_probs,
                cluster_probs,
                atol=1e-5,
                rtol=1e-4,
            )
        ),
        "max_probability_difference": float(np.abs(local_probs - cluster_probs).max()),
        "invalid_input_status": invalid.status_code,
        "pods": pod_statuses,
    }

    assert report["ready_nodes"] == report["total_nodes"]
    assert report["identical_predictions"]
    assert report["probabilities_close"]
    assert report["invalid_input_status"] == 422
    assert len(pod_statuses) == 2
    assert all(pod["ready"] for pod in pod_statuses)

    Path("reports/kubernetes_validation.json").write_text(
        json.dumps(report, indent=4) + "\n"
    )

    print(json.dumps(report, indent=4))


if __name__ == "__main__":
    main()
