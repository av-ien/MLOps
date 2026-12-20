"""Integration checks for Docker Compose services."""

import json
import os
import subprocess
from pathlib import Path

import httpx
import numpy as np
import pandas as pd


def main() -> None:
    """Validate running services and inference equivalence."""
    api_url = os.environ.get(
        "COMPOSE_API_URL",
        "http://127.0.0.1:8002",
    )

    mlflow_url = os.environ.get(
        "COMPOSE_MLFLOW_URI",
        "http://127.0.0.1:5002",
    )

    api_health = httpx.get(f"{api_url}/health", timeout=10)

    mlflow_health = httpx.get(f"{mlflow_url}/health", timeout=10)

    api_health.raise_for_status()
    mlflow_health.raise_for_status()

    assert api_health.json()["status"] == "healthy"

    data = pd.read_csv("data/raw/wine.csv")

    payload = {"features": (data.drop(columns=["target"]).to_numpy().tolist())}

    reference = httpx.post(
        "http://127.0.0.1:8001/predict/batch",
        json=payload,
        timeout=30,
    )

    compose = httpx.post(
        f"{api_url}/predict/batch",
        json=payload,
        timeout=30,
    )

    reference.raise_for_status()
    compose.raise_for_status()

    a = reference.json()["predictions"]
    b = compose.json()["predictions"]

    assert len(a) == len(b) == len(data)

    reference_probs = np.asarray([item["probabilities"] for item in a])

    compose_probs = np.asarray([item["probabilities"] for item in b])

    invalid = httpx.post(
        f"{api_url}/predict",
        json={"features": [1.0] * 12},
        timeout=10,
    )

    internal_network = subprocess.check_output(
        [
            "docker",
            "compose",
            "exec",
            "-T",
            "api",
            "python",
            "-c",
            (
                "import urllib.request; "
                "r = urllib.request.urlopen("
                "'http://mlflow:5000/health', timeout=5); "
                "print(r.status)"
            ),
        ],
        text=True,
    ).strip()

    report = {
        "api_health": api_health.status_code == 200,
        "mlflow_health": mlflow_health.status_code == 200,
        "internal_network": internal_network == "200",
        "samples": len(data),
        "identical_predictions": (
            [item["predicted_class"] for item in a]
            == [item["predicted_class"] for item in b]
        ),
        "probabilities_close": bool(
            np.allclose(
                reference_probs,
                compose_probs,
                atol=1e-5,
                rtol=1e-4,
            )
        ),
        "max_absolute_difference": float(np.abs(reference_probs - compose_probs).max()),
        "invalid_request_status": invalid.status_code,
    }

    assert report["api_health"]
    assert report["mlflow_health"]
    assert report["internal_network"]
    assert report["identical_predictions"]
    assert report["probabilities_close"]
    assert report["invalid_request_status"] == 422

    path = Path("reports/compose_integration.json")

    path.write_text(json.dumps(report, indent=4) + "\n")

    print(json.dumps(report, indent=4))
    print("All Docker Compose integration checks passed.")


if __name__ == "__main__":
    main()
