"""Smoke test for the CI-built inference container."""

import json
import time
from pathlib import Path

import httpx
import numpy as np
from sklearn.datasets import load_wine

from mlops.onnx_inference import ONNXPredictor


def main() -> None:
    """Verify container health and inference consistency."""
    base_url = "http://127.0.0.1:8080"

    with httpx.Client(timeout=10) as client:
        for _ in range(60):
            try:
                response = client.get(f"{base_url}/health")

                if response.status_code == 200:
                    break
            except httpx.RequestError:
                pass

            time.sleep(2)
        else:
            raise RuntimeError("Container did not become healthy")

        health = client.get(f"{base_url}/health")
        health.raise_for_status()

        assert health.json() == {"status": "healthy"}

        info = client.get(f"{base_url}/model/info")
        info.raise_for_status()

        assert info.json()["input_features"] == 13
        assert info.json()["output_classes"] == 3

        features = load_wine().data.tolist()

        predictor = ONNXPredictor("models/wine_classifier.onnx")

        expected_classes = predictor.predict(features)
        expected_probs = predictor.predict_proba(features)

        response = client.post(
            f"{base_url}/predict/batch",
            json={"features": features},
        )

        response.raise_for_status()

        result = response.json()

        assert result["count"] == len(features)

        actual_classes = [item["predicted_class"] for item in result["predictions"]]

        actual_probs = np.asarray(
            [item["probabilities"] for item in result["predictions"]]
        )

        assert expected_classes == actual_classes

        assert np.allclose(
            expected_probs,
            actual_probs,
            atol=1e-5,
            rtol=1e-4,
        )

        invalid = client.post(
            f"{base_url}/predict",
            json={"features": [0.0] * 12},
        )

        assert invalid.status_code == 422

    report = {
        "health_check": True,
        "model_info_verified": True,
        "samples": len(features),
        "identical_predictions": True,
        "max_probability_difference": float(
            np.abs(expected_probs - actual_probs).max()
        ),
        "invalid_input_status": invalid.status_code,
        "smoke_test_passed": True,
    }

    path = Path("reports/ci_container_validation.json")

    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(json.dumps(report, indent=4) + "\n")

    print(json.dumps(report, indent=4))
    print("Docker smoke test: PASSED")


if __name__ == "__main__":
    main()
