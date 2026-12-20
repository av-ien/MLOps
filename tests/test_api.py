"""Automated tests for the Wine Classification API."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import onnx
import pytest
from fastapi.testclient import TestClient
from onnx import TensorProto, helper, numpy_helper

from mlops.api import app


@pytest.fixture
def api_model_path(tmp_path: Path) -> Path:
    """Create a temporary ONNX model for API testing."""
    inputs = helper.make_tensor_value_info(
        "features",
        TensorProto.FLOAT,
        ["batch", 13],
    )

    outputs = helper.make_tensor_value_info(
        "probabilities",
        TensorProto.FLOAT,
        ["batch", 3],
    )

    weights = numpy_helper.from_array(
        np.full((13, 3), 0.1, dtype=np.float32),
        name="weights",
    )

    nodes = [
        helper.make_node(
            "MatMul",
            ["features", "weights"],
            ["logits"],
        ),
        helper.make_node(
            "Softmax",
            ["logits"],
            ["probabilities"],
            axis=1,
        ),
    ]

    graph = helper.make_graph(
        nodes,
        "api_test_classifier",
        [inputs],
        [outputs],
        initializer=[weights],
    )

    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 18)],
        ir_version=9,
    )

    onnx.checker.check_model(model)

    path = tmp_path / "test_api_model.onnx"

    onnx.save(model, str(path))

    return path


@pytest.fixture
def client(
    api_model_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[TestClient]:
    """Start an isolated API test client."""
    monkeypatch.setenv(
        "MODEL_PATH",
        str(api_model_path),
    )

    with TestClient(app) as test_client:
        yield test_client


def test_root(client: TestClient) -> None:
    """Check service metadata."""
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["version"] == "1.0.0"


def test_health(client: TestClient) -> None:
    """Check the health endpoint."""
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_model_info(client: TestClient) -> None:
    """Check model metadata."""
    response = client.get("/model/info")

    assert response.status_code == 200

    result = response.json()

    assert result["model"] == "WineClassifier"
    assert result["format"] == "ONNX"
    assert result["input_features"] == 13
    assert result["output_classes"] == 3
    assert result["dynamic_batch"] is True
    assert "CPUExecutionProvider" in result["providers"]


def test_single_prediction(
    client: TestClient,
) -> None:
    """Validate a single prediction response."""
    response = client.post(
        "/predict",
        json={"features": [1.0] * 13},
    )

    assert response.status_code == 200

    result = response.json()
    probabilities = result["probabilities"]

    assert result["predicted_class"] in [0, 1, 2]
    assert len(probabilities) == 3
    assert all(0 <= p <= 1 for p in probabilities)

    assert sum(probabilities) == pytest.approx(1.0, abs=1e-6)


def test_batch_prediction(
    client: TestClient,
) -> None:
    """Compare batch and individual predictions."""
    features = [
        [1.0] * 13,
        [2.0] * 13,
        [3.0] * 13,
    ]

    response = client.post(
        "/predict/batch",
        json={"features": features},
    )

    assert response.status_code == 200

    result = response.json()

    assert result["count"] == 3
    assert len(result["predictions"]) == 3

    for sample, prediction in zip(
        features,
        result["predictions"],
        strict=True,
    ):
        single = client.post(
            "/predict",
            json={"features": sample},
        )

        assert single.status_code == 200

        single_result = single.json()

        assert single_result["predicted_class"] == prediction["predicted_class"]

        assert np.allclose(
            single_result["probabilities"],
            prediction["probabilities"],
        )


@pytest.mark.parametrize(
    "features",
    [
        [1.0] * 12,
        [1.0] * 14,
        [],
        ["abc"] * 13,
        ["NaN"] * 13,
        [1e100] * 13,
    ],
)
def test_invalid_single_prediction(
    client: TestClient,
    features: list[float | str],
) -> None:
    """Reject invalid single prediction requests."""
    response = client.post(
        "/predict",
        json={"features": features},
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "features",
    [
        [],
        [[1.0] * 12],
        [[1.0] * 13] * 1025,
        [[1e100] * 13],
    ],
)
def test_invalid_batch_prediction(
    client: TestClient,
    features: list[list[float]],
) -> None:
    """Reject invalid batch requests."""
    response = client.post(
        "/predict/batch",
        json={"features": features},
    )

    assert response.status_code == 422
