"""Tests for ONNX Runtime inference."""

from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from mlops.onnx_inference import ONNXPredictor


@pytest.fixture
def onnx_path(tmp_path: Path) -> Path:
    """Create a small ONNX classifier for testing."""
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
        "test_classifier",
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

    path = tmp_path / "test_model.onnx"

    onnx.save(model, str(path))

    return path


@pytest.fixture
def predictor(onnx_path: Path) -> ONNXPredictor:
    """Create a predictor using a temporary model."""
    return ONNXPredictor(onnx_path)


@pytest.mark.parametrize("batch_size", [1, 3, 16, 178])
def test_batch_prediction(
    predictor: ONNXPredictor,
    batch_size: int,
) -> None:
    """Verify dynamic batch support."""
    features = [[1.0] * 13 for _ in range(batch_size)]

    probabilities = predictor.predict_proba(features)

    assert probabilities.shape == (batch_size, 3)
    assert probabilities.dtype == np.float32
    assert np.isfinite(probabilities).all()

    assert np.allclose(
        probabilities.sum(axis=1),
        1.0,
    )


def test_predict_classes(
    predictor: ONNXPredictor,
) -> None:
    """Verify predicted class labels."""
    predictions = predictor.predict([[1.0] * 13, [2.0] * 13])

    assert len(predictions) == 2
    assert set(predictions).issubset({0, 1, 2})


def test_empty_batch(
    predictor: ONNXPredictor,
) -> None:
    """Reject an empty input batch."""
    with pytest.raises(ValueError):
        predictor.predict_proba([])


@pytest.mark.parametrize("size", [12, 14])
def test_invalid_feature_count(
    predictor: ONNXPredictor,
    size: int,
) -> None:
    """Reject invalid feature dimensions."""
    with pytest.raises(ValueError):
        predictor.predict_proba([[1.0] * size])


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_non_finite_input(
    predictor: ONNXPredictor,
    value: float,
) -> None:
    """Reject non-finite features."""
    features = [1.0] * 13
    features[0] = value

    with pytest.raises(ValueError):
        predictor.predict_proba([features])


def test_float32_overflow(
    predictor: ONNXPredictor,
) -> None:
    """Reject values outside the float32 range."""
    with np.errstate(over="ignore"):
        with pytest.raises(
            ValueError,
            match="float32",
        ):
            predictor.predict_proba([[1e100] * 13])
