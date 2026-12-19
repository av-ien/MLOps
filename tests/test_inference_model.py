"""Tests for the model with embedded preprocessing."""

import pytest
import torch

from mlops.inference_model import WineInferenceModel
from mlops.model import WineClassifier


@pytest.fixture
def inference_model() -> WineInferenceModel:
    """Create a reproducible inference model."""
    torch.manual_seed(42)

    model = WineInferenceModel(
        classifier=WineClassifier(),
        mean=torch.arange(13, dtype=torch.float32),
        scale=torch.full((13,), 2.0),
    )

    model.eval()

    return model


@pytest.mark.parametrize("batch_size", [1, 4, 16])
def test_inference_shape(
    inference_model: WineInferenceModel,
    batch_size: int,
) -> None:
    """Check dynamic batch dimensions."""
    features = torch.randn(batch_size, 13)

    with torch.inference_mode():
        output = inference_model(features)

    assert output.shape == (batch_size, 3)


def test_probability_distribution(
    inference_model: WineInferenceModel,
) -> None:
    """Verify valid class probabilities."""
    with torch.inference_mode():
        output = inference_model(torch.randn(5, 13))

    assert torch.isfinite(output).all().item()
    assert (output >= 0).all().item()
    assert (output <= 1).all().item()

    assert torch.allclose(
        output.sum(dim=1),
        torch.ones(5),
    )


def test_embedded_preprocessing(
    inference_model: WineInferenceModel,
) -> None:
    """Compare embedded and manual preprocessing."""
    features = torch.randn(4, 13)

    standardized = (
        features - inference_model.feature_mean
    ) / inference_model.feature_scale

    with torch.inference_mode():
        expected = torch.softmax(
            inference_model.classifier(standardized),
            dim=1,
        )

        actual = inference_model(features)

    assert torch.allclose(actual, expected)


def test_registered_buffers(
    inference_model: WineInferenceModel,
) -> None:
    """Verify that preprocessing parameters are buffers."""
    state = inference_model.state_dict()

    assert "feature_mean" in state
    assert "feature_scale" in state

    parameters = dict(inference_model.named_parameters())

    assert "feature_mean" not in parameters
    assert "feature_scale" not in parameters
