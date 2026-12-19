"""Unit and smoke tests for the neural network."""

import pytest
import torch
from torch import nn

from mlops.model import WineClassifier


@pytest.mark.parametrize("batch_size", [1, 4, 16, 32])
def test_output_shape(
    model: WineClassifier,
    batch_size: int,
) -> None:
    """Check output dimensions for different batches."""
    features = torch.randn(batch_size, 13)
    output = model(features)

    assert output.shape == (batch_size, 3)


def test_parameter_count(
    model: WineClassifier,
) -> None:
    """Verify the expected number of parameters."""
    count = sum(parameter.numel() for parameter in model.parameters())

    assert count == 547


def test_finite_output(
    model: WineClassifier,
) -> None:
    """Check that the model produces finite logits."""
    output = model(torch.randn(8, 13))

    assert torch.isfinite(output).all().item()


def test_backward_pass(
    model: WineClassifier,
) -> None:
    """Verify that gradients can be calculated."""
    features = torch.randn(4, 13)
    targets = torch.tensor([0, 1, 2, 0])

    criterion = nn.CrossEntropyLoss()
    loss = criterion(model(features), targets)

    loss.backward()

    for parameter in model.parameters():
        gradient = parameter.grad

        assert gradient is not None
        assert torch.isfinite(gradient).all().item()
