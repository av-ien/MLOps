"""Integration tests for model training."""

import math

import torch
from torch import nn
from torch.utils.data import TensorDataset

from mlops.dataset import create_dataloader
from mlops.evaluate_torch import predict
from mlops.model import WineClassifier
from mlops.train_torch import train_epoch


def test_training_updates_weights(
    model: WineClassifier,
    sample_dataset: TensorDataset,
) -> None:
    """Verify that training changes model parameters."""
    loader = create_dataloader(
        sample_dataset,
        batch_size=4,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.01,
    )

    criterion = nn.CrossEntropyLoss()

    before = [parameter.detach().clone() for parameter in model.parameters()]

    loss = train_epoch(
        model,
        loader,
        optimizer,
        criterion,
    )

    after = list(model.parameters())

    assert math.isfinite(loss)
    assert loss >= 0.0

    assert any(
        not torch.equal(old, new) for old, new in zip(before, after, strict=True)
    )


def test_prediction(
    model: WineClassifier,
    sample_dataset: TensorDataset,
) -> None:
    """Verify the prediction pipeline."""
    loader = create_dataloader(
        sample_dataset,
        batch_size=4,
    )

    y_true, y_pred = predict(model, loader)

    assert len(y_true) == len(sample_dataset)
    assert len(y_pred) == len(sample_dataset)
    assert set(y_pred).issubset({0, 1, 2})
    assert not model.training
