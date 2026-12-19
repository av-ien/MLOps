"""Shared fixtures for ML tests."""

from pathlib import Path

import pandas as pd
import pytest
import torch
from torch.utils.data import TensorDataset

from mlops.model import WineClassifier


@pytest.fixture
def model() -> WineClassifier:
    """Create a reproducible neural network."""
    torch.manual_seed(42)
    return WineClassifier()


@pytest.fixture
def sample_dataset() -> TensorDataset:
    """Create a small synthetic dataset."""
    generator = torch.Generator().manual_seed(42)

    features = torch.randn(12, 13, generator=generator)

    targets = torch.tensor([0, 1, 2] * 4)

    return TensorDataset(features, targets)


@pytest.fixture
def sample_csv(
    tmp_path: Path,
    sample_dataset: TensorDataset,
) -> Path:
    """Create a temporary CSV dataset."""
    features, targets = sample_dataset.tensors

    frame = pd.DataFrame(
        features.numpy(),
        columns=[f"feature_{i}" for i in range(13)],
    )

    frame["target"] = targets.numpy()

    path = tmp_path / "sample.csv"
    frame.to_csv(path, index=False)

    return path
