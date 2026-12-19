"""Tests for datasets and data loaders."""

from pathlib import Path

import pytest
import torch
from torch.utils.data import TensorDataset

from mlops.dataset import (
    create_dataloader,
    load_tensor_dataset,
)


def test_load_tensor_dataset(
    sample_csv: Path,
) -> None:
    """Check CSV loading and tensor types."""
    dataset = load_tensor_dataset(sample_csv)
    features, targets = dataset.tensors

    assert len(dataset) == 12
    assert features.shape == (12, 13)
    assert targets.shape == (12,)
    assert features.dtype == torch.float32
    assert targets.dtype == torch.long


@pytest.mark.parametrize(
    ("batch_size", "expected_batches"),
    [(1, 12), (4, 3), (5, 3), (16, 1)],
)
def test_batch_count(
    sample_dataset: TensorDataset,
    batch_size: int,
    expected_batches: int,
) -> None:
    """Check batch count for different batch sizes."""
    loader = create_dataloader(
        sample_dataset,
        batch_size=batch_size,
    )

    assert len(loader) == expected_batches


def test_no_samples_lost(
    sample_dataset: TensorDataset,
) -> None:
    """Verify that all samples are processed."""
    loader = create_dataloader(
        sample_dataset,
        batch_size=5,
    )

    total = sum(len(targets) for _, targets in loader)

    assert total == len(sample_dataset)


def test_reproducible_shuffle(
    sample_dataset: TensorDataset,
) -> None:
    """Verify deterministic shuffling."""
    first_loader = create_dataloader(
        sample_dataset,
        batch_size=4,
        shuffle=True,
    )

    second_loader = create_dataloader(
        sample_dataset,
        batch_size=4,
        shuffle=True,
    )

    first = torch.cat([features for features, _ in first_loader])

    second = torch.cat([features for features, _ in second_loader])

    assert torch.equal(first, second)
