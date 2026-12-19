"""PyTorch datasets and data loaders."""

from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from mlops.config import DEFAULT_CONFIG


def load_tensor_dataset(
    path: str | Path,
) -> TensorDataset:
    """Load processed CSV data as tensors."""
    data = pd.read_csv(path)

    features = torch.tensor(
        data.drop(columns=["target"]).to_numpy(),
        dtype=torch.float32,
    )

    targets = torch.tensor(
        data["target"].to_numpy(),
        dtype=torch.long,
    )

    return TensorDataset(features, targets)


def create_dataloader(
    dataset: TensorDataset,
    batch_size: int = DEFAULT_CONFIG.batch_size,
    shuffle: bool = False,
) -> DataLoader:
    """Create a reproducible data loader."""
    generator = torch.Generator()
    generator.manual_seed(DEFAULT_CONFIG.random_state)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
    )
