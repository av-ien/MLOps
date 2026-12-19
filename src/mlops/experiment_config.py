"""Configuration for parameterized experiments."""

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class ExperimentConfig:
    """Hyperparameters for an experiment."""

    learning_rate: float
    epochs: int
    hidden_size: int
    batch_size: int


def load_experiment_config(
    path: str | Path = "params.yaml",
) -> ExperimentConfig:
    """Load experiment parameters from YAML."""
    with Path(path).open() as file:
        data = yaml.safe_load(file)

    config = ExperimentConfig(**data["experiment"])

    if config.learning_rate <= 0:
        raise ValueError("Learning rate must be positive")

    if config.epochs <= 0:
        raise ValueError("Epochs must be positive")

    if config.hidden_size <= 0:
        raise ValueError("Hidden size must be positive")

    if config.batch_size <= 0:
        raise ValueError("Batch size must be positive")

    return config
