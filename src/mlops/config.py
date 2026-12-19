"""Configuration for wine classification."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingConfig:
    """Default training configuration."""

    random_state: int = 42
    test_size: float = 0.2
    learning_rate: float = 0.01
<<<<<<< HEAD
    epochs: int = 75
=======
    epochs: int = 100
>>>>>>> feature/epochs-100
    batch_size: int = 16
    hidden_size: int = 32
    input_size: int = 13
    num_classes: int = 3


DEFAULT_CONFIG = TrainingConfig()
