"""Neural network for wine classification."""

import torch
from torch import nn

from mlops.config import DEFAULT_CONFIG


class WineClassifier(nn.Module):
    """Simple multilayer perceptron."""

    def __init__(
        self,
        input_size: int = DEFAULT_CONFIG.input_size,
        hidden_size: int = DEFAULT_CONFIG.hidden_size,
        num_classes: int = DEFAULT_CONFIG.num_classes,
    ) -> None:
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return classification logits."""
        return self.network(x)
