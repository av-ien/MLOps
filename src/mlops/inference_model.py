"""Neural network with integrated preprocessing."""

import torch
from torch import nn

from mlops.model import WineClassifier


class WineInferenceModel(nn.Module):
    """Standardize raw features and predict probabilities."""

    feature_mean: torch.Tensor
    feature_scale: torch.Tensor

    def __init__(
        self,
        classifier: WineClassifier,
        mean: torch.Tensor,
        scale: torch.Tensor,
    ) -> None:
        super().__init__()

        self.classifier = classifier

        self.register_buffer(
            "feature_mean",
            mean.clone().detach(),
        )

        self.register_buffer(
            "feature_scale",
            scale.clone().detach(),
        )

    def forward(
        self,
        features: torch.Tensor,
    ) -> torch.Tensor:
        """Return probabilities for the three wine classes."""
        standardized = (features - self.feature_mean) / self.feature_scale

        logits = self.classifier(standardized)

        return torch.softmax(logits, dim=1)
