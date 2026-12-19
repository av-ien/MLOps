"""Input validation for wine classification."""

import math

from mlops.config import DEFAULT_CONFIG


def validate_features(features: list[float]) -> None:
    """Validate the number and values of input features."""
    if len(features) != DEFAULT_CONFIG.input_size:
        raise ValueError(f"Expected {DEFAULT_CONFIG.input_size} input features")

    if not all(math.isfinite(value) for value in features):
        raise ValueError("Input features must be finite")
