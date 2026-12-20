"""Device selection for PyTorch training."""

import torch


def resolve_device(
    requested: str = "auto",
) -> torch.device:
    """Select an available computation device."""
    requested = requested.lower().strip()

    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")

        if torch.backends.mps.is_available():
            return torch.device("mps")

        return torch.device("cpu")

    if requested == "cpu":
        return torch.device("cpu")

    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")

        return torch.device("cuda")

    if requested == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is not available")

        return torch.device("mps")

    raise ValueError(f"Unsupported device: {requested}")
