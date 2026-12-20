"""Tests for computation device selection."""

import pytest
import torch

from mlops.device import resolve_device


@pytest.mark.parametrize(
    "requested",
    ["cpu", "CPU", " cpu "],
)
def test_cpu_device(requested: str) -> None:
    assert resolve_device(requested).type == "cpu"


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    [
        (True, True, "cuda"),
        (True, False, "cuda"),
        (False, True, "mps"),
        (False, False, "cpu"),
    ],
)
def test_auto_device(
    monkeypatch: pytest.MonkeyPatch,
    cuda: bool,
    mps: bool,
    expected: str,
) -> None:
    monkeypatch.setattr(
        torch.cuda,
        "is_available",
        lambda: cuda,
    )

    monkeypatch.setattr(
        torch.backends.mps,
        "is_available",
        lambda: mps,
    )

    assert resolve_device("auto").type == expected


def test_cuda_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        torch.cuda,
        "is_available",
        lambda: True,
    )

    assert resolve_device("cuda").type == "cuda"


def test_cuda_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        torch.cuda,
        "is_available",
        lambda: False,
    )

    with pytest.raises(RuntimeError, match="CUDA"):
        resolve_device("cuda")


def test_mps_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        torch.backends.mps,
        "is_available",
        lambda: True,
    )

    assert resolve_device("mps").type == "mps"


def test_mps_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        torch.backends.mps,
        "is_available",
        lambda: False,
    )

    with pytest.raises(RuntimeError, match="MPS"):
        resolve_device("mps")


def test_invalid_device() -> None:
    with pytest.raises(ValueError):
        resolve_device("unknown")
