"""Unit tests for classification metrics."""

import pytest

from mlops.metrics import calculate_metrics


def test_perfect_predictions() -> None:
    """Perfect predictions must produce maximum scores."""
    metrics = calculate_metrics(
        [0, 1, 2],
        [0, 1, 2],
    )

    assert metrics["accuracy"] == 1.0
    assert metrics["f1_macro"] == 1.0


def test_incorrect_predictions() -> None:
    """Completely incorrect predictions give zero scores."""
    metrics = calculate_metrics(
        [0, 1, 2],
        [1, 2, 0],
    )

    assert metrics["accuracy"] == 0.0
    assert metrics["f1_macro"] == 0.0


def test_known_metrics() -> None:
    """Verify metrics against known reference values."""
    metrics = calculate_metrics(
        [0, 1, 2, 0, 1, 2],
        [0, 1, 2, 0, 2, 2],
    )

    assert metrics["accuracy"] == pytest.approx(5 / 6)
    assert metrics["f1_macro"] == pytest.approx(0.8222222222222223)


def test_different_lengths() -> None:
    """Reject arrays of different lengths."""
    with pytest.raises(ValueError):
        calculate_metrics([0, 1, 2], [0, 1])
