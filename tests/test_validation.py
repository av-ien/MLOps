"""Unit tests for input validation."""

import pytest

from mlops.validation import validate_features


def test_valid_features() -> None:
    """Accept an input containing 13 features."""
    features = [1.0] * 13

    assert validate_features(features) is None


def test_invalid_feature_count() -> None:
    """Reject an input with an invalid feature count."""
    features = [1.0] * 12

    with pytest.raises(ValueError):
        validate_features(features)


@pytest.mark.parametrize(
    "invalid_value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_non_finite_features(
    invalid_value: float,
) -> None:
    """Reject NaN and infinite input values."""
    features = [1.0] * 13
    features[0] = invalid_value

    with pytest.raises(ValueError):
        validate_features(features)
