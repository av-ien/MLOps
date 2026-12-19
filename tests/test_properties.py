"""Property-based tests using Hypothesis."""

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mlops.metrics import calculate_metrics
from mlops.validation import validate_features


@given(
    labels=st.lists(
        st.integers(min_value=0, max_value=2),
        min_size=1,
        max_size=100,
    )
)
@settings(max_examples=50)
def test_perfect_predictions_property(
    labels: list[int],
) -> None:
    """Identical predictions must always be perfect."""
    metrics = calculate_metrics(labels, labels)

    assert metrics["accuracy"] == 1.0
    assert metrics["f1_macro"] == pytest.approx(1.0)


@given(
    pairs=st.lists(
        st.tuples(
            st.integers(min_value=0, max_value=2),
            st.integers(min_value=0, max_value=2),
        ),
        min_size=1,
        max_size=100,
    )
)
@settings(max_examples=50)
def test_metrics_range(
    pairs: list[tuple[int, int]],
) -> None:
    """Classification metrics must stay between zero and one."""
    y_true = [pair[0] for pair in pairs]
    y_pred = [pair[1] for pair in pairs]

    metrics = calculate_metrics(y_true, y_pred)

    for value in metrics.values():
        assert 0.0 <= value <= 1.0


@given(
    features=st.lists(
        st.floats(
            allow_nan=False,
            allow_infinity=False,
            width=32,
        ),
        min_size=13,
        max_size=13,
    )
)
@settings(max_examples=50)
def test_valid_features_property(
    features: list[float],
) -> None:
    """Any vector of 13 finite values must be accepted."""
    assert validate_features(features) is None
