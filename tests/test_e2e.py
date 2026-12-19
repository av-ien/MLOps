"""End-to-end test for the PyTorch pipeline."""

import json
from pathlib import Path

from mlops.evaluate_torch import evaluate_torch_model
from mlops.train_torch import train_torch_model


def test_complete_torch_pipeline(
    tmp_path: Path,
    sample_csv: Path,
) -> None:
    """Train, save, load and evaluate a model."""
    model_path = tmp_path / "classifier.pt"
    metrics_path = tmp_path / "metrics.json"

    train_torch_model(
        train_path=sample_csv,
        model_path=model_path,
        epochs=2,
    )

    assert model_path.exists()
    assert model_path.stat().st_size > 0

    metrics = evaluate_torch_model(
        test_path=sample_csv,
        model_path=model_path,
        metrics_path=metrics_path,
    )

    assert metrics_path.exists()

    assert set(metrics) == {"accuracy", "f1_macro"}
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["f1_macro"] <= 1.0

    assert json.loads(metrics_path.read_text()) == metrics
