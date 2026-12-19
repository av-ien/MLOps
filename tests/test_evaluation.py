"""Tests for model evaluation using monkeypatch."""

import json
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

from mlops import evaluate_torch
from mlops.model import WineClassifier


def test_evaluation_report(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    sample_csv: Path,
    model: WineClassifier,
) -> None:
    """Verify report generation with controlled predictions."""
    model_path = tmp_path / "model.pt"
    report_path = tmp_path / "metrics.json"

    torch.save(model.state_dict(), model_path)

    def fake_predict(
        model: WineClassifier,
        loader: DataLoader,
    ) -> tuple[list[int], list[int]]:
        return [0, 1, 2], [0, 1, 2]

    monkeypatch.setattr(
        evaluate_torch,
        "predict",
        fake_predict,
    )

    metrics = evaluate_torch.evaluate_torch_model(
        test_path=sample_csv,
        model_path=model_path,
        metrics_path=report_path,
    )

    assert report_path.exists()
    assert metrics["accuracy"] == 1.0
    assert metrics["f1_macro"] == 1.0
    assert json.loads(report_path.read_text()) == metrics
