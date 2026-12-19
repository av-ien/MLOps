"""Tests for parameterized DVC experiments."""

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml

from mlops import dvc_experiment


def test_parameterized_experiment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify parameter forwarding and metric reporting."""
    config_path = tmp_path / "params.yaml"
    report_path = tmp_path / "metrics.json"
    data_path = tmp_path / "wine.csv"

    config_path.write_text(
        yaml.safe_dump(
            {
                "experiment": {
                    "learning_rate": 0.001,
                    "epochs": 30,
                    "hidden_size": 32,
                    "batch_size": 16,
                }
            }
        )
    )

    set_tracking_uri = MagicMock()
    set_experiment = MagicMock()

    run_experiment = MagicMock(
        return_value={
            "accuracy": 1.0,
            "f1_macro": 1.0,
        }
    )

    monkeypatch.setenv(
        "MLFLOW_TRACKING_URI",
        "http://localhost:5001",
    )

    monkeypatch.setattr(
        dvc_experiment.mlflow,
        "set_tracking_uri",
        set_tracking_uri,
    )

    monkeypatch.setattr(
        dvc_experiment.mlflow,
        "set_experiment",
        set_experiment,
    )

    monkeypatch.setattr(
        dvc_experiment,
        "run_experiment",
        run_experiment,
    )

    metrics = dvc_experiment.run_parameterized_experiment(
        config_path=config_path,
        report_path=report_path,
        data_path=data_path,
    )

    set_tracking_uri.assert_called_once_with("http://localhost:5001")

    set_experiment.assert_called_once_with("Wine Classification - DVC")

    run_experiment.assert_called_once_with(
        run_name=("lr-0.001-epochs-30-hidden-32-batch-16"),
        learning_rate=0.001,
        epochs=30,
        hidden_size=32,
        batch_size=16,
        data_path=data_path,
    )

    assert metrics == {
        "val_accuracy": 1.0,
        "val_f1_macro": 1.0,
    }

    assert report_path.exists()
    assert json.loads(report_path.read_text()) == metrics
