"""Tests for MLflow experiment tracking."""

from pathlib import Path
from unittest.mock import MagicMock

import mlflow
import numpy as np
import pytest
import torch

from mlops.download_data import download_data
from mlops.experiments import (
    prepare_experiment_data,
    run_experiment,
)


@pytest.fixture
def raw_wine_csv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    """Create an isolated Wine dataset."""
    monkeypatch.chdir(tmp_path)

    download_data()

    return tmp_path / "data/raw/wine.csv"


def test_experiment_split(
    raw_wine_csv: Path,
) -> None:
    """Verify training and validation dataset dimensions."""
    train, val, scaler = prepare_experiment_data(raw_wine_csv)

    X_train, y_train = train.tensors
    X_val, y_val = val.tensors

    assert X_train.shape == (113, 13)
    assert X_val.shape == (29, 13)

    assert y_train.shape == (113,)
    assert y_val.shape == (29,)

    assert X_train.dtype == torch.float32
    assert y_train.dtype == torch.long

    assert set(y_train.tolist()) == {0, 1, 2}
    assert set(y_val.tolist()) == {0, 1, 2}

    assert scaler.n_samples_seen_ == 113


def test_experiment_standardization(
    raw_wine_csv: Path,
) -> None:
    """Verify training feature standardization."""
    train, _, _ = prepare_experiment_data(raw_wine_csv)

    features, _ = train.tensors

    assert np.allclose(
        features.numpy().mean(axis=0),
        0.0,
        atol=1e-6,
    )

    assert np.allclose(
        features.numpy().std(axis=0),
        1.0,
        atol=1e-6,
    )


def test_reproducible_experiment_split(
    raw_wine_csv: Path,
) -> None:
    """Verify that repeated splitting gives identical data."""
    train_a, val_a, _ = prepare_experiment_data(raw_wine_csv)

    train_b, val_b, _ = prepare_experiment_data(raw_wine_csv)

    assert torch.equal(train_a.tensors[0], train_b.tensors[0])
    assert torch.equal(train_a.tensors[1], train_b.tensors[1])
    assert torch.equal(val_a.tensors[0], val_b.tensors[0])
    assert torch.equal(val_a.tensors[1], val_b.tensors[1])


def test_run_experiment(
    raw_wine_csv: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify training and MLflow logging without a server."""
    start_run = MagicMock()
    log_params = MagicMock()
    log_metric = MagicMock()
    log_metrics = MagicMock()
    log_artifact = MagicMock()
    set_tags = MagicMock()

    monkeypatch.setattr(mlflow, "start_run", start_run)
    monkeypatch.setattr(mlflow, "log_params", log_params)
    monkeypatch.setattr(mlflow, "log_metric", log_metric)
    monkeypatch.setattr(mlflow, "log_metrics", log_metrics)
    monkeypatch.setattr(mlflow, "log_artifact", log_artifact)
    monkeypatch.setattr(mlflow, "set_tags", set_tags)

    metrics = run_experiment(
        run_name="test-run",
        learning_rate=0.01,
        epochs=2,
        hidden_size=32,
        data_path=raw_wine_csv,
    )

    start_run.assert_called_once_with(run_name="test-run")

    log_params.assert_called_once()
    log_metrics.assert_called_once()
    set_tags.assert_called_once()

    assert log_metric.call_count == 2
    assert log_artifact.call_count == 2

    assert set(metrics) == {"accuracy", "f1_macro"}
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["f1_macro"] <= 1.0

    logged_params = log_params.call_args.args[0]

    assert logged_params["epochs"] == 2
    assert logged_params["learning_rate"] == 0.01
    assert logged_params["hidden_size"] == 32

    logged_metrics = log_metrics.call_args.args[0]

    assert logged_metrics["val_accuracy"] == metrics["accuracy"]
    assert logged_metrics["val_f1_macro"] == metrics["f1_macro"]
