"""Tests for the baseline classification pipeline."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mlops import main
from mlops.download_data import download_data
from mlops.evaluate import evaluate_model
from mlops.prepare import prepare_data
from mlops.train import train_model


@pytest.fixture
def prepared_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    """Prepare an isolated workspace with Wine data."""
    monkeypatch.chdir(tmp_path)

    download_data()
    prepare_data()

    return tmp_path


def test_dataset_description(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify the dataset description."""
    main()

    output = capsys.readouterr().out

    assert "Number of samples: 178" in output
    assert "Number of features: 13" in output
    assert "Number of classes: 3" in output
    assert "Missing values: 0" in output


def test_download_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify the original dataset export."""
    monkeypatch.chdir(tmp_path)

    download_data()

    path = tmp_path / "data/raw/wine.csv"

    assert path.exists()

    data = pd.read_csv(path)

    assert data.shape == (178, 14)
    assert data.isna().sum().sum() == 0
    assert set(data["target"]) == {0, 1, 2}


def test_prepared_data(
    prepared_workspace: Path,
) -> None:
    """Verify the train and test split."""
    folder = prepared_workspace / "data/processed"

    train = pd.read_csv(folder / "train.csv")
    test = pd.read_csv(folder / "test.csv")

    assert train.shape == (142, 14)
    assert test.shape == (36, 14)
    assert set(train["target"]) == {0, 1, 2}
    assert set(test["target"]) == {0, 1, 2}
    assert (folder / "scaler.joblib").exists()


def test_standardization(
    prepared_workspace: Path,
) -> None:
    """Verify standardized training features."""
    path = prepared_workspace / "data/processed/train.csv"

    train = pd.read_csv(path)
    features = train.drop(columns=["target"])

    assert np.allclose(
        features.mean().to_numpy(),
        0.0,
        atol=1e-7,
    )

    assert np.allclose(
        features.std(ddof=0).to_numpy(),
        1.0,
        atol=1e-7,
    )


def test_baseline_pipeline(
    prepared_workspace: Path,
) -> None:
    """Train and evaluate the baseline model."""
    train_model()

    model_path = prepared_workspace / "models/model.joblib"

    assert model_path.exists()
    assert model_path.stat().st_size > 0

    evaluate_model()

    report_path = prepared_workspace / "reports/metrics.json"

    assert report_path.exists()

    metrics = json.loads(report_path.read_text())

    assert set(metrics) == {"accuracy", "f1_macro"}
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["f1_macro"] <= 1.0
