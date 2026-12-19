"""Tests for experiment configuration."""

from pathlib import Path

import pytest
import yaml

from mlops.experiment_config import load_experiment_config


@pytest.fixture
def config_path(tmp_path: Path) -> Path:
    """Create a valid experiment configuration."""
    path = tmp_path / "params.yaml"

    path.write_text(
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

    return path


def test_load_config(config_path: Path) -> None:
    """Verify correct parameter loading."""
    config = load_experiment_config(config_path)

    assert config.learning_rate == 0.001
    assert config.epochs == 30
    assert config.hidden_size == 32
    assert config.batch_size == 16


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("learning_rate", 0),
        ("learning_rate", -0.01),
        ("epochs", 0),
        ("epochs", -10),
        ("hidden_size", 0),
        ("hidden_size", -32),
        ("batch_size", 0),
        ("batch_size", -16),
    ],
)
def test_invalid_config(
    config_path: Path,
    parameter: str,
    value: int | float,
) -> None:
    """Reject non-positive hyperparameters."""
    data = yaml.safe_load(config_path.read_text())

    data["experiment"][parameter] = value

    config_path.write_text(yaml.safe_dump(data))

    with pytest.raises(ValueError):
        load_experiment_config(config_path)


def test_missing_config(tmp_path: Path) -> None:
    """Reject a missing configuration file."""
    with pytest.raises(FileNotFoundError):
        load_experiment_config(tmp_path / "missing.yaml")
