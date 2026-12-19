"""Run a parameterized experiment with DVC and MLflow."""

import json
import os
from pathlib import Path

import mlflow

from mlops.experiment_config import load_experiment_config
from mlops.experiments import run_experiment


def run_parameterized_experiment(
    config_path: str | Path = "params.yaml",
    report_path: str | Path = "reports/dvc_experiment.json",
    data_path: str | Path = "data/raw/wine.csv",
) -> dict[str, float]:
    """Run an experiment and save DVC metrics."""
    config = load_experiment_config(config_path)

    tracking_uri = os.environ.get(
        "MLFLOW_TRACKING_URI",
        "http://127.0.0.1:5001",
    )

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("Wine Classification - DVC")

    run_name = (
        f"lr-{config.learning_rate}"
        f"-epochs-{config.epochs}"
        f"-hidden-{config.hidden_size}"
        f"-batch-{config.batch_size}"
    )

    metrics = run_experiment(
        run_name=run_name,
        learning_rate=config.learning_rate,
        epochs=config.epochs,
        hidden_size=config.hidden_size,
        batch_size=config.batch_size,
        data_path=data_path,
    )

    results = {
        "val_accuracy": metrics["accuracy"],
        "val_f1_macro": metrics["f1_macro"],
    }

    output_path = Path(report_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(json.dumps(results, indent=4) + "\n")

    print(json.dumps(results, indent=4))

    return results


if __name__ == "__main__":
    run_parameterized_experiment()
