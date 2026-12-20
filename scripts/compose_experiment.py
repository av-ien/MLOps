"""Run an experiment against containerized MLflow."""

import json
import os
from pathlib import Path
from uuid import uuid4

import mlflow
from mlflow.tracking import MlflowClient

from mlops.experiment_config import load_experiment_config
from mlops.experiments import run_experiment


def main() -> None:
    """Train a model and store results in Docker MLflow."""
    tracking_uri = os.environ.get(
        "COMPOSE_MLFLOW_URI",
        "http://127.0.0.1:5002",
    )

    mlflow.set_tracking_uri(tracking_uri)

    experiment = mlflow.set_experiment("Wine Classification - Docker Compose")

    config = load_experiment_config()

    run_name = f"compose-training-{uuid4().hex[:8]}"

    metrics = run_experiment(
        run_name=run_name,
        learning_rate=config.learning_rate,
        epochs=config.epochs,
        hidden_size=config.hidden_size,
        batch_size=config.batch_size,
    )

    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=f"tags.mlflow.runName = '{run_name}'",
    )

    assert len(runs) == 1

    run_id = str(runs.iloc[0]["run_id"])

    client = MlflowClient()
    client.set_tag(run_id, "homework", "HW09")
    client.set_tag(run_id, "deployment", "docker-compose")

    report = {
        "tracking_uri": tracking_uri,
        "experiment_id": experiment.experiment_id,
        "run_id": run_id,
        "run_name": run_name,
        "learning_rate": config.learning_rate,
        "epochs": config.epochs,
        "hidden_size": config.hidden_size,
        "batch_size": config.batch_size,
        "val_accuracy": metrics["accuracy"],
        "val_f1_macro": metrics["f1_macro"],
    }

    path = Path("reports/compose_experiment.json")
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(json.dumps(report, indent=4) + "\n")

    print(json.dumps(report, indent=4))


if __name__ == "__main__":
    main()
