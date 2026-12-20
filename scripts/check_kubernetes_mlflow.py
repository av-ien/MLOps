"""Verify MLflow tracking inside Kubernetes."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import mlflow
from mlflow.tracking import MlflowClient


def main() -> None:
    """Create and verify a tracking experiment."""
    tracking_uri = "http://127.0.0.1:5003"

    mlflow.set_tracking_uri(tracking_uri)

    experiment = mlflow.set_experiment("Wine Classification - Kubernetes")

    run_name = f"kubernetes-test-{uuid4().hex[:8]}"

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_param("environment", "kubernetes")
        mlflow.log_param("cluster", "mlops-lite")
        mlflow.log_param("homework", "HW11")

        mlflow.log_metric("integration_test", 1.0)

        mlflow.log_text(
            "Kubernetes MLflow tracking test",
            "verification.txt",
        )

        run_id = run.info.run_id

    client = MlflowClient()
    saved_run = client.get_run(run_id)

    with TemporaryDirectory() as temp_dir:
        artifact_path = client.download_artifacts(
            run_id,
            "verification.txt",
            temp_dir,
        )

        artifact_verified = (
            Path(artifact_path).read_text() == "Kubernetes MLflow tracking test"
        )

    report = {
        "cluster": "mlops-lite",
        "experiment_id": experiment.experiment_id,
        "run_id": run_id,
        "run_status": saved_run.info.status,
        "parameters_verified": (saved_run.data.params["cluster"] == "mlops-lite"),
        "metrics_verified": (saved_run.data.metrics["integration_test"] == 1.0),
        "artifact_verified": artifact_verified,
    }

    assert report["run_status"] == "FINISHED"
    assert report["parameters_verified"]
    assert report["metrics_verified"]
    assert report["artifact_verified"]

    Path("reports/kubernetes_mlflow_tracking.json").write_text(
        json.dumps(report, indent=4) + "\n"
    )

    print(json.dumps(report, indent=4))


if __name__ == "__main__":
    main()
