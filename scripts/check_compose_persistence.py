"""Verify persistence of Docker MLflow data."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
from mlflow.tracking import MlflowClient


def main() -> None:
    """Record or verify persisted MLflow artifacts."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "mode",
        choices=["before", "after"],
    )

    args = parser.parse_args()

    source = json.loads(Path("reports/compose_experiment.json").read_text())

    mlflow.set_tracking_uri(source["tracking_uri"])

    client = MlflowClient()

    run_id = source["run_id"]

    run = client.get_run(run_id)

    assert run.info.status == "FINISHED"

    checksums = {}

    artifacts = [
        "model/model.pt",
        "preprocessing/scaler.joblib",
    ]

    with TemporaryDirectory() as temp_dir:
        for artifact in artifacts:
            path = mlflow.artifacts.download_artifacts(
                artifact_uri=f"runs:/{run_id}/{artifact}",
                dst_path=temp_dir,
            )

            checksums[artifact] = hashlib.sha256(Path(path).read_bytes()).hexdigest()

    current = {
        "run_id": run_id,
        "status": run.info.status,
        "params": dict(run.data.params),
        "metrics": dict(run.data.metrics),
        "artifact_checksums": checksums,
    }

    path = Path("reports/compose_persistence.json")

    if args.mode == "before":
        report = {"before": current}

    else:
        report = json.loads(path.read_text())
        previous = report["before"]

        report["after"] = current

        report["same_run"] = previous["run_id"] == current["run_id"]

        report["same_parameters"] = previous["params"] == current["params"]

        report["same_metrics"] = previous["metrics"] == current["metrics"]

        report["same_artifacts"] = (
            previous["artifact_checksums"] == current["artifact_checksums"]
        )

        report["persistence_verified"] = all(
            [
                report["same_run"],
                report["same_parameters"],
                report["same_metrics"],
                report["same_artifacts"],
            ]
        )

        assert report["persistence_verified"]

    path.write_text(json.dumps(report, indent=4) + "\n")

    print(json.dumps(report, indent=4))


if __name__ == "__main__":
    main()
