"""Verify MLflow persistent storage after Pod recreation."""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from mlflow.tracking import MlflowClient


def kubectl_json(*args: str) -> dict[str, Any]:
    """Read Kubernetes resource information."""
    output = subprocess.check_output(
        [
            "kubectl",
            "--context",
            "kind-mlops-lite",
            *args,
            "-o",
            "json",
        ],
        text=True,
    )

    return json.loads(output)


def main() -> None:
    """Verify data persistence after MLflow Pod recreation."""
    reports = Path("reports")

    before = json.loads((reports / "kubernetes_persistence_before.json").read_text())

    new_run = json.loads((reports / "kubernetes_persistence_run.json").read_text())

    pods = kubectl_json("get", "pods", "-n", "stage", "-l", "app=mlflow")

    assert len(pods["items"]) == 1

    pod = pods["items"][0]

    pvc = kubectl_json("get", "pvc", "mlflow-data", "-n", "stage")

    assert pod["metadata"]["uid"] != before["pod_uid"]
    assert pvc["metadata"]["uid"] == before["pvc_uid"]
    assert pvc["spec"]["volumeName"] == before["pv_name"]
    assert pvc["status"]["phase"] == "Bound"

    volumes = pod["spec"]["volumes"]

    assert any(
        volume.get("persistentVolumeClaim", {}).get("claimName") == "mlflow-data"
        for volume in volumes
    )

    client = MlflowClient(tracking_uri="http://127.0.0.1:5003")

    old_run_id = "fa56e8e5fd574d2ca8c7df2cba409802"
    new_run_id = new_run["run_id"]

    hw11 = client.get_run(old_run_id)
    hw12 = client.get_run(new_run_id)

    assert hw11.info.status == "FINISHED"
    assert hw12.info.status == "FINISHED"

    assert hw11.data.params["homework"] == "HW11"
    assert hw12.data.params == new_run["parameters"]

    assert hw11.data.metrics["integration_test"] == 1.0
    assert hw12.data.metrics == new_run["metrics"]

    with TemporaryDirectory() as directory:
        old_artifact = client.download_artifacts(
            old_run_id,
            "verification.txt",
            directory,
        )

        new_artifact = client.download_artifacts(
            new_run_id,
            "persistence.txt",
            directory,
        )

        assert Path(old_artifact).read_text() == ("Kubernetes MLflow tracking test")

        assert Path(new_artifact).read_text() == (
            "HW12 persistent storage verification"
        )

    ready = all(item["ready"] for item in pod["status"]["containerStatuses"])

    assert ready

    report = {
        "cluster": "mlops-lite",
        "old_pod": before["pod_name"],
        "new_pod": pod["metadata"]["name"],
        "old_pod_uid": before["pod_uid"],
        "new_pod_uid": pod["metadata"]["uid"],
        "pod_recreated": True,
        "pod_ready": ready,
        "same_pvc": True,
        "same_pv": True,
        "pvc_name": pvc["metadata"]["name"],
        "pv_name": pvc["spec"]["volumeName"],
        "pvc_status": pvc["status"]["phase"],
        "hw11_run_id": old_run_id,
        "hw12_run_id": new_run_id,
        "hw11_run_preserved": True,
        "hw12_run_preserved": True,
        "parameters_preserved": True,
        "metrics_preserved": True,
        "artifacts_preserved": True,
        "persistence_verified": True,
    }

    (reports / "kubernetes_persistence_validation.json").write_text(
        json.dumps(report, indent=4) + "\n"
    )

    print(json.dumps(report, indent=4))
    print("Persistence verification: PASSED")


if __name__ == "__main__":
    main()
