"""Orchestrate the Wine classification ML pipeline."""

import hashlib
import json
import urllib.request
from datetime import UTC, datetime, timedelta
from typing import Any

from airflow.providers.standard.sensors.filesystem import FileSensor
from airflow.sdk import dag, get_current_context, task

WORKER_URL = "http://ml-worker:9000"


def execute_operation(
    operation: str,
    run_key: str,
) -> dict[str, Any]:
    """Execute an ML operation through the internal worker."""
    request = urllib.request.Request(
        f"{WORKER_URL}/{operation}",
        data=json.dumps({"run_key": run_key}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(
        request,
        timeout=330,
    ) as response:
        result = json.load(response)

    if result["status"] != "success":
        raise RuntimeError(f"Operation failed: {operation}")

    print(json.dumps(result, indent=4))

    return result


@dag(
    dag_id="wine_ml_pipeline",
    description="End-to-end Wine classification ML pipeline",
    schedule="0 6 * * *",
    start_date=datetime(2026, 12, 20, tzinfo=UTC),
    catchup=False,
    max_active_runs=1,
    max_active_tasks=1,
    default_args={
        "owner": "valeriia-komnik",
        "retries": 1,
        "retry_delay": timedelta(seconds=15),
        "execution_timeout": timedelta(minutes=6),
    },
    tags=["mlops", "wine", "pytorch", "onnx", "hw15"],
)
def wine_ml_pipeline() -> None:
    """Define the ML workflow."""

    @task
    def download_data() -> dict[str, Any]:
        """Download the source dataset."""
        context = get_current_context()

        run_key = hashlib.sha256(str(context["run_id"]).encode()).hexdigest()

        return execute_operation(
            "download",
            run_key,
        )

    wait_for_data = FileSensor(
        task_id="wait_for_data",
        fs_conn_id="fs_default",
        filepath=(
            "runs/"
            "{{ ti.xcom_pull(task_ids='download_data')['run_key'] }}"
            "/data/raw/wine.csv"
        ),
        poke_interval=5,
        timeout=120,
        mode="reschedule",
        deferrable=False,
    )

    @task
    def prepare_data(
        previous: dict[str, Any],
    ) -> dict[str, Any]:
        """Split and standardize the dataset."""
        return execute_operation(
            "prepare",
            previous["run_key"],
        )

    @task
    def train_model(
        previous: dict[str, Any],
    ) -> dict[str, Any]:
        """Train the PyTorch Wine classifier."""
        return execute_operation(
            "train",
            previous["run_key"],
        )

    @task
    def evaluate_model(
        previous: dict[str, Any],
    ) -> dict[str, Any]:
        """Evaluate the trained model."""
        return execute_operation(
            "evaluate",
            previous["run_key"],
        )

    @task
    def validate_metrics(
        previous: dict[str, Any],
    ) -> dict[str, Any]:
        """Enforce minimum model quality."""
        metrics = previous["metrics"]

        accuracy = float(metrics["accuracy"])
        f1_macro = float(metrics["f1_macro"])

        if accuracy < 0.90:
            raise ValueError(f"Accuracy below threshold: {accuracy}")

        if f1_macro < 0.90:
            raise ValueError(f"Macro-F1 below threshold: {f1_macro}")

        print(f"Accuracy: {accuracy:.6f}")
        print(f"Macro-F1: {f1_macro:.6f}")
        print("Model quality validation: PASSED")

        return {
            **previous,
            "quality_gate_passed": True,
        }

    @task
    def export_model(
        previous: dict[str, Any],
    ) -> dict[str, Any]:
        """Export the validated model to ONNX."""
        assert previous["quality_gate_passed"]

        result = execute_operation(
            "export",
            previous["run_key"],
        )

        return {
            **result,
            "metrics": previous["metrics"],
            "quality_gate_passed": True,
        }

    downloaded = download_data()
    prepared = prepare_data(downloaded)
    trained = train_model(prepared)
    evaluated = evaluate_model(trained)
    validated = validate_metrics(evaluated)
    export_model(validated)

    downloaded >> wait_for_data >> prepared


wine_ml_pipeline()
