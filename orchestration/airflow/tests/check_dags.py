"""Validate Airflow DAG definitions and dependencies."""

import json
import runpy
from pathlib import Path

from airflow.providers.standard.sensors.filesystem import FileSensor


def main() -> None:
    """Validate both project DAGs."""
    dags_dir = Path(__file__).resolve().parents[1] / "dags"

    pipeline_module = runpy.run_path(str(dags_dir / "wine_ml_pipeline.py"))

    diagnostics_module = runpy.run_path(str(dags_dir / "wine_airflow_diagnostics.py"))

    pipeline = pipeline_module["wine_ml_pipeline"]()
    diagnostics = diagnostics_module["wine_airflow_diagnostics"]()

    assert pipeline.dag_id == "wine_ml_pipeline"

    expected_tasks = {
        "download_data",
        "wait_for_data",
        "prepare_data",
        "train_model",
        "evaluate_model",
        "validate_metrics",
        "export_model",
    }

    assert set(pipeline.task_ids) == expected_tasks

    chain = [
        "download_data",
        "wait_for_data",
        "prepare_data",
        "train_model",
        "evaluate_model",
        "validate_metrics",
        "export_model",
    ]

    for upstream, downstream in zip(
        chain[:-1],
        chain[1:],
        strict=True,
    ):
        assert downstream in pipeline.get_task(upstream).downstream_task_ids

    assert pipeline.catchup is False
    assert pipeline.max_active_runs == 1
    assert pipeline.max_active_tasks == 1

    assert pipeline.timetable.summary == "0 6 * * *"

    sensor = pipeline.get_task("wait_for_data")

    assert isinstance(sensor, FileSensor)
    assert sensor.mode == "reschedule"
    assert sensor.fs_conn_id == "fs_default"
    assert sensor.poke_interval == 5
    assert sensor.timeout == 120

    assert diagnostics.dag_id == "wine_airflow_diagnostics"

    assert set(diagnostics.task_ids) == {
        "wait_for_file",
        "verify_retry",
    }

    diagnostic_sensor = diagnostics.get_task("wait_for_file")

    assert isinstance(diagnostic_sensor, FileSensor)
    assert diagnostic_sensor.mode == "reschedule"
    assert diagnostic_sensor.timeout == 600

    retry_task = diagnostics.get_task("verify_retry")

    assert retry_task.retries == 1
    assert retry_task.retry_delay.total_seconds() == 30

    assert "verify_retry" in (diagnostic_sensor.downstream_task_ids)

    report = {
        "pipeline_import_passed": True,
        "diagnostics_import_passed": True,
        "pipeline_tasks": len(pipeline.tasks),
        "diagnostics_tasks": len(diagnostics.tasks),
        "dependencies_verified": True,
        "schedule_verified": True,
        "catchup_disabled": True,
        "filesensor_configuration_verified": True,
        "retry_configuration_verified": True,
        "dag_validation_passed": True,
    }

    print(json.dumps(report, indent=4))
    print("Airflow DAG validation: PASSED")


if __name__ == "__main__":
    main()
