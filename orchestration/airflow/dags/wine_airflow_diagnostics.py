"""Verify Airflow file sensing and automatic task retries."""

from datetime import UTC, datetime, timedelta

from airflow.providers.standard.sensors.filesystem import FileSensor
from airflow.sdk import dag, get_current_context, task


@dag(
    dag_id="wine_airflow_diagnostics",
    description="FileSensor and retry verification",
    schedule=None,
    start_date=datetime(2026, 12, 20, tzinfo=UTC),
    catchup=False,
    max_active_runs=1,
    tags=["mlops", "diagnostics", "hw15"],
)
def wine_airflow_diagnostics() -> None:
    """Verify orchestration mechanisms independently."""

    wait_for_file = FileSensor(
        task_id="wait_for_file",
        fs_conn_id="fs_default",
        filepath="diagnostics/{{ run_id }}/ready.txt",
        poke_interval=5,
        timeout=600,
        mode="reschedule",
        deferrable=False,
        retries=0,
    )

    @task(
        retries=1,
        retry_delay=timedelta(seconds=30),
    )
    def verify_retry() -> dict[str, int | bool]:
        """Fail on the first attempt and succeed on retry."""
        context = get_current_context()
        attempt = context["ti"].try_number

        print(f"Execution attempt: {attempt}")

        if attempt == 1:
            raise RuntimeError("Intentional failure for retry verification")

        print("Automatic retry: PASSED")

        return {
            "attempt": attempt,
            "retry_verified": True,
        }

    wait_for_file >> verify_retry()


wine_airflow_diagnostics()
