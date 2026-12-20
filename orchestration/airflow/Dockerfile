FROM apache/airflow:slim-3.1.7-python3.12

LABEL org.opencontainers.image.title="Wine MLOps Airflow"
LABEL org.opencontainers.image.description="ML pipeline orchestration"

ENV AIRFLOW__CORE__LOAD_EXAMPLES=False \
    AIRFLOW__CORE__PARALLELISM=2 \
    AIRFLOW__CORE__MAX_ACTIVE_TASKS_PER_DAG=1 \
    AIRFLOW__CORE__MAX_ACTIVE_RUNS_PER_DAG=1 \
    PYTHONDONTWRITEBYTECODE=1

USER airflow
