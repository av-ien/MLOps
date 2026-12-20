"""Train a PyTorch model inside a Docker container."""

import json
import os
import platform
import time
from pathlib import Path
from uuid import uuid4

import mlflow
import torch
from mlflow.tracking import MlflowClient

from mlops.device import resolve_device
from mlops.experiment_config import load_experiment_config
from mlops.experiments import run_experiment


def main() -> None:
    """Execute containerized training."""
    tracking_uri = os.environ.get(
        "MLFLOW_TRACKING_URI",
        "http://mlflow:5000",
    )

    config_path = os.environ.get(
        "TRAIN_CONFIG",
        "/app/params.yaml",
    )

    data_path = os.environ.get(
        "TRAIN_DATA",
        "/app/data/raw/wine.csv",
    )

    report_path = Path(
        os.environ.get(
            "TRAIN_REPORT",
            "/app/reports/container_training.json",
        )
    )

    requested_device = os.environ.get(
        "TRAIN_DEVICE",
        "cpu",
    )

    threads = int(os.environ.get("TORCH_NUM_THREADS", "2"))

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)

    device = resolve_device(requested_device)
    config = load_experiment_config(config_path)

    print("Platform:", platform.system())
    print("Architecture:", platform.machine())
    print("PyTorch:", torch.__version__)
    print("Requested device:", requested_device)
    print("Selected device:", device)
    print("CUDA available:", torch.cuda.is_available())
    print("MPS available:", torch.backends.mps.is_available())
    print("CPU threads:", torch.get_num_threads())

    mlflow.set_tracking_uri(tracking_uri)

    experiment = mlflow.set_experiment("Wine Classification - Container Training")

    run_name = f"container-{device.type}-{uuid4().hex[:8]}"

    start = time.perf_counter()

    metrics = run_experiment(
        run_name=run_name,
        learning_rate=config.learning_rate,
        epochs=config.epochs,
        hidden_size=config.hidden_size,
        batch_size=config.batch_size,
        data_path=data_path,
        device_name=str(device),
    )

    elapsed = time.perf_counter() - start

    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=f"tags.mlflow.runName = '{run_name}'",
    )

    assert len(runs) == 1

    run_id = str(runs.iloc[0]["run_id"])

    client = MlflowClient()

    client.set_tag(run_id, "homework", "HW10")
    client.set_tag(run_id, "deployment", "docker-training")
    client.set_tag(run_id, "architecture", platform.machine())

    client.log_metric(
        run_id,
        "experiment_execution_seconds",
        elapsed,
    )

    report = {
        "experiment_id": experiment.experiment_id,
        "run_id": run_id,
        "run_name": run_name,
        "platform": platform.system(),
        "architecture": platform.machine(),
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "requested_device": requested_device,
        "selected_device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "mps_available": torch.backends.mps.is_available(),
        "cpu_threads": torch.get_num_threads(),
        "learning_rate": config.learning_rate,
        "epochs": config.epochs,
        "hidden_size": config.hidden_size,
        "batch_size": config.batch_size,
        "val_accuracy": metrics["accuracy"],
        "val_f1_macro": metrics["f1_macro"],
        "experiment_execution_seconds": round(elapsed, 6),
    }

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path.write_text(json.dumps(report, indent=4) + "\n")

    print(json.dumps(report, indent=4))


if __name__ == "__main__":
    main()
