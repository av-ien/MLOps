"""Profile PyTorch training operations."""

from pathlib import Path

import mlflow
import torch
from torch import nn
from torch.profiler import (
    ProfilerActivity,
    profile,
    record_function,
)

from mlops.config import DEFAULT_CONFIG
from mlops.dataset import create_dataloader
from mlops.experiment_config import load_experiment_config
from mlops.experiments import prepare_experiment_data
from mlops.model import WineClassifier
from mlops.train_torch import train_epoch


def main() -> None:
    """Profile one training epoch on CPU."""
    config = load_experiment_config()

    torch.manual_seed(DEFAULT_CONFIG.random_state)

    train_data, _, _ = prepare_experiment_data()

    loader = create_dataloader(
        train_data,
        batch_size=config.batch_size,
        shuffle=True,
    )

    model = WineClassifier(hidden_size=config.hidden_size)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
    )

    # Warm-up before profiling.
    train_epoch(model, loader, optimizer, criterion)

    model.train()

    with profile(
        activities=[ProfilerActivity.CPU],
        record_shapes=True,
        profile_memory=True,
    ) as prof:
        for features, targets in loader:
            with record_function("zero_grad"):
                optimizer.zero_grad()

            with record_function("forward_pass"):
                logits = model(features)

            with record_function("loss_calculation"):
                loss = criterion(logits, targets)

            with record_function("backward_pass"):
                loss.backward()

            with record_function("optimizer_step"):
                optimizer.step()

            prof.step()

    output_dir = Path("reports/profiling")
    output_dir.mkdir(parents=True, exist_ok=True)

    table = prof.key_averages().table(
        sort_by="cpu_time_total",
        row_limit=25,
    )

    memory_table = prof.key_averages().table(
        sort_by="self_cpu_memory_usage",
        row_limit=25,
    )

    print(table)

    (output_dir / "cpu_profile.txt").write_text(table + "\n")

    (output_dir / "memory_profile.txt").write_text(memory_table + "\n")

    prof.export_chrome_trace(str(output_dir / "training_trace.json"))

    mlflow.set_tracking_uri("http://127.0.0.1:5001")

    mlflow.set_experiment("Wine Classification - Profiling")

    with mlflow.start_run(run_name="cpu-training-profile"):
        mlflow.log_params(
            {
                "device": "cpu",
                "hidden_size": config.hidden_size,
                "batch_size": config.batch_size,
                "learning_rate": config.learning_rate,
                "warmup_epochs": 1,
                "profiled_epochs": 1,
            }
        )

        for event in prof.key_averages():
            if event.key in {
                "zero_grad",
                "forward_pass",
                "loss_calculation",
                "backward_pass",
                "optimizer_step",
            }:
                mlflow.log_metric(
                    f"{event.key}_cpu_time_ms",
                    event.cpu_time_total / 1000,
                )

        mlflow.log_artifacts(
            str(output_dir),
            artifact_path="profiling",
        )

    print(f"Profiling reports saved to {output_dir}")


if __name__ == "__main__":
    main()
