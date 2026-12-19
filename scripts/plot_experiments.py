"""Plot MLflow training histories."""

from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
from mlflow.tracking import MlflowClient


def main() -> None:
    """Compare training loss across experiments."""
    mlflow.set_tracking_uri("http://127.0.0.1:5001")

    experiment = mlflow.get_experiment_by_name("Wine Classification")

    assert experiment is not None

    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=(
            "tags.run_type = 'hyperparameter_experiment' "
            "AND attributes.status = 'FINISHED'"
        ),
    )

    client = MlflowClient()

    fig, ax = plt.subplots(figsize=(10, 6))

    for _, run in runs.iterrows():
        history = client.get_metric_history(
            str(run["run_id"]),
            "train_loss",
        )

        history = sorted(
            history,
            key=lambda metric: metric.step,
        )

        ax.plot(
            [metric.step for metric in history],
            [metric.value for metric in history],
            label=str(run["tags.mlflow.runName"]),
            linewidth=1.8,
        )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training loss")
    ax.set_title("MLflow: comparison of MLP experiments")
    ax.set_yscale("log")
    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    path = Path("reports/mlflow_training_curves.png")
    path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(path, dpi=180)
    plt.close(fig)

    print(f"Plot saved to {path}")


if __name__ == "__main__":
    main()
