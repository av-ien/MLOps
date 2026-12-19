"""Export MLflow experiment results to CSV."""

from pathlib import Path

import mlflow


def main() -> None:
    """Export completed hyperparameter experiments."""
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

    columns = {
        "run_id": "run_id",
        "tags.mlflow.runName": "run_name",
        "params.learning_rate": "learning_rate",
        "params.epochs": "epochs",
        "params.hidden_size": "hidden_size",
        "params.batch_size": "batch_size",
        "metrics.train_loss": "train_loss",
        "metrics.val_accuracy": "val_accuracy",
        "metrics.val_f1_macro": "val_f1_macro",
        "metrics.test_accuracy": "test_accuracy",
        "metrics.test_f1_macro": "test_f1_macro",
        "tags.selected_model": "selected_model",
    }

    results = runs.reindex(columns=list(columns)).rename(columns=columns)

    results["epochs"] = results["epochs"].astype(int)
    results["hidden_size"] = results["hidden_size"].astype(int)

    results = results.sort_values(
        by=["val_f1_macro", "epochs", "hidden_size"],
        ascending=[False, True, True],
    )

    path = Path("reports/mlflow_experiments.csv")
    path.parent.mkdir(parents=True, exist_ok=True)

    results.to_csv(path, index=False)

    print(results.to_string(index=False))
    print(f"\nExported {len(results)} experiments to {path}")


if __name__ == "__main__":
    main()
