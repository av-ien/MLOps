"""Evaluate the selected MLflow model on the test split."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import mlflow
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset

from mlops.config import DEFAULT_CONFIG
from mlops.dataset import create_dataloader
from mlops.evaluate_torch import predict
from mlops.metrics import calculate_metrics
from mlops.model import WineClassifier


def main() -> None:
    """Load and evaluate the selected experiment."""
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

    runs = runs.assign(
        epochs=runs["params.epochs"].astype(int),
        hidden_size=runs["params.hidden_size"].astype(int),
    )

    best = runs.sort_values(
        by=["metrics.val_f1_macro", "epochs", "hidden_size"],
        ascending=[False, True, True],
    ).iloc[0]

    run_id = str(best["run_id"])

    print("Selected model:", best["tags.mlflow.runName"])
    print("Run ID:", run_id)

    data = pd.read_csv("data/raw/wine.csv")
    features = data.drop(columns=["target"])
    targets = data["target"]

    _, X_test, _, y_test = train_test_split(
        features,
        targets,
        test_size=DEFAULT_CONFIG.test_size,
        random_state=DEFAULT_CONFIG.random_state,
        stratify=targets,
    )

    with TemporaryDirectory() as temp_dir:
        model_path = mlflow.artifacts.download_artifacts(
            artifact_uri=f"runs:/{run_id}/model/model.pt",
            dst_path=temp_dir,
        )

        scaler_path = mlflow.artifacts.download_artifacts(
            artifact_uri=(f"runs:/{run_id}/preprocessing/scaler.joblib"),
            dst_path=temp_dir,
        )

        scaler = joblib.load(scaler_path)

        dataset = TensorDataset(
            torch.tensor(
                scaler.transform(X_test),
                dtype=torch.float32,
            ),
            torch.tensor(
                y_test.to_numpy(),
                dtype=torch.long,
            ),
        )

        loader = create_dataloader(dataset)

        model = WineClassifier(hidden_size=int(best["hidden_size"]))

        model.load_state_dict(
            torch.load(
                model_path,
                map_location="cpu",
                weights_only=True,
            )
        )

        y_true, y_pred = predict(model, loader)
        metrics = calculate_metrics(y_true, y_pred)

    report = {
        "selected_run": str(best["tags.mlflow.runName"]),
        "run_id": run_id,
        "epochs": int(best["epochs"]),
        "hidden_size": int(best["hidden_size"]),
        "learning_rate": float(best["params.learning_rate"]),
        "val_accuracy": float(best["metrics.val_accuracy"]),
        "val_f1_macro": float(best["metrics.val_f1_macro"]),
        "test_accuracy": metrics["accuracy"],
        "test_f1_macro": metrics["f1_macro"],
    }

    output_path = Path("reports/mlflow_best.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(json.dumps(report, indent=4) + "\n")

    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics(
            {
                "test_accuracy": metrics["accuracy"],
                "test_f1_macro": metrics["f1_macro"],
            }
        )

        mlflow.set_tag("selected_model", "true")
        mlflow.log_artifact(str(output_path), "reports")

    print(json.dumps(report, indent=4))


if __name__ == "__main__":
    main()
