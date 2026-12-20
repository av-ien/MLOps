"""Track PyTorch experiments with MLflow."""

from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import mlflow
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import TensorDataset

from mlops.config import DEFAULT_CONFIG
from mlops.dataset import create_dataloader
from mlops.device import resolve_device
from mlops.evaluate_torch import predict
from mlops.metrics import calculate_metrics
from mlops.model import WineClassifier
from mlops.train_torch import train_epoch


def prepare_experiment_data(
    data_path: str | Path = "data/raw/wine.csv",
) -> tuple[TensorDataset, TensorDataset, StandardScaler]:
    """Prepare independent training and validation datasets."""
    data = pd.read_csv(data_path)

    features = data.drop(columns=["target"])
    targets = data["target"]

    X_dev, _, y_dev, _ = train_test_split(
        features,
        targets,
        test_size=DEFAULT_CONFIG.test_size,
        random_state=DEFAULT_CONFIG.random_state,
        stratify=targets,
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_dev,
        y_dev,
        test_size=0.2,
        random_state=DEFAULT_CONFIG.random_state,
        stratify=y_dev,
    )

    scaler = StandardScaler()

    train_dataset = TensorDataset(
        torch.tensor(
            scaler.fit_transform(X_train),
            dtype=torch.float32,
        ),
        torch.tensor(
            y_train.to_numpy(),
            dtype=torch.long,
        ),
    )

    val_dataset = TensorDataset(
        torch.tensor(
            scaler.transform(X_val),
            dtype=torch.float32,
        ),
        torch.tensor(
            y_val.to_numpy(),
            dtype=torch.long,
        ),
    )

    return train_dataset, val_dataset, scaler


def run_experiment(
    run_name: str,
    learning_rate: float,
    epochs: int,
    hidden_size: int,
    batch_size: int = DEFAULT_CONFIG.batch_size,
    data_path: str | Path = "data/raw/wine.csv",
    device_name: str = "cpu",
) -> dict[str, float]:
    """Train a model and track its experiment."""
    torch.manual_seed(DEFAULT_CONFIG.random_state)

    train_data, val_data, scaler = prepare_experiment_data(data_path)

    train_loader = create_dataloader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
    )

    val_loader = create_dataloader(
        val_data,
        batch_size=batch_size,
    )

    device = resolve_device(device_name)
    model = WineClassifier(hidden_size=hidden_size).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(
            {
                "model_type": "MLP",
                "learning_rate": learning_rate,
                "epochs": epochs,
                "hidden_size": hidden_size,
                "batch_size": batch_size,
                "random_state": DEFAULT_CONFIG.random_state,
                "input_size": DEFAULT_CONFIG.input_size,
                "num_classes": DEFAULT_CONFIG.num_classes,
                "optimizer": "Adam",
                "loss_function": "CrossEntropyLoss",
                "device": str(device),
                "train_samples": len(train_data),
                "val_samples": len(val_data),
            }
        )

        mlflow.set_tags(
            {
                "dataset": "Wine",
                "framework": "PyTorch",
                "homework": "HW05",
                "run_type": "hyperparameter_experiment",
                "evaluation_split": "validation",
            }
        )

        for epoch in range(1, epochs + 1):
            loss = train_epoch(
                model,
                train_loader,
                optimizer,
                criterion,
            )

            mlflow.log_metric(
                "train_loss",
                loss,
                step=epoch,
            )

            if epoch == 1 or epoch % 10 == 0:
                print(f"{run_name} | Epoch {epoch}/{epochs} | Loss: {loss:.6f}")

        y_true, y_pred = predict(model, val_loader)
        metrics = calculate_metrics(y_true, y_pred)

        mlflow.log_metrics(
            {
                "val_accuracy": metrics["accuracy"],
                "val_f1_macro": metrics["f1_macro"],
            }
        )

        with TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "model.pt"
            scaler_path = Path(temp_dir) / "scaler.joblib"

            cpu_state = {
                key: value.detach().cpu() for key, value in model.state_dict().items()
            }
            torch.save(cpu_state, model_path)
            joblib.dump(scaler, scaler_path)

            mlflow.log_artifact(
                str(model_path),
                artifact_path="model",
            )

            mlflow.log_artifact(
                str(scaler_path),
                artifact_path="preprocessing",
            )

        print(f"Run ID: {run.info.run_id}")
        print(f"Validation metrics: {metrics}")

    return metrics
