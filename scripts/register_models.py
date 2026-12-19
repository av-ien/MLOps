"""Register trained wine classifiers in MLflow."""

from tempfile import TemporaryDirectory

import joblib
import mlflow
import mlflow.pytorch
import pandas as pd
import torch
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from mlops.inference_model import WineInferenceModel
from mlops.model import WineClassifier


def register_version(
    experiment_name: str,
    run_name: str,
    alias: str,
) -> str:
    """Load a tracked model and register an inference version."""
    experiment = mlflow.get_experiment_by_name(experiment_name)

    assert experiment is not None

    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=(
            f"tags.mlflow.runName = '{run_name}' AND attributes.status = 'FINISHED'"
        ),
        order_by=["attributes.start_time DESC"],
    )

    assert not runs.empty

    selected = runs.iloc[0]

    source_run_id = str(selected["run_id"])
    hidden_size = int(selected["params.hidden_size"])

    with TemporaryDirectory() as temp_dir:
        weights_path = mlflow.artifacts.download_artifacts(
            artifact_uri=(f"runs:/{source_run_id}/model/model.pt"),
            dst_path=temp_dir,
        )

        scaler_path = mlflow.artifacts.download_artifacts(
            artifact_uri=(f"runs:/{source_run_id}/preprocessing/scaler.joblib"),
            dst_path=temp_dir,
        )

        scaler = joblib.load(scaler_path)

        classifier = WineClassifier(hidden_size=hidden_size)

        classifier.load_state_dict(
            torch.load(
                weights_path,
                map_location="cpu",
                weights_only=True,
            )
        )

        model = WineInferenceModel(
            classifier=classifier,
            mean=torch.tensor(
                scaler.mean_,
                dtype=torch.float32,
            ),
            scale=torch.tensor(
                scaler.scale_,
                dtype=torch.float32,
            ),
        )

        model.eval()

        frame = pd.read_csv("data/raw/wine.csv")

        example = (
            frame.drop(columns=["target"]).head(3).to_numpy(dtype="float32", copy=True)
        )

        with torch.inference_mode():
            output = model(torch.from_numpy(example)).numpy()

        signature = infer_signature(example, output)

        with mlflow.start_run(run_name=f"register-{alias}"):
            mlflow.log_params(
                {
                    "source_run_id": source_run_id,
                    "hidden_size": hidden_size,
                    "source_experiment": experiment_name,
                    "preprocessing": "embedded_standard_scaler",
                }
            )

            mlflow.log_metric(
                "val_f1_macro",
                float(selected["metrics.val_f1_macro"]),
            )

            info = mlflow.pytorch.log_model(
                model,
                name="wine_model",
                signature=signature,
                input_example=example,
                code_paths=["src/mlops"],
            )

            version = mlflow.register_model(
                model_uri=info.model_uri,
                name="WineClassifier",
            )

    client = MlflowClient()

    client.set_registered_model_alias(
        "WineClassifier",
        alias,
        version.version,
    )

    client.set_model_version_tag(
        "WineClassifier",
        version.version,
        "source_run_id",
        source_run_id,
    )

    client.set_model_version_tag(
        "WineClassifier",
        version.version,
        "validation_f1",
        str(selected["metrics.val_f1_macro"]),
    )

    print("Registered version:", version.version)
    print("Alias:", alias)
    print("Source run:", source_run_id)

    return str(version.version)


def main() -> None:
    """Register baseline and selected model."""
    mlflow.set_tracking_uri("http://127.0.0.1:5001")

    mlflow.set_experiment("Wine Classification - Registry")

    register_version(
        experiment_name="Wine Classification",
        run_name="mlp-fewer-epochs",
        alias="baseline",
    )

    register_version(
        experiment_name="Wine Classification - DVC",
        run_name=("lr-0.001-epochs-30-hidden-32-batch-16"),
        alias="champion",
    )


if __name__ == "__main__":
    main()
