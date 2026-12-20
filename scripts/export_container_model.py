"""Export the model trained inside Docker to ONNX."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import mlflow
import onnx
import torch

from mlops.inference_model import WineInferenceModel
from mlops.model import WineClassifier


def main() -> None:
    """Download and export container-trained model."""
    report = json.loads(Path("reports/container_training.json").read_text())

    mlflow.set_tracking_uri("http://127.0.0.1:5002")

    run_id = report["run_id"]

    classifier = WineClassifier(hidden_size=report["hidden_size"])

    with TemporaryDirectory() as temp_dir:
        weights_path = mlflow.artifacts.download_artifacts(
            artifact_uri=f"runs:/{run_id}/model/model.pt",
            dst_path=temp_dir,
        )

        scaler_path = mlflow.artifacts.download_artifacts(
            artifact_uri=(f"runs:/{run_id}/preprocessing/scaler.joblib"),
            dst_path=temp_dir,
        )

        classifier.load_state_dict(
            torch.load(
                weights_path,
                map_location="cpu",
                weights_only=True,
            )
        )

        scaler = joblib.load(scaler_path)

    model = WineInferenceModel(
        classifier,
        torch.tensor(scaler.mean_, dtype=torch.float32),
        torch.tensor(scaler.scale_, dtype=torch.float32),
    )

    model.eval()

    output_path = Path("models/container_wine_classifier.onnx")

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    example = torch.randn(4, 13)

    torch.onnx.export(
        model,
        (example,),
        str(output_path),
        input_names=["features"],
        output_names=["probabilities"],
        dynamic_shapes=({0: torch.export.Dim("batch")},),
        dynamo=True,
        opset_version=18,
        external_data=False,
    )

    onnx.checker.check_model(onnx.load(str(output_path)))

    result = {
        "source_run_id": run_id,
        "training_device": report["selected_device"],
        "onnx_path": str(output_path),
        "size_bytes": output_path.stat().st_size,
        "sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
        "dynamic_batch": True,
        "embedded_preprocessing": True,
        "opset_version": 18,
    }

    Path("reports/container_onnx_export.json").write_text(
        json.dumps(result, indent=4) + "\n"
    )

    print(json.dumps(result, indent=4))


if __name__ == "__main__":
    main()
