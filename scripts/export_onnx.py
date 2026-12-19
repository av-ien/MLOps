"""Export the registered champion model to ONNX."""

import json
from pathlib import Path

import mlflow
import mlflow.pytorch
import onnx
import torch
from mlflow.tracking import MlflowClient


def main() -> None:
    """Export and validate the registered model."""
    mlflow.set_tracking_uri("http://127.0.0.1:5001")

    client = MlflowClient()

    version = client.get_model_version_by_alias(
        "WineClassifier",
        "champion",
    )

    model_uri = f"models:/WineClassifier/{version.version}"

    model = mlflow.pytorch.load_model(
        model_uri,
        map_location="cpu",
    )

    example = torch.randn(4, 13)

    output_path = Path("models/wine_classifier.onnx")

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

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

    onnx_model = onnx.load(str(output_path))

    onnx.checker.check_model(onnx_model)

    report = {
        "registered_model": "WineClassifier",
        "model_version": str(version.version),
        "alias": "champion",
        "source_run_id": version.tags.get("source_run_id"),
        "onnx_path": str(output_path),
        "opset_version": int(onnx_model.opset_import[0].version),
        "size_bytes": output_path.stat().st_size,
        "input_features": 13,
        "output_classes": 3,
        "dynamic_batch": True,
        "embedded_preprocessing": True,
    }

    report_path = Path("reports/onnx_export.json")

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path.write_text(json.dumps(report, indent=4) + "\n")

    print(json.dumps(report, indent=4))
    print("ONNX model validation passed.")


if __name__ == "__main__":
    main()
