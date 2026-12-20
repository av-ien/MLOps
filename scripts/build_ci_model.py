"""Build a reproducible ONNX model without external services."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import pandas as pd
import torch
from sklearn.datasets import load_wine
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from mlops.config import DEFAULT_CONFIG
from mlops.inference_model import WineInferenceModel
from mlops.onnx_inference import ONNXPredictor
from mlops.train_torch import train_torch_model


def main() -> None:
    """Train, export and validate the CI model."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--report",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    torch.manual_seed(DEFAULT_CONFIG.random_state)
    torch.set_num_threads(2)

    dataset = load_wine(as_frame=True)

    features = pd.DataFrame(dataset.data)
    targets = pd.Series(dataset.target)

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        targets,
        test_size=DEFAULT_CONFIG.test_size,
        random_state=DEFAULT_CONFIG.random_state,
        stratify=targets,
    )

    scaler = StandardScaler()

    train_scaled = scaler.fit_transform(x_train)

    train_frame = pd.DataFrame(
        train_scaled,
        columns=features.columns,
    )

    train_frame["target"] = y_train.to_numpy()

    with TemporaryDirectory() as directory:
        temporary = Path(directory)

        train_path = temporary / "train.csv"

        train_frame.to_csv(train_path, index=False)

        classifier = train_torch_model(
            train_path=train_path,
            model_path=temporary / "classifier.pt",
            epochs=DEFAULT_CONFIG.epochs,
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

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.onnx.export(
        model,
        (torch.randn(4, 13),),
        str(args.output),
        input_names=["features"],
        output_names=["probabilities"],
        dynamic_shapes=({0: torch.export.Dim("batch")},),
        dynamo=True,
        opset_version=18,
        external_data=False,
    )

    onnx.checker.check_model(onnx.load(str(args.output)))

    predictor = ONNXPredictor(args.output)

    test_features = x_test.to_numpy().tolist()

    probabilities = predictor.predict_proba(test_features)

    predictions = predictor.predict(test_features)

    accuracy = float(accuracy_score(y_test, predictions))

    f1 = float(
        f1_score(
            y_test,
            predictions,
            average="macro",
        )
    )

    assert probabilities.shape == (len(x_test), 3)
    assert np.isfinite(probabilities).all()
    assert np.allclose(
        probabilities.sum(axis=1),
        1.0,
    )

    assert accuracy >= 0.90
    assert f1 >= 0.90

    report = {
        "dataset": "Wine",
        "model_source": "CI training",
        "random_state": DEFAULT_CONFIG.random_state,
        "epochs": DEFAULT_CONFIG.epochs,
        "train_samples": len(x_train),
        "test_samples": len(x_test),
        "accuracy": accuracy,
        "f1_macro": f1,
        "onnx_size_bytes": args.output.stat().st_size,
        "onnx_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "onnx_validated": True,
        "dynamic_batch": True,
        "embedded_preprocessing": True,
        "external_mlflow_required": False,
        "external_dvc_remote_required": False,
    }

    args.report.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.report.write_text(json.dumps(report, indent=4) + "\n")

    print(json.dumps(report, indent=4))
    print("CI model validation: PASSED")


if __name__ == "__main__":
    main()
