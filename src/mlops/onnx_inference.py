"""Wine classification using ONNX Runtime."""

from pathlib import Path

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray

from mlops.validation import validate_features


class ONNXPredictor:
    """Perform inference using an exported ONNX model."""

    def __init__(
        self,
        model_path: str | Path = ("models/wine_classifier.onnx"),
    ) -> None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1

        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

        self.input_name = self.session.get_inputs()[0].name

    def predict_proba(
        self,
        features: list[list[float]],
    ) -> NDArray[np.float32]:
        """Predict class probabilities."""

        if not features:
            raise ValueError("Empty input batch")

        for sample in features:
            validate_features(sample)

        with np.errstate(over="ignore"):
            data = np.asarray(features, dtype=np.float32)

        if not np.isfinite(data).all():
            raise ValueError("Input exceeds float32 range")

        outputs = self.session.run(
            None,
            {self.input_name: data},
        )

        return np.asarray(
            outputs[0],
            dtype=np.float32,
        )

    def predict(
        self,
        features: list[list[float]],
    ) -> list[int]:
        """Predict class labels."""
        probabilities = self.predict_proba(features)

        return probabilities.argmax(axis=1).tolist()
