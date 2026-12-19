"""Benchmark PyTorch and ONNX Runtime inference."""

import json
from collections.abc import Callable
from functools import partial
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd
import torch

from mlops.onnx_inference import ONNXPredictor


def benchmark(
    function: Callable[[], object],
    warmup: int = 50,
    repetitions: int = 1000,
) -> dict[str, float]:
    """Measure inference latency in milliseconds."""
    for _ in range(warmup):
        function()

    timings = []

    for _ in range(repetitions):
        start = perf_counter()
        function()
        elapsed = perf_counter() - start

        timings.append(elapsed * 1000)

    return {
        "mean_ms": float(np.mean(timings)),
        "median_ms": float(np.median(timings)),
        "p95_ms": float(np.percentile(timings, 95)),
    }


def main() -> None:
    """Compare inference engines on CPU."""
    torch.set_num_threads(1)

    mlflow.set_tracking_uri("http://127.0.0.1:5001")

    report = json.loads(Path("reports/onnx_export.json").read_text())

    version = report["model_version"]

    model = mlflow.pytorch.load_model(
        f"models:/WineClassifier/{version}",
        map_location="cpu",
    )

    predictor = ONNXPredictor()

    rng = np.random.default_rng(42)

    results = []

    for batch_size in [1, 16, 36, 178, 1024]:
        features = rng.normal(size=(batch_size, 13)).astype(np.float32)

        tensor = torch.from_numpy(features)

        with torch.inference_mode():
            torch_result = benchmark(partial(model, tensor))

        onnx_result = benchmark(
            partial(
                predictor.session.run,
                None,
                {predictor.input_name: features},
            )
        )

        speedup = torch_result["median_ms"] / onnx_result["median_ms"]

        results.append(
            {
                "batch_size": batch_size,
                "pytorch_mean_ms": torch_result["mean_ms"],
                "pytorch_median_ms": torch_result["median_ms"],
                "pytorch_p95_ms": torch_result["p95_ms"],
                "onnx_mean_ms": onnx_result["mean_ms"],
                "onnx_median_ms": onnx_result["median_ms"],
                "onnx_p95_ms": onnx_result["p95_ms"],
                "speedup": speedup,
            }
        )

    frame = pd.DataFrame(results)

    frame.to_csv(
        "reports/onnx_benchmark.csv",
        index=False,
    )

    print(frame.to_string(index=False))

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        frame["batch_size"],
        frame["pytorch_median_ms"],
        marker="o",
        label="PyTorch",
    )

    ax.plot(
        frame["batch_size"],
        frame["onnx_median_ms"],
        marker="s",
        label="ONNX Runtime",
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Batch size")
    ax.set_ylabel("Median inference latency, ms")
    ax.set_title("PyTorch vs ONNX Runtime on CPU")
    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        "reports/onnx_benchmark.png",
        dpi=180,
    )

    plt.close(fig)


if __name__ == "__main__":
    main()
