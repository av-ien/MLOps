"""Evaluate the trained PyTorch classifier."""

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from mlops.dataset import create_dataloader, load_tensor_dataset
from mlops.metrics import calculate_metrics
from mlops.model import WineClassifier


def predict(
    model: WineClassifier,
    loader: DataLoader,
) -> tuple[list[int], list[int]]:
    """Return true labels and predicted classes."""
    model.eval()
    device = next(model.parameters()).device

    y_true: list[int] = []
    y_pred: list[int] = []

    with torch.inference_mode():
        for features, targets in loader:
            features = features.to(device)
            logits = model(features)
            predictions = logits.argmax(dim=1)

            y_true.extend(targets.tolist())
            y_pred.extend(predictions.cpu().tolist())

    return y_true, y_pred


def evaluate_torch_model(
    test_path: str | Path = "data/processed/test.csv",
    model_path: str | Path = "models/wine_classifier.pt",
    metrics_path: str | Path = "reports/torch_metrics.json",
) -> dict[str, float]:
    """Evaluate the model and save its metrics."""
    dataset = load_tensor_dataset(test_path)
    loader = create_dataloader(dataset)

    model = WineClassifier()

    state_dict = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(state_dict)

    y_true, y_pred = predict(model, loader)
    metrics = calculate_metrics(y_true, y_pred)

    output_path = Path(metrics_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(json.dumps(metrics, indent=4) + "\n")

    print(json.dumps(metrics, indent=4))

    return metrics


if __name__ == "__main__":
    evaluate_torch_model()
