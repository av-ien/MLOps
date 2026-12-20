"""Train a PyTorch model for wine classification."""

from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from mlops.config import DEFAULT_CONFIG
from mlops.dataset import create_dataloader, load_tensor_dataset
from mlops.model import WineClassifier


def train_epoch(
    model: WineClassifier,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
) -> float:
    """Train the model for one epoch."""
    model.train()
    device = next(model.parameters()).device
    total_loss = 0.0
    total_samples = 0

    for features, targets in loader:
        features = features.to(device)
        targets = targets.to(device)
        optimizer.zero_grad()

        logits = model(features)
        loss = criterion(logits, targets)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(targets)
        total_samples += len(targets)

    return total_loss / total_samples


def train_torch_model(
    train_path: str | Path = "data/processed/train.csv",
    model_path: str | Path = "models/wine_classifier.pt",
    epochs: int = DEFAULT_CONFIG.epochs,
) -> WineClassifier:
    """Train and save the neural network."""
    torch.manual_seed(DEFAULT_CONFIG.random_state)

    dataset = load_tensor_dataset(train_path)
    loader = create_dataloader(dataset, shuffle=True)

    model = WineClassifier()

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=DEFAULT_CONFIG.learning_rate,
    )

    for epoch in range(1, epochs + 1):
        loss = train_epoch(
            model,
            loader,
            optimizer,
            criterion,
        )

        if epoch == 1 or epoch % 10 == 0:
            print(f"Epoch {epoch:03d}/{epochs}: loss={loss:.6f}")

    output_path = Path(model_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), output_path)

    print(f"Model saved to {output_path}")

    return model


if __name__ == "__main__":
    train_torch_model()
