"""Train a baseline wine classification model."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression

from mlops.config import DEFAULT_CONFIG


def train_model() -> None:
    """Train and save the classification model."""
    train = pd.read_csv("data/processed/train.csv")

    X_train = train.drop(columns=["target"])
    y_train = train["target"]

    model = LogisticRegression(
        random_state=DEFAULT_CONFIG.random_state,
        max_iter=1000,
    )

    model.fit(X_train, y_train)

    output_dir = Path("models")
    output_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, output_dir / "model.joblib")

    print("Model: Logistic Regression")
    print(f"Training samples: {len(X_train)}")
    print("Model saved to models/model.joblib")


if __name__ == "__main__":
    train_model()
