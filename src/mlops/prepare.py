"""Prepare the Wine dataset for model training."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from mlops.config import DEFAULT_CONFIG


def prepare_data() -> None:
    """Split and standardize the dataset."""
    data = pd.read_csv("data/raw/wine.csv")

    X = data.drop(columns=["target"])
    y = data["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=DEFAULT_CONFIG.test_size,
        random_state=DEFAULT_CONFIG.random_state,
        stratify=y,
    )

    scaler = StandardScaler()

    train = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X.columns,
    )

    test = pd.DataFrame(
        scaler.transform(X_test),
        columns=X.columns,
    )

    train["target"] = y_train.to_numpy()
    test["target"] = y_test.to_numpy()

    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)

    train.to_csv(output_dir / "train.csv", index=False)
    test.to_csv(output_dir / "test.csv", index=False)

    joblib.dump(scaler, output_dir / "scaler.joblib")

    print(f"Train shape: {train.shape}")
    print(f"Test shape: {test.shape}")
    print("Data preparation completed.")


if __name__ == "__main__":
    prepare_data()
