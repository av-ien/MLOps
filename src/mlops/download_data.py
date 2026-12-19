"""Export the Wine dataset to a CSV file."""

from pathlib import Path

import pandas as pd
from sklearn.datasets import load_wine


def download_data() -> None:
    """Load and save the original dataset."""
    dataset = load_wine(as_frame=True)
    frame = pd.DataFrame(dataset.frame)

    output_path = Path("data/raw/wine.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    frame.to_csv(output_path, index=False)

    print(f"Dataset saved to {output_path}")
    print(f"Shape: {frame.shape}")
    print(f"Missing values: {frame.isna().sum().sum()}")


if __name__ == "__main__":
    download_data()
