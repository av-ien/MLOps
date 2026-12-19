from sklearn.datasets import load_wine


def describe_dataset() -> None:
    """Load and describe the Wine dataset."""
    dataset = load_wine(as_frame=True)

    print("Dataset: Wine")
    print(f"Number of samples: {dataset.data.shape[0]}")
    print(f"Number of features: {dataset.data.shape[1]}")
    print(f"Number of classes: {len(dataset.target_names)}")
    print(f"Missing values: {dataset.data.isna().sum().sum()}")

    print("\nFeatures:")
    for feature in dataset.feature_names:
        print(f"- {feature}")


if __name__ == "__main__":
    describe_dataset()
