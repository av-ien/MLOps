"""MLOps course project: wine classification."""


def main() -> None:
    """Run the dataset exploration."""
    from mlops.data import describe_dataset

    describe_dataset()
