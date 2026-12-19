"""Run a series of tracked MLflow experiments."""

import mlflow

from mlops.experiments import run_experiment


def main() -> None:
    """Compare different model hyperparameters."""
    mlflow.set_tracking_uri("http://127.0.0.1:5001")
    mlflow.set_experiment("Wine Classification")

    experiments = [
        ("mlp-baseline", 0.01, 100, 32),
        ("mlp-low-lr", 0.001, 100, 32),
        ("mlp-high-lr", 0.05, 100, 32),
        ("mlp-fewer-epochs", 0.01, 30, 32),
        ("mlp-larger-hidden", 0.01, 100, 64),
    ]

    results = []

    for name, lr, epochs, hidden_size in experiments:
        print(f"\nRunning experiment: {name}")

        metrics = run_experiment(
            run_name=name,
            learning_rate=lr,
            epochs=epochs,
            hidden_size=hidden_size,
        )

        results.append((name, metrics))

    results.sort(
        key=lambda item: item[1]["f1_macro"],
        reverse=True,
    )

    print("\nExperiment results:")
    print(f"{'Experiment':25} {'Accuracy':>10} {'Macro F1':>10}")
    print("-" * 50)

    for name, metrics in results:
        print(f"{name:25} {metrics['accuracy']:10.6f} {metrics['f1_macro']:10.6f}")


if __name__ == "__main__":
    main()
