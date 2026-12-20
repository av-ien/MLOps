"""Verify Kubernetes ConfigMaps and Secret access."""

import json
import subprocess
from pathlib import Path

import yaml


def kubectl_exec(deployment: str, *args: str) -> str:
    """Execute a command inside a Kubernetes deployment."""
    return subprocess.check_output(
        [
            "kubectl",
            "--context",
            "kind-mlops-lite",
            "exec",
            "-n",
            "stage",
            f"deployment/{deployment}",
            "--",
            *args,
        ],
        text=True,
    ).strip()


def main() -> None:
    """Verify application configuration and permissions."""
    expected = {
        "APP_ENV": "stage",
        "APP_NAME": "Wine Classification API",
        "MODEL_PATH": "/app/models/wine_classifier.onnx",
        "LOG_LEVEL": "INFO",
        "MLFLOW_TRACKING_URI": ("http://mlflow.stage.svc.cluster.local:5000"),
    }

    for key, value in expected.items():
        assert kubectl_exec("wine-api", "printenv", key) == value

    config = yaml.safe_load(
        kubectl_exec(
            "wine-api",
            "cat",
            "/etc/wine-api/config/application.yaml",
        )
    )

    assert config["application"]["environment"] == "stage"
    assert config["model"]["input_features"] == 13
    assert config["model"]["output_classes"] == 3

    secret_check = kubectl_exec(
        "wine-api",
        "python",
        "-c",
        """
from pathlib import Path
import os
import stat

directory = Path('/etc/wine-api/secrets')

assert os.getuid() != 0

for name, expected in {
    'api-token': 'hw12-demo-token',
    'service-password': 'hw12-demo-password',
}.items():
    path = directory / name
    assert path.read_text() == expected
    assert stat.S_IMODE(path.stat().st_mode) == 0o440
    assert path.stat().st_gid == 999

print('PASSED')
""",
    )

    assert secret_check == "PASSED"

    mlflow_expected = {
        "MLFLOW_HOST": "0.0.0.0",
        "MLFLOW_PORT": "5000",
        "MLFLOW_BACKEND_STORE_URI": "sqlite:////mlflow/mlflow.db",
        "MLFLOW_ARTIFACTS_DESTINATION": "/mlflow/artifacts",
        "MLFLOW_WORKERS": "1",
    }

    for key, value in mlflow_expected.items():
        assert kubectl_exec("mlflow", "printenv", key) == value

    report = {
        "cluster": "mlops-lite",
        "api_environment_verified": True,
        "configmap_file_verified": True,
        "secret_files_verified": True,
        "non_root_user_verified": True,
        "secret_permissions": "0440",
        "secret_group_id": 999,
        "mlflow_environment_verified": True,
        "configuration_verified": True,
    }

    Path("reports/kubernetes_config_validation.json").write_text(
        json.dumps(report, indent=4) + "\n"
    )

    print(json.dumps(report, indent=4))
    print("Configuration verification: PASSED")


if __name__ == "__main__":
    main()
