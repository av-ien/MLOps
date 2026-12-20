"""Validate Helm chart rendering and environment configuration."""

import json
import subprocess
from pathlib import Path
from typing import Any

import yaml

CHART = "helm/wine-mlops"


def render(
    values: str,
    *overrides: str,
) -> list[dict[str, Any]]:
    """Render Helm templates with environment-specific values."""
    output = subprocess.check_output(
        [
            "helm",
            "template",
            "wine-helm",
            CHART,
            "--namespace",
            "helm-test",
            "-f",
            f"{CHART}/{values}",
            *overrides,
        ],
        text=True,
    )

    return [document for document in yaml.safe_load_all(output) if document]


def find_resource(
    resources: list[dict[str, Any]],
    kind: str,
    name: str,
) -> dict[str, Any]:
    """Find a rendered Kubernetes resource."""
    return next(
        resource
        for resource in resources
        if resource["kind"] == kind and resource["metadata"]["name"] == name
    )


def main() -> None:
    """Verify Helm chart configuration."""
    stage = render("values-stage.yaml")
    production = render("values-production.yaml")

    assert len(stage) == 4
    assert len(production) == 8

    stage_api = find_resource(stage, "Deployment", "wine-helm-api")

    production_api = find_resource(production, "Deployment", "wine-helm-api")

    assert stage_api["spec"]["replicas"] == 1
    assert production_api["spec"]["replicas"] == 2

    assert not any(item["kind"] == "PersistentVolumeClaim" for item in stage)

    pvc = find_resource(
        production,
        "PersistentVolumeClaim",
        "wine-helm-mlflow-data",
    )

    assert pvc["spec"]["resources"]["requests"]["storage"] == "2Gi"

    assert pvc["metadata"]["annotations"]["helm.sh/resource-policy"] == "keep"

    stage_config = find_resource(stage, "ConfigMap", "wine-helm-api-config")

    assert stage_config["data"]["LOG_LEVEL"] == "DEBUG"

    production_config = find_resource(production, "ConfigMap", "wine-helm-api-config")

    assert production_config["data"]["LOG_LEVEL"] == "INFO"

    upgraded = render(
        "values-stage.yaml",
        "--set",
        "api.image.tag=v2",
        "--set",
        "api.config.logLevel=WARNING",
        "--set",
        "api.service.type=NodePort",
        "--set",
        "api.config.modelPath=/app/models/container_wine_classifier.onnx",
    )

    deployment = find_resource(upgraded, "Deployment", "wine-helm-api")

    container = deployment["spec"]["template"]["spec"]["containers"][0]

    assert container["image"] == "wine-classifier:v2"

    service = find_resource(upgraded, "Service", "wine-helm-api")

    assert service["spec"]["type"] == "NodePort"
    assert service["spec"]["ports"][0]["nodePort"] == 30081

    upgraded_config = find_resource(upgraded, "ConfigMap", "wine-helm-api-config")

    assert upgraded_config["data"]["LOG_LEVEL"] == "WARNING"
    assert upgraded_config["data"]["MODEL_PATH"].endswith(
        "container_wine_classifier.onnx"
    )

    no_secret = render(
        "values-stage.yaml",
        "--set",
        "api.secret.enabled=false",
    )

    assert len(no_secret) == 3

    assert not any(item["kind"] == "Secret" for item in no_secret)

    existing_claim = render(
        "values-production.yaml",
        "--set",
        "mlflow.persistence.existingClaim=mlflow-data",
    )

    assert len(existing_claim) == 7

    assert not any(item["kind"] == "PersistentVolumeClaim" for item in existing_claim)

    mlflow = find_resource(
        existing_claim,
        "Deployment",
        "wine-helm-mlflow",
    )

    volumes = mlflow["spec"]["template"]["spec"]["volumes"]

    assert any(
        volume.get("persistentVolumeClaim", {}).get("claimName") == "mlflow-data"
        for volume in volumes
    )

    report = {
        "stage_resources": len(stage),
        "production_resources": len(production),
        "stage_replicas": 1,
        "production_replicas": 2,
        "conditional_mlflow_verified": True,
        "conditional_secret_verified": True,
        "existing_pvc_verified": True,
        "new_pvc_verified": True,
        "pvc_retention_annotation_verified": True,
        "image_override_verified": True,
        "config_override_verified": True,
        "nodeport_verified": True,
        "chart_validation_passed": True,
    }

    Path("reports/helm_chart_validation.json").write_text(
        json.dumps(report, indent=4) + "\n"
    )

    print(json.dumps(report, indent=4))
    print("Helm chart validation: PASSED")


if __name__ == "__main__":
    main()
