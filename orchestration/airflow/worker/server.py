"""Internal HTTP worker for predefined ML pipeline operations."""

import json
import re
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

WORKSPACE = Path("/workspace")

OPERATIONS = {
    "download": [
        sys.executable,
        "-m",
        "mlops.download_data",
    ],
    "prepare": [
        sys.executable,
        "-m",
        "mlops.prepare",
    ],
    "train": [
        sys.executable,
        "-m",
        "mlops.train_torch",
    ],
    "evaluate": [
        sys.executable,
        "-m",
        "mlops.evaluate_torch",
    ],
    "export": [
        sys.executable,
        "/worker/export_model.py",
    ],
}


class WorkerHandler(BaseHTTPRequestHandler):
    """Handle internal ML pipeline requests."""

    def respond(
        self,
        status: int,
        payload: dict[str, Any],
    ) -> None:
        """Return a JSON response."""
        body = json.dumps(payload).encode()

        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        """Expose a worker health endpoint."""
        if self.path == "/health":
            self.respond(
                200,
                {
                    "status": "healthy",
                    "service": "wine-ml-worker",
                },
            )
        else:
            self.respond(404, {"error": "Not found"})

    def do_POST(self) -> None:
        """Execute a predefined pipeline operation."""
        operation = self.path.strip("/")

        if operation not in OPERATIONS:
            self.respond(404, {"error": "Unknown operation"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))

            if not 0 < length <= 4096:
                raise ValueError("Invalid request length")

            payload = json.loads(self.rfile.read(length))
            run_key = payload["run_key"]

            if not isinstance(run_key, str) or not re.fullmatch(
                r"[a-f0-9]{64}", run_key
            ):
                raise ValueError("Invalid run key")

        except (ValueError, KeyError, TypeError):
            self.respond(400, {"error": "Invalid request"})
            return

        run_directory = WORKSPACE / "runs" / run_key
        run_directory.mkdir(parents=True, exist_ok=True)

        print(
            f"Running {operation} for {run_key}",
            flush=True,
        )

        try:
            subprocess.run(
                OPERATIONS[operation],
                cwd=run_directory,
                check=True,
                timeout=300,
            )

            result = {
                "status": "success",
                "operation": operation,
                "run_key": run_key,
                "workspace": str(run_directory),
            }

            if operation == "evaluate":
                result["metrics"] = json.loads(
                    (run_directory / "reports/torch_metrics.json").read_text()
                )

            if operation == "export":
                result["validation"] = json.loads(
                    (run_directory / "reports/onnx_validation.json").read_text()
                )

            self.respond(200, result)

        except (
            subprocess.SubprocessError,
            OSError,
            ValueError,
        ) as error:
            print(str(error), flush=True)

            self.respond(
                500,
                {
                    "status": "failed",
                    "operation": operation,
                    "error": str(error),
                },
            )


def main() -> None:
    """Start the internal ML worker."""
    server = HTTPServer(
        ("0.0.0.0", 9000),
        WorkerHandler,
    )

    print("ML Worker listening on port 9000", flush=True)

    server.serve_forever()


if __name__ == "__main__":
    main()
