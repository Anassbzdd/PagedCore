"""Exercise both installed service entry points on one Linux T4."""

import hashlib
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GPU_CHECK = """
import torch
assert torch.cuda.device_count() == 1
gpu = torch.cuda.get_device_properties(0)
assert 'T4' in gpu.name.split()
assert torch.version.cuda == '12.6'
print(gpu.name, gpu.uuid, torch.__version__, torch.version.cuda)
"""


def command(*args: str, env: dict[str, str] | None = None) -> str:
    return subprocess.check_output(args, cwd=ROOT, env=env, text=True).strip()


def request(port: int, path: str, body: dict | None = None) -> tuple[int, str, bytes]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        if body is None:
            connection.request("GET", path)
        else:
            connection.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        response = connection.getresponse()
        return response.status, response.headers.get_content_type(), response.read(16_385)
    finally:
        connection.close()


def check_service(port: int, running: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        if not running():
            raise RuntimeError("Service exited before becoming ready")
        try:
            if request(port, "/readyz")[0] == 200:
                break
        except OSError:
            pass
        time.sleep(1)
    else:
        raise RuntimeError("Model did not become ready within ten minutes")

    assert request(port, "/healthz")[0] == 200
    status, _, metrics = request(port, "/metrics")
    assert status == 200
    initial = json.loads(metrics)
    assert initial["accepted_requests"] == 0 and initial["kv_cache"]["total_blocks"] > 0
    status, content_type, stream = request(
        port, "/v1/generate", {"prompt": "Hello", "max_new_tokens": 1, "ignore_eos": True}
    )
    assert (status, content_type) == (200, "text/event-stream")
    assert len(stream) <= 16_384 and stream.endswith(b"\n\n")
    token_frame, done_frame = stream.strip().split(b"\n\n")
    token_event, token_data = token_frame.splitlines()
    done_event, done_data = done_frame.splitlines()
    assert token_event == b"event: token" and done_event == b"event: done"
    assert token_data.startswith(b"data: ") and done_data.startswith(b"data: ")
    token, done = json.loads(token_data[6:]), json.loads(done_data[6:])
    assert token["index"] == 0 and type(token["token_id"]) is int
    assert token["request_id"] and token["request_id"] == done["request_id"]
    assert done["output_tokens"] == 1 and done["finish_reason"] == "length"


def direct(port: int, gpu: str, log: Path, report: dict) -> None:
    with tempfile.TemporaryDirectory(prefix="pagedcore-direct-") as directory:
        root = Path(directory)
        env = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith(("HF_", "TRANSFORMERS_", "PAGEDCORE_"))
            and key
            not in {
                "PYTHONPATH",
                "VIRTUAL_ENV",
                "HUGGINGFACE_HUB_CACHE",
                "PYTORCH_TRANSFORMERS_CACHE",
                "PYTORCH_PRETRAINED_BERT_CACHE",
            }
        }
        env.update(
            UV_PROJECT_ENVIRONMENT=str(root / "venv"),
            HF_HOME=str(root / "hf"),
            CUDA_VISIBLE_DEVICES=gpu,
        )
        subprocess.run(
            ["uv", "sync", "--frozen", "--extra", "cuda", "--no-default-groups", "--no-editable"],
            cwd=ROOT,
            env=env,
            check=True,
        )
        python = str(root / "venv/bin/python")
        cli = str(root / "venv/bin/pagedcore")
        report["gpu"] = command(python, "-c", GPU_CHECK, env=env)
        report["environment"] = json.loads(command(cli, "env", env=env))
        with log.open("w") as output:
            server = subprocess.Popen(
                [cli, "serve", "--host", "127.0.0.1", "--port", str(port)],
                cwd=root,
                env=env,
                stdout=output,
                stderr=subprocess.STDOUT,
            )
            try:
                check_service(port, lambda: server.poll() is None)
            finally:
                if server.poll() is None:
                    server.terminate()
                try:
                    report["exit_code"] = server.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
                    raise
        assert report["exit_code"] in (0, -signal.SIGTERM)
        assert "Application shutdown complete." in log.read_text()


def docker(port: int, gpu: str, log: Path, report: dict) -> None:
    name = f"pagedcore-smoke-{os.getpid()}"
    image = f"{name}:local"
    try:
        subprocess.run(
            ["docker", "build", "--platform", "linux/amd64", "-t", image, "."],
            cwd=ROOT,
            check=True,
        )
        report["image"] = command("docker", "image", "inspect", "--format", "{{.Id}}", image)
        gpu_args = ("--gpus", f"device={gpu}")
        report["gpu"] = command(
            "docker", "run", "--rm", *gpu_args, image, "python", "-c", GPU_CHECK
        )
        report["environment"] = json.loads(
            command("docker", "run", "--rm", *gpu_args, image, "pagedcore", "env")
        )
        container = command(
            "docker",
            "create",
            *gpu_args,
            "--publish",
            f"127.0.0.1:{port}:8000",
            "--mount",
            "type=volume,target=/var/cache/huggingface",
            image,
        )
        try:
            command("docker", "start", container)
            check_service(
                port,
                lambda: (
                    command("docker", "inspect", "--format", "{{.State.Running}}", container)
                    == "true"
                ),
            )
            command("docker", "stop", "--time", "20", container)
            report["exit_code"] = int(
                command("docker", "inspect", "--format", "{{.State.ExitCode}}", container)
            )
            assert report["exit_code"] in (0, 128 + signal.SIGTERM)
        finally:
            with log.open("w") as output:
                subprocess.run(["docker", "logs", container], stdout=output, stderr=output)
            subprocess.run(["docker", "rm", "-fv", container], check=True)
        assert "Application shutdown complete." in log.read_text()
    finally:
        if "image" in report:
            command("docker", "image", "rm", image)


def main() -> int:
    if sys.platform != "linux" or sys.flags.optimize:
        raise SystemExit("Use Linux and run Python without optimization")
    if command("git", "status", "--porcelain"):
        raise SystemExit("Commit the reviewed changes before collecting deployment evidence")
    inventory = command(
        "nvidia-smi",
        "--query-gpu=uuid,name,driver_version,memory.total",
        "--format=csv,noheader,nounits",
    ).splitlines()
    target = next((row for row in inventory if "T4" in row.split(",")[1].split()), None)
    if target is None:
        raise SystemExit("Deployment validation requires an NVIDIA T4")
    gpu = target.split(",")[0].strip()
    now = datetime.now(UTC)
    evidence = ROOT / "results/local" / f"deployment-{now:%Y%m%dT%H%M%SZ}"
    evidence.mkdir(parents=True)
    report = {
        "captured_at": now.isoformat(),
        "revision": command("git", "rev-parse", "HEAD"),
        "lock_sha256": hashlib.sha256((ROOT / "uv.lock").read_bytes()).hexdigest(),
        "target": target,
        "uv": command("uv", "--version"),
        "docker": command("docker", "version", "--format", "{{.Server.Version}}"),
        "paths": {},
    }
    passed = True
    for run in (direct, docker):
        log = evidence / f"{run.__name__}.log"
        result: dict = {"status": "failed"}
        report["paths"][run.__name__] = result
        print(f"Checking {run.__name__} deployment", flush=True)
        try:
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                port = listener.getsockname()[1]
            result["port"] = port
            run(port, gpu, log, result)
            result["status"] = "passed"
        except (
            OSError,
            ValueError,
            AssertionError,
            KeyError,
            RuntimeError,
            http.client.HTTPException,
            subprocess.SubprocessError,
        ) as exc:
            result["error"] = repr(exc)
            print(f"{run.__name__} deployment failed: {exc!r}", file=sys.stderr)
            passed = False
        finally:
            if log.exists():
                result["log"] = log.name
            (evidence / "deployment-smoke.json").write_text(json.dumps(report, indent=2) + "\n")
    print(evidence)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
