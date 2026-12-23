"""Collect idle-memory observations from an existing, verified Kaggle preflight run."""

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

RETURNED_SNAPSHOT = "df3cbc6c0ef2dd1d455c6d3279c534e5c04041d5667327e37c4d52abb6324b99"

PROBE = r"""
import importlib.metadata as md
import json, os, subprocess, sys, time
from pathlib import Path
import pynvml

gpu, mode = sys.argv[1:3]
pynvml.nvmlInit()
handle = pynvml.nvmlDeviceGetHandleByUUID(gpu)

def sample(stage):
    row = {"stage": stage, "at": time.monotonic(), "observer_pid": os.getpid()}
    row["observer_namespace_pids"] = next(([int(v) for v in line.split()[1:]]
        for line in Path("/proc/self/status").read_text().splitlines() if line.startswith("NSpid:")), [])
    torch = sys.modules.get("torch")
    row["torch_cuda_initialized"] = None if torch is None else torch.cuda.is_initialized()
    for label, version in (("legacy_memory", None), ("v2_memory", pynvml.nvmlMemory_v2)):
        try:
            info = pynvml.nvmlDeviceGetMemoryInfo(handle, version=version)
            row[label] = {key: int(getattr(info, key)) for key in ("total", "free", "used", "reserved")
                          if hasattr(info, key)}
        except Exception as error:
            row[label] = {"error_type": type(error).__name__}
    try:
        row["compute_processes"] = [{"pid": int(p.pid), "used_bytes": p.usedGpuMemory}
                                    for p in pynvml.nvmlDeviceGetComputeRunningProcesses(handle)]
    except Exception as error:
        row["process_query_error_type"] = type(error).__name__
    query = subprocess.run(["nvidia-smi", "-i", gpu, "--query-gpu=memory.used,memory.total",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
    if query.returncode == 0:
        row["nvidia_smi_mib"] = [int(value.strip()) for value in query.stdout.strip().split(",")]
    else:
        row["nvidia_smi_returncode"] = query.returncode
    query = subprocess.run(["nvidia-smi", "-i", gpu, "--query-compute-apps=pid,used_memory",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
    if query.returncode == 0:
        row["nvidia_smi_compute_processes"] = [line.strip().split(",") for line in query.stdout.splitlines() if line.strip()]
    else:
        row["nvidia_smi_process_returncode"] = query.returncode
    print(json.dumps(row, allow_nan=False), flush=True)

try:
    sample("before_imports")
    if mode == "imports":
        import torch
        sample("after_torch")
        import transformers
        sample("after_transformers")
        import pagedcore.service
        sample("after_service")
        from scripts.comparison_preflight import load_workloads
        sample("after_preflight_import")
        workloads = load_workloads()
        sample("after_workload_tokenization")
        packages = {d.metadata['Name'].lower().replace('_','-'):d.version for d in md.distributions()}
        print(json.dumps({"stage": "inventory", "packages": packages,
                          "workload_counts": {name:len(rows) for name,(rows,_) in workloads.items()}}), flush=True)
    else:
        for index in range(3):
            time.sleep(0.5)
            sample(f"idle_{index}")
except Exception as error:
    print(json.dumps({"stage": "probe_error", "error_type": type(error).__name__}), flush=True)
    raise SystemExit(1) from None
finally:
    pynvml.nvmlShutdown()
"""


def verify_source(run_root):
    snapshot = (run_root / "source-snapshot.zip").read_bytes()
    if hashlib.sha256(snapshot).hexdigest() != RETURNED_SNAPSHOT:
        raise RuntimeError("Existing run does not match the returned source snapshot")
    with ZipFile(io.BytesIO(snapshot)) as archive:
        identity = json.loads(archive.read("source-identity.json"))
        for name, digest in identity["sha256"].items():
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise RuntimeError("Invalid retained source path")
            if hashlib.sha256((run_root / "source" / name).read_bytes()).hexdigest() != digest:
                raise RuntimeError("Existing source has changed since the returned run")
    return identity


def diagnose(run_root, working):
    working.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="pagedcore-idle-diagnostic-", dir=working))
    report = {
        "status": "failed",
        "purpose": "idle diagnostic only; no server execution",
        "returned_source_snapshot_sha256": RETURNED_SNAPSHOT,
        "existing_run": str(run_root),
        "notebook_pid": os.getpid(),
    }
    try:
        identity = verify_source(run_root)
        (output / "source-identity.json").write_text(json.dumps(identity, indent=2) + "\n")
        setup = json.loads((run_root / "evidence/setup.json").read_text())
        report["gpu_uuid"] = setup["gpu"]["uuid"]
        sys.path.insert(0, str(run_root / "source"))
        from scripts.prepare_comparison import clean_environment

        env, overrides = clean_environment(
            os.environ, setup["gpu"]["index"], run_root / "hf", run_root / "cuda-driver-link"
        )
        env.update(PYTHONPATH=str(run_root / "source"), HF_HUB_OFFLINE="1")
        report["environment_overrides"] = {**overrides, "HF_HUB_OFFLINE": "1"}
        python = run_root / "pagedcore-env/bin/python"
        if not python.is_file():
            raise RuntimeError(
                "Original environment is unavailable; use the original Kaggle session"
            )
        (output / "probe.py").write_text(PROBE)
        commands = []
        for label, mode in (
            ("before", "observe"),
            ("imports", "imports"),
            ("after_exit", "observe"),
        ):
            command = [str(python), "-u", "-c", PROBE, setup["gpu"]["uuid"], mode]
            print(f"Collecting {label} observations", flush=True)
            completed = subprocess.run(
                command,
                cwd=run_root / "source",
                env=env,
                capture_output=True,
                text=True,
                timeout=180,
            )
            (output / f"{label}.jsonl").write_text(completed.stdout)
            (output / f"{label}-stderr.log").write_text(completed.stderr)
            commands.append({"argv": command, "returncode": completed.returncode})
            (output / "commands.json").write_text(json.dumps(commands, indent=2) + "\n")
            if completed.returncode:
                raise RuntimeError("Idle diagnostic subprocess failed")
            if mode == "imports":
                rows = [json.loads(line) for line in completed.stdout.splitlines()]
                inventory = next(row for row in rows if row["stage"] == "inventory")
                expected = json.loads((run_root / "evidence/pagedcore-versions.json").read_text())
                if inventory["packages"] != expected["packages"]:
                    raise RuntimeError("Original PagedCore environment inventory has changed")
        report["status"] = "collected"
    except Exception as error:
        report["error_type"] = type(error).__name__
    finally:
        (output / "diagnostic.json").write_text(json.dumps(report, indent=2) + "\n")
        checks = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(output.iterdir())
            if p.is_file()
        }
        (output / "checksums.json").write_text(json.dumps(checks, indent=2) + "\n")
        archive_path = working / (output.name + ".zip")
        with ZipFile(archive_path, "w", ZIP_DEFLATED) as archive:
            for path in sorted(output.iterdir()):
                if path.is_file():
                    archive.write(path, path.name)
        print("Diagnostic status:", report["status"], flush=True)
        print("Return this diagnostic ZIP:", archive_path, flush=True)
    return archive_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--working", type=Path, default=Path("/kaggle/working"))
    args = parser.parse_args()
    diagnose(args.run_root, args.working)


if __name__ == "__main__":
    main()
