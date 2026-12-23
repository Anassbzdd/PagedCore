"""Prepare fresh Kaggle environments and execute the paired preflight."""

import argparse
import contextlib
import csv
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIN_INSTALL_FREE_BYTES = 1024**3
GPU_CHECK = r"""
import importlib.metadata as md
import json, sys, torch, transformers
assert torch.cuda.device_count() == 1
p = torch.cuda.get_device_properties(0)
assert (p.major, p.minor) == (7, 5) and 'T4' in p.name
assert str(p.uuid).lower().removeprefix('gpu-') == sys.argv[1].lower().removeprefix('gpu-')
print(json.dumps(dict(python=sys.version, python_version=sys.version.split()[0],
    torch=torch.__version__, cuda=torch.version.cuda, transformers=transformers.__version__,
    gpu=p.name, uuid=str(p.uuid), capability=[p.major,p.minor],
    packages={d.metadata['Name'].lower().replace('_','-'):d.version for d in md.distributions()})))
"""


def clean_environment(inherited, index, cache, library):
    prefixes = (
        "PAGEDCORE_",
        "VLLM_",
        "UV_",
        "HF_",
        "HUGGINGFACE_",
        "HUGGING_FACE_",
        "TRANSFORMERS_",
        "TORCH_",
        "PYTORCH_",
        "CUDA_",
        "CUBLAS_",
        "NCCL_",
        "TRITON_",
        "FLASHINFER_",
    )
    removed = {
        "VIRTUAL_ENV",
        "PYTHONPATH",
        "PYTHONHOME",
        "LD_PRELOAD",
        "LIBRARY_PATH",
        "LD_LIBRARY_PATH",
        "NVCC_APPEND_FLAGS",
        "NVCC_PREPEND_FLAGS",
    }
    env = {k: v for k, v in inherited.items() if not k.startswith(prefixes) and k not in removed}
    overrides = {
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": index,
        "HF_HOME": str(cache),
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "VLLM_NO_USAGE_STATS": "1",
        "VLLM_LOGGING_LEVEL": "INFO",
        "VLLM_CACHE_ROOT": str(cache.parent / "vllm-cache"),
        "UV_CACHE_DIR": str(cache.parent / "uv-cache"),
        "LIBRARY_PATH": str(library),
        "LD_LIBRARY_PATH": f"{library}:/usr/local/nvidia/lib64:/usr/local/cuda/lib64",
    }
    return {**env, **overrides}, overrides


def expected_packages(path):
    packages = {}
    for line in path.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        if line.startswith("vllm @"):
            packages["vllm"] = "0.21.0"
        else:
            name, version = line.split("==")
            packages[name.lower().replace("_", "-")] = version
    return packages


def prepare(output, workspace, uv):
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "failed",
        "stage": "host",
        "host": platform.platform(),
        "protocol": "kaggle-wheel-084-v1",
        "environment_overrides": {},
    }

    def save_report():
        (output / "setup.json").write_text(json.dumps(report, indent=2) + "\n")

    def check_space(stage):
        usage = shutil.disk_usage(workspace)
        report.setdefault("disk_space", {})[stage] = {
            "total_bytes": usage.total,
            "free_bytes": usage.free,
        }
        save_report()
        print(f"Disk space before {stage}: {usage.free / 1024**3:.1f} GiB free", flush=True)
        if usage.free < MIN_INSTALL_FREE_BYTES:
            raise RuntimeError("Insufficient disk space for installation")

    def run(label, command, *, env=None, cwd=ROOT, timeout=1800):
        command = list(map(str, command))
        print(f"Running {label}", flush=True)
        returncode = None
        try:
            with (output / f"{label}.log").open("w", encoding="utf-8") as log:
                process = subprocess.Popen(
                    command,
                    cwd=cwd,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    text=True,
                    start_new_session=True,
                )
                try:
                    returncode = process.wait(timeout=timeout)
                except BaseException:
                    # Give the runner time to finish its own server-group cleanup.
                    try:
                        os.killpg(process.pid, signal.SIGINT)
                        process.wait(timeout=100)
                    except (ProcessLookupError, subprocess.TimeoutExpired):
                        with contextlib.suppress(ProcessLookupError):
                            os.killpg(process.pid, signal.SIGKILL)
                        process.wait(timeout=10)
                    raise
        finally:
            with (output / "commands.jsonl").open("a", encoding="utf-8") as log:
                log.write(
                    json.dumps(
                        {"label": label, "argv": command, "cwd": str(cwd), "returncode": returncode}
                    )
                    + "\n"
                )
        if returncode:
            raise RuntimeError("Preflight command failed; inspect its retained log")
        return (output / f"{label}.log").read_text()

    try:
        if sys.platform != "linux" or platform.machine() != "x86_64":
            raise RuntimeError("This preflight requires Linux x86-64 and one T4")
        inventory = run(
            "gpu-inventory",
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,name,driver_version,memory.total,memory.used",
                "--format=csv,noheader,nounits",
            ],
            timeout=30,
        )
        rows = [[value.strip() for value in row] for row in csv.reader(inventory.splitlines())]
        target = next((row for row in rows if "T4" in row[2] and int(row[5]) <= 32), None)
        if target is None:
            raise RuntimeError("No idle T4; restart the Kaggle session")
        index, gpu, name, driver, total, used = target
        report["gpu"] = {
            "index": index,
            "uuid": gpu,
            "name": name,
            "driver": driver,
            "total_mib": int(total),
            "initial_used_mib": int(used),
        }
        print(f"Selected {name} {gpu}; preparing fresh environments", flush=True)
        library = workspace / "cuda-driver-link"
        library.mkdir()
        libraries = run(
            "driver-libraries", [shutil.which("ldconfig") or "/usr/sbin/ldconfig", "-p"]
        )
        match = re.search(r"libcuda\.so\.1\s+\(.*?x86-64.*?\)\s+=>\s+(\S+)", libraries)
        candidates = ([Path(match[1])] if match else []) + [
            Path(d) / "libcuda.so.1"
            for d in ("/usr/local/nvidia/lib64", "/usr/lib/x86_64-linux-gnu")
        ]
        actual = next((p.resolve() for p in candidates if p.is_file()), None)
        if actual is None or "stubs" in actual.parts:
            raise RuntimeError("Real NVIDIA driver library was not found")
        (library / "libcuda.so").symlink_to(actual)
        report["driver_library"] = str(actual)
        env, overrides = clean_environment(os.environ, index, workspace / "hf", library)
        report["environment_overrides"] = overrides
        probe = workspace / "cuda-link.cpp"
        probe.write_text('extern "C" int cuInit(unsigned int); int probe(){return cuInit(0); }\n')
        run(
            "driver-link",
            [
                "c++",
                "-shared",
                "-fPIC",
                probe,
                "-Wl,--no-undefined",
                "-lcuda",
                "-o",
                workspace / "cuda-link.so",
            ],
            env=env,
        )
        run("compiler-version", ["c++", "--version"], env=env)
        nvcc = shutil.which("nvcc", path=env.get("PATH"))
        report["nvcc"] = nvcc
        if nvcc is not None:
            run("cuda-toolchain-version", [nvcc, "--version"], env=env)
        installer = run("uv-version", [uv, "--version"], env=env).strip()
        if not installer.startswith("uv 0.11.27 "):
            raise RuntimeError("Unexpected uv installer version")
        report["uv"] = installer
        pc, vl = workspace / "pagedcore-env", workspace / "vllm-env"
        report["stage"] = "environment_installation"
        save_report()
        check_space("pagedcore_install")
        run(
            "pagedcore-install",
            [
                uv,
                "sync",
                "--frozen",
                "--extra",
                "cuda",
                "--extra",
                "dev",
                "--no-default-groups",
                "--no-editable",
                "--link-mode",
                "hardlink",
                "--python",
                "3.11.15",
            ],
            env={**env, "UV_PROJECT_ENVIRONMENT": str(pc)},
        )
        run("pagedcore-cache-clean", [uv, "cache", "clean"], env=env)
        check_space("vllm_install")
        run("vllm-create", [uv, "venv", "--python", "3.12.3", vl], env=env)
        lock = ROOT / "benchmarks/environments/vllm-cu129.txt"
        run(
            "vllm-install",
            [
                uv,
                "pip",
                "sync",
                "--python",
                vl / "bin/python",
                "--require-hashes",
                "--only-binary",
                ":all:",
                "--link-mode",
                "hardlink",
                "--torch-backend",
                "cu129",
                lock,
            ],
            env=env,
        )
        run("vllm-cache-clean", [uv, "cache", "clean"], env=env)
        check_space("preflight")
        report["lock_sha256"] = {
            "pagedcore": sha256((ROOT / "uv.lock").read_bytes()).hexdigest(),
            "vllm": sha256(lock.read_bytes()).hexdigest(),
        }
        for label, location, version, torch_version, cuda in (
            ("pagedcore", pc, "3.11.15", "2.7.1+cu126", "12.6"),
            ("vllm", vl, "3.12.3", "2.11.0+cu129", "12.9"),
        ):
            run(
                f"{label}-dependency-check",
                [uv, "pip", "check", "--python", location / "bin/python"],
                env=env,
            )
            text = run(
                f"{label}-versions", [location / "bin/python", "-c", GPU_CHECK, gpu], env=env
            )
            versions = json.loads(text)
            (output / f"{label}-versions.json").write_text(json.dumps(versions, indent=2) + "\n")
            if (
                versions["python_version"] != version
                or versions["torch"] != torch_version
                or versions["cuda"] != cuda
            ):
                raise RuntimeError("Runtime version differs from the frozen candidate")
            if label == "vllm" and versions["packages"] != expected_packages(
                ROOT / "benchmarks/environments/vllm-cu129.in"
            ):
                raise RuntimeError("Installed vLLM inventory differs from the frozen candidate")
            run(
                f"{label}-packages",
                [uv, "pip", "freeze", "--python", location / "bin/python"],
                env=env,
            )
        report["stage"] = "paired_preflight"
        save_report()
        run(
            "paired-preflight",
            [
                pc / "bin/python",
                "-u",
                "-m",
                "scripts.comparison_preflight",
                "--output",
                output,
                "--pagedcore-env",
                pc,
                "--vllm-env",
                vl,
                "--gpu-uuid",
                gpu,
                "--baseline-bytes",
                str(int(used) * 1024**2),
            ],
            env={**env, "PYTHONPATH": str(ROOT)},
            timeout=3600,
        )
        result = json.loads((output / "report.json").read_text())
        if result["status"] != "passed":
            raise RuntimeError("Paired preflight did not pass")
        report.update(status="passed", stage="complete")
    except BaseException as error:
        report["error_type"] = type(error).__name__
        raise
    finally:
        save_report()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--uv", type=Path, required=True)
    args = parser.parse_args()
    try:
        prepare(args.output, args.workspace, args.uv)
    except Exception:
        print("Setup or paired preflight failed. Inspect the evidence archive.", flush=True)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
