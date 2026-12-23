"""Bundle exact source and frozen environments into a standalone Kaggle notebook."""

import argparse
import base64
import io
import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]

BOOTSTRAP = r"""
import base64
import hashlib
import io
import json
import os
import signal
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile
from IPython.display import FileLink, display

# SOURCE_CONSTANTS

working = Path(os.environ.get("PAGEDCORE_EVIDENCE_WORKDIR", "/kaggle/working")).resolve()
working.mkdir(parents=True, exist_ok=True)
run_root = Path(tempfile.mkdtemp(prefix="pagedcore-comparison-", dir=working))
evidence = run_root / "evidence"
evidence.mkdir()
source = run_root / "source"
status = {"status": "failed", "stage": "source_verification"}
try:
    payload = base64.b64decode(PAYLOAD)
    if hashlib.sha256(payload).hexdigest() != SNAPSHOT_SHA256:
        raise RuntimeError("Source snapshot checksum mismatch")
    (run_root / "source-snapshot.zip").write_bytes(payload)
    with ZipFile(io.BytesIO(payload)) as archive:
        for name in archive.namelist():
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise RuntimeError("Invalid source snapshot path")
        archive.extractall(source)
    identity = json.loads((source / "source-identity.json").read_text())
    for name, digest in identity["sha256"].items():
        if hashlib.sha256((source / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError("Source file checksum mismatch")
    (evidence / "source-identity.json").write_text(json.dumps(identity, indent=2) + "\n")
    status["source_snapshot_sha256"] = SNAPSHOT_SHA256
    status["stage"] = "bootstrap_installation"
    installer = run_root / "installer"
    bootstrap = [sys.executable, "-m", "pip", "--isolated", "install", "--no-cache-dir", "--require-hashes",
                 "--only-binary", ":all:", "--target", str(installer), "-r",
                 str(source / "benchmarks/environments/uv-bootstrap.txt")]
    (evidence / "bootstrap-command.json").write_text(json.dumps(bootstrap) + "\n")
    with (evidence / "bootstrap.log").open("w") as log:
        subprocess.run(bootstrap, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=300)
    uv = installer / "bin/uv"
    if not uv.is_file():
        raise RuntimeError("Pinned uv executable was not installed")
    status["stage"] = "setup_and_preflight"
    command = [sys.executable, "-u", "-m", "scripts.prepare_comparison", "--output",
               str(evidence), "--workspace", str(run_root), "--uv", str(uv)]
    (evidence / "setup-command.json").write_text(json.dumps(command) + "\n")
    # The notebook kernel never imports torch or creates a CUDA context.
    with (evidence / "notebook.log").open("w", buffering=1) as log:
        process = subprocess.Popen(command, cwd=source, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, start_new_session=True)
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
            if process.wait():
                raise RuntimeError("Paired preflight failed; inspect retained evidence")
        except BaseException:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGINT)
                    process.wait(timeout=130)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait(timeout=10)
            raise
    report = json.loads((evidence / "report.json").read_text())
    status.update(status=report["status"], stage="complete")
except BaseException as error:
    # Keep only the exception class; request content must not enter diagnostics.
    status["error_type"] = type(error).__name__
finally:
    # Release only this run's temporary installations before writing the ZIP,
    # including when an install exhausted the filesystem.
    for name in ("pagedcore-env", "vllm-env", "uv-cache", "hf", "vllm-cache", "installer"):
        temporary = run_root / name
        if temporary.is_dir() and not temporary.is_symlink():
            try:
                shutil.rmtree(temporary)
            except OSError as error:
                print(f"Could not clean {name}: {type(error).__name__}", flush=True)
    (evidence / "notebook-status.json").write_text(json.dumps(status, indent=2) + "\n")
    checks = {p.relative_to(run_root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(evidence.rglob("*")) if p.is_file()}
    snapshot = run_root / "source-snapshot.zip"
    if snapshot.is_file():
        checks["source-snapshot.zip"] = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    (run_root / "checksums.json").write_text(json.dumps(checks, indent=2) + "\n")
    archive_path = working / (run_root.name + ".zip")
    with ZipFile(archive_path, "w", compression=8) as archive:
        for path in sorted(evidence.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(run_root))
        for path in (snapshot, run_root / "checksums.json"):
            if path.is_file():
                archive.write(path, path.name)
    print("Preflight status:", status["status"], flush=True)
    print("Download the evidence ZIP:", archive_path, flush=True)
    display(FileLink(str(archive_path)))
if status["status"] != "passed":
    raise RuntimeError("Preflight did not pass. Return the evidence ZIP for review.")
"""


def build(output):
    paths = [
        ROOT / name
        for name in ("pyproject.toml", "uv.lock", ".python-version", "README.md", "LICENSE")
    ]
    for directory in ("src", "benchmarks", "scripts", "tests/fixtures"):
        paths.extend(
            p
            for p in (ROOT / directory).rglob("*")
            if p.is_file()
            and "__pycache__" not in p.parts
            and p.suffix in (".py", ".json", ".jsonl", ".txt", ".in", ".typed")
        )
    paths.extend(ROOT / "docs" / name for name in ("SPEC.md", "DESIGN.md", "VALIDATION_PLAN.md"))
    files = {
        p.relative_to(ROOT).as_posix(): p.read_bytes().replace(b"\r\n", b"\n")
        for p in sorted(set(paths))
    }
    identity = {
        "base_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "working_tree_dirty": bool(
            subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()
        ),
        "attribution": "Exact retained source snapshot; base commit alone does not identify modified files",
        "sha256": {name: sha256(data).hexdigest() for name, data in files.items()},
    }
    files["source-identity.json"] = (json.dumps(identity, indent=2) + "\n").encode()
    buffer = io.BytesIO()
    with ZipFile(buffer, "w", ZIP_DEFLATED, compresslevel=9) as archive:
        for name, data in files.items():
            info = ZipInfo(name, date_time=(2026, 12, 23, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            archive.writestr(info, data)
    payload = buffer.getvalue()
    constants = f"PAYLOAD = {base64.b64encode(payload).decode()!r}\nSNAPSHOT_SHA256 = {sha256(payload).hexdigest()!r}"
    code = BOOTSTRAP.replace("# SOURCE_CONSTANTS", constants)
    intro = (
        "# Official paired T4 compatibility preflight\n\n"
        "Enable Internet and select a T4 accelerator in a fresh Kaggle session. Run the code cell once. "
        "The notebook includes the exact source and creates two fresh environments; no GitHub push is required. "
        "Allow roughly 30-60 minutes for installation, compilation and generation. "
        "It checks the pinned vLLM 0.21.0 wheel at 0.84 and the existing absolute 90% memory ceiling.\n\n"
        "Return the final evidence ZIP even on failure. A pass covers compatibility and these finite memory probes; "
        "it does not close model quality or official comparative measurement gates. "
        "Memory samples are taken every 50 ms; missing reads or gaps above 250 ms prevent an automatic pass. "
        "Both workload lengths are streamed and all 200 prompt ID mappings are checked.\n"
    )
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
        },
        "cells": [
            {
                "cell_type": "markdown",
                "id": "instructions",
                "metadata": {},
                "source": intro.splitlines(True),
            },
            {
                "cell_type": "code",
                "id": "paired-preflight",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": code.splitlines(True),
            },
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
    for command in (
        [sys.executable, "-m", "ruff", "check", "--fix", "--unsafe-fixes", "--quiet", str(output)],
        [sys.executable, "-m", "ruff", "format", "--quiet", str(output)],
    ):
        subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True)
    print(f"Wrote {output}; source snapshot {sha256(payload).hexdigest()}")


def build_idle(output):
    helper = (ROOT / "scripts/diagnose_comparison_idle.py").read_text(encoding="utf-8")
    helper = helper.split("\n", 1)[1]
    helper = helper.rsplit('\nif __name__ == "__main__":', 1)[0]
    code = (
        "from IPython.display import FileLink, display\n"
        + helper
        + "\narchive_path = diagnose(Path('/kaggle/working/pagedcore-comparison-q9dr7qjv'), "
        "Path('/kaggle/working'))\ndisplay(FileLink(str(archive_path)))\n"
    )
    intro = (
        "# Diagnose the pre-launch idle check\n\n"
        "Use the same Kaggle session that produced pagedcore-comparison-q9dr7qjv.zip. "
        "Run the code cell once and return its diagnostic ZIP. It verifies the original source, "
        "uses the existing PagedCore environment, and compares NVML memory/process observations "
        "with nvidia-smi before imports, after individual imports/tokenization, and after the child exits. "
        "It installs nothing and starts no model server. No memory threshold is changed. "
        "If the old session is gone, it exports a failure report instead of reinstalling. "
        "This is diagnostic evidence and cannot pass P10.1.\n"
    )
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
        },
        "cells": [
            {
                "cell_type": "markdown",
                "id": "instructions",
                "metadata": {},
                "source": intro.splitlines(True),
            },
            {
                "cell_type": "code",
                "id": "idle-diagnostic",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": code.splitlines(True),
            },
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
    for command in (
        [sys.executable, "-m", "ruff", "check", "--fix", "--unsafe-fixes", "--quiet", str(output)],
        [sys.executable, "-m", "ruff", "format", "--quiet", str(output)],
    ):
        subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True)
    print(f"Wrote {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--idle-diagnostic", action="store_true")
    args = parser.parse_args()
    if args.idle_diagnostic:
        build_idle(args.output or ROOT / "notebooks/comparison_idle_diagnostic_kaggle.ipynb")
    else:
        build(args.output or ROOT / "notebooks/comparison_preflight_kaggle.ipynb")
