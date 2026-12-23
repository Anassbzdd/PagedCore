import asyncio
import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from zipfile import ZipFile

import pytest
from scripts import comparison_preflight as preflight
from scripts.build_comparison_notebook import build
from scripts.prepare_comparison import clean_environment, expected_packages

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "used,gap,passed",
    [(900, 0.05, True), (901, 0.05, False), (800, 0.26, False), (None, 0.05, False)],
)
def test_memory_acceptance_checks_absolute_ceiling_and_sampling(used, gap, passed):
    samples = [{"used_bytes": 100, "gap_seconds": None}, {"used_bytes": used, "gap_seconds": gap}]
    verdict = preflight.memory_verdict(samples, 1000, 100)
    assert verdict["passed"] is passed
    assert verdict["baseline_subtracted_peak_bytes"] == (100 if used is None else used) - 100


def test_runtime_environment_removes_hidden_backend_and_memory_overrides(tmp_path):
    env, recorded = clean_environment(
        {
            "PATH": "/bin",
            "PAGEDCORE_KV_POOL_MIB": "1",
            "VLLM_ATTENTION_BACKEND": "other",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "CUDA_VISIBLE_DEVICES": "9",
            "HF_TOKEN": "secret",
            "VIRTUAL_ENV": "old",
            "LD_LIBRARY_PATH": "/cuda/stubs",
        },
        "0",
        tmp_path / "hf",
        tmp_path / "driver",
    )
    assert env["CUDA_VISIBLE_DEVICES"] == "0" and env["PATH"] == "/bin"
    assert (
        not {
            "HF_TOKEN",
            "PAGEDCORE_KV_POOL_MIB",
            "VLLM_ATTENTION_BACKEND",
            "PYTORCH_CUDA_ALLOC_CONF",
            "VIRTUAL_ENV",
        }
        & env.keys()
    )
    assert "stubs" not in env["LD_LIBRARY_PATH"]
    assert "secret" not in json.dumps(recorded)


def test_hash_lock_covers_the_exact_retained_inventory():
    root = Path(__file__).resolve().parents[2]
    inventory = expected_packages(root / "benchmarks/environments/vllm-cu129.in")
    lock = (root / "benchmarks/environments/vllm-cu129.txt").read_text()
    requirements = [
        line
        for line in lock.replace("\\\n", " ").splitlines()
        if line and not line.startswith(("#", "--"))
    ]
    assert len(requirements) == len(inventory) == 186
    for line in requirements:
        name = line.split("==")[0].split(" @")[0]
        assert name in inventory
        assert "--hash=sha256:" in line
        if name != "vllm":
            assert line.startswith(f"{name}=={inventory[name]} ")
    assert "f4a75b1391f44c67dc1ca268f5ffed9f6b7fdbc657c93db64e6892c5d1bc320b" in lock


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_startup", [True, False])
async def test_paired_runner_cleans_up_and_preserves_failure_evidence(
    tmp_path, monkeypatch, fail_startup
):
    events = []
    monkeypatch.setattr(preflight.pynvml, "nvmlInit", lambda: None)
    monkeypatch.setattr(preflight.pynvml, "nvmlShutdown", lambda: None)
    monkeypatch.setattr(preflight.pynvml, "nvmlDeviceGetHandleByUUID", lambda gpu: object())
    monkeypatch.setattr(
        preflight.pynvml, "nvmlDeviceGetMemoryInfo", lambda h: SimpleNamespace(total=1000, used=0)
    )
    monkeypatch.setattr(
        preflight, "load_workloads", lambda: {"short": ([{}], []), "long": ([{}], [])}
    )

    async def idle(*args, **kwargs):
        events.append("idle")
        return 0

    class Capture:
        def __init__(self, handle, path):
            self.rows = [
                {"used_bytes": 100, "gap_seconds": None},
                {"used_bytes": 800, "gap_seconds": 0.05},
            ]
            self.stopped, self.started = asyncio.Event(), asyncio.Event()

        async def run(self):
            self.started.set()
            await self.stopped.wait()
            events.append("sampler_stopped")

    def launch(command, **kwargs):
        events.append("launch")
        return SimpleNamespace(poll=lambda: None)

    async def ready(*args):
        if fail_startup:
            raise RuntimeError("private data must not be retained")

    async def exercise(*args):
        events.append("exercise")
        # Fail after settings to cover cleanup on a probe failure too.
        raise ValueError("private generated text")

    settings = {"settings": {}, "kv_cache": {"total_blocks": 23831}}

    class Client:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def get(self, *args):
            return SimpleNamespace(raise_for_status=lambda: None, json=lambda: settings)

    monkeypatch.setattr(preflight, "wait_idle", idle)
    monkeypatch.setattr(preflight, "MemoryCapture", Capture)
    monkeypatch.setattr(preflight, "wait_ready", ready)
    monkeypatch.setattr(preflight, "exercise", exercise)
    monkeypatch.setattr(preflight.subprocess, "Popen", launch)
    monkeypatch.setattr(preflight.subprocess, "check_output", lambda *a, **k: json.dumps(settings))
    monkeypatch.setattr(preflight, "validate_settings", lambda *a: {})
    monkeypatch.setattr(
        preflight, "stop_server", lambda p: events.append("stop") or {"forced": False}
    )
    monkeypatch.setattr(preflight.httpx, "AsyncClient", Client)
    with pytest.raises((RuntimeError, ValueError)):
        await preflight.paired(tmp_path, Path("pc"), Path("vl"), "uuid", 0)
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["status"] == "failed" and report["runs"]["pagedcore"]["status"] == "failed"
    assert "vllm" not in report["runs"]
    assert report["runs"]["pagedcore"]["memory"]["passed"]
    assert events.count("launch") == 1 and events.index("stop") < events.index("sampler_stopped")
    assert "private" not in (tmp_path / "report.json").read_text()


@pytest.mark.asyncio
async def test_failed_stream_is_retained_without_request_content(tmp_path, monkeypatch):
    from benchmarks.client import RequestResult

    async def failed(*args, **kwargs):
        return [RequestResult(1, 0, 0, 600, (), 600, 128, None, 32, 3, "failed", "timeout", 200)]

    monkeypatch.setattr(preflight, "run_requests", failed)
    path = tmp_path / "requests.jsonl"
    with pytest.raises(RuntimeError):
        await preflight.stream_case(
            "http://unused",
            object(),
            {"prompt": "private input", "prompt_tokens": 128, "max_new_tokens": 32},
            1,
            "short",
            path,
        )
    evidence = path.read_text()
    assert "private input" not in evidence and "timeout" in evidence
    assert json.loads(evidence)["observed_output_tokens"] == 3


def test_notebook_exports_bootstrap_failure_and_exact_source(tmp_path, monkeypatch):
    notebook = tmp_path / "preflight.ipynb"
    build(notebook)
    data = json.loads(notebook.read_text())
    code = "".join(data["cells"][1]["source"])
    monkeypatch.setenv("PAGEDCORE_EVIDENCE_WORKDIR", str(tmp_path / "run"))

    def fail(*args, **kwargs):
        run = next((tmp_path / "run").glob("pagedcore-comparison-*"))
        (run / "installer").mkdir()
        (run / "installer" / "temporary").write_text("partial install")
        raise subprocess.CalledProcessError(1, "install")

    monkeypatch.setattr(subprocess, "run", fail)
    display = ModuleType("IPython.display")
    display.FileLink, display.display = str, lambda value: None
    monkeypatch.setitem(sys.modules, "IPython.display", display)
    with pytest.raises(RuntimeError, match="did not pass"):
        exec(compile(code, "preflight-cell", "exec"), {})
    archive = next((tmp_path / "run").glob("*.zip"))
    run = next(p for p in (tmp_path / "run").glob("pagedcore-comparison-*") if p.is_dir())
    assert not (run / "installer").exists()
    assert (run / "source-snapshot.zip").exists()
    with ZipFile(archive) as evidence:
        status = json.loads(evidence.read("evidence/notebook-status.json"))
        assert status["status"] == "failed" and status["stage"] == "bootstrap_installation"
        for name, digest in json.loads(evidence.read("checksums.json")).items():
            assert hashlib.sha256(evidence.read(name)).hexdigest() == digest
        with ZipFile(io.BytesIO(evidence.read("source-snapshot.zip"))) as source:
            identity = json.loads(source.read("source-identity.json"))
            assert "benchmarks/environments/vllm-cu129.txt" in identity["sha256"]
            for name, digest in identity["sha256"].items():
                assert hashlib.sha256(source.read(name)).hexdigest() == digest
            assert source.read("scripts/comparison_preflight.py") == Path(
                preflight.__file__
            ).read_bytes().replace(b"\r\n", b"\n")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "used,processes,passed",
    [(0, [], True), (1, [], False), (0, [SimpleNamespace(pid=42, usedGpuMemory=12)], False)],
)
async def test_idle_guard_retains_the_observation_that_blocked_launch(
    tmp_path, monkeypatch, used, processes, passed
):
    def memory_info(handle, version=None):
        if version is None:
            return SimpleNamespace(used=470089728 + used)
        assert version == preflight.pynvml.nvmlMemory_v2
        return SimpleNamespace(used=used, reserved=470089728)

    monkeypatch.setattr(preflight.pynvml, "nvmlDeviceGetMemoryInfo", memory_info)
    monkeypatch.setattr(
        preflight.pynvml, "nvmlDeviceGetComputeRunningProcesses", lambda h: processes
    )
    path = tmp_path / "idle.jsonl"
    if passed:
        assert await preflight.wait_idle(object(), 0, timeout=0.01, output=path) == 0
    else:
        with pytest.raises(RuntimeError):
            await preflight.wait_idle(object(), 0, timeout=0.01, output=path)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows[-1]["used_bytes"] == used
    assert rows[-1]["driver_reserved_bytes"] == 470089728
    assert rows[-1]["baseline_bytes"] == 0
    assert rows[-1]["idle"] is passed
    assert [p["pid"] for p in rows[-1]["compute_processes"]] == [p.pid for p in processes]
    assert "command" not in path.read_text() and "prompt" not in path.read_text()


def test_memory_capture_includes_driver_reservations(tmp_path, monkeypatch):
    def memory_info(handle, version=None):
        assert version is None
        return SimpleNamespace(used=950)

    monkeypatch.setattr(preflight.pynvml, "nvmlDeviceGetMemoryInfo", memory_info)
    capture = preflight.MemoryCapture(object(), tmp_path / "memory.jsonl")
    capture.sample(0)
    assert capture.rows[0]["used_bytes"] == 950
    assert not preflight.memory_verdict(
        [*capture.rows, {"used_bytes": 950, "gap_seconds": 0.05}], 1000, 470
    )["passed"]


@pytest.mark.asyncio
async def test_idle_guard_does_not_fall_back_if_v2_is_unavailable(tmp_path, monkeypatch):
    def unavailable(handle, version=None):
        raise RuntimeError("v2 unavailable")

    monkeypatch.setattr(preflight.pynvml, "nvmlDeviceGetMemoryInfo", unavailable)
    path = tmp_path / "idle.jsonl"
    with pytest.raises(RuntimeError):
        await preflight.wait_idle(object(), 0, output=path)
    observation = json.loads(path.read_text())
    assert observation["idle"] is False and observation["error_type"] == "RuntimeError"


def test_idle_diagnostic_exports_failure_when_the_old_session_is_unavailable(tmp_path):
    from scripts.diagnose_comparison_idle import diagnose

    archive = diagnose(tmp_path / "missing-run", tmp_path / "out")
    with ZipFile(archive) as evidence:
        report = json.loads(evidence.read("diagnostic.json"))
        assert report["status"] == "failed" and report["error_type"] == "FileNotFoundError"
        assert "commands.json" not in evidence.namelist()
        for name, digest in json.loads(evidence.read("checksums.json")).items():
            assert hashlib.sha256(evidence.read(name)).hexdigest() == digest


def test_idle_diagnostic_rejects_modified_retained_source(tmp_path, monkeypatch):
    from scripts import diagnose_comparison_idle as diagnostic

    source = tmp_path / "source"
    source.mkdir()
    (source / "module.py").write_bytes(b"original")
    snapshot = tmp_path / "source-snapshot.zip"
    with ZipFile(snapshot, "w") as archive:
        archive.writestr(
            "source-identity.json",
            json.dumps({"sha256": {"module.py": hashlib.sha256(b"original").hexdigest()}}),
        )
    monkeypatch.setattr(
        diagnostic, "RETURNED_SNAPSHOT", hashlib.sha256(snapshot.read_bytes()).hexdigest()
    )
    diagnostic.verify_source(tmp_path)
    (source / "module.py").write_bytes(b"modified")
    with pytest.raises(RuntimeError, match="source has changed"):
        diagnostic.verify_source(tmp_path)
