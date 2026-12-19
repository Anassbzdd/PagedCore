import json
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from benchmarks.client import ScheduledRequest

from benchmarks import run as runner

pytestmark = [pytest.mark.benchmark, pytest.mark.asyncio]


async def test_runner_preserves_failures_and_excludes_warmups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events = []
    request = ScheduledRequest(0, 1, "private", 4, 2)
    monkeypatch.setattr(runner, "load_replay", lambda *a, **k: ([request], "w", "s"))

    class Capture:
        def begin_warmup(self, **kwargs):
            events.append("warmup")

        async def measure(self, url):
            events.append("measure")

    @asynccontextmanager
    async def capture(*args, **kwargs):
        events.append("baseline")
        yield Capture()
        events.append("end")

    class Process:
        pid = 12345

        def poll(self):
            return None

        def terminate(self):
            events.append("terminate")

        def wait(self, timeout=None):
            return 0

    class Client:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def get(self, url):
            return SimpleNamespace(status_code=200)

    async def warm(*args, **kwargs):
        events.append("request")
        return [SimpleNamespace(outcome="completed")]

    monkeypatch.setattr(runner, "capture_run", capture)
    monkeypatch.setattr(runner.subprocess, "Popen", lambda *a, **k: Process())
    if runner.os.name == "posix":
        monkeypatch.setattr(runner.os, "killpg", lambda pid, sig: events.append("terminate"))
    monkeypatch.setattr(runner.httpx, "AsyncClient", Client)
    monkeypatch.setattr(runner, "run_requests", warm)
    monkeypatch.setattr(
        runner,
        "analyze_run",
        lambda path: {"counts": {"attempted": 2, "failed": 1, "completed": 1}},
    )
    output = tmp_path / "out"
    await runner.run(
        {
            "workload": "w",
            "schedule": "s",
            "backend": "pagedcore",
            "server_command": ["server"],
            "request_timeout_seconds": 2,
            "startup_timeout_seconds": 2,
            "run_order": 1,
            "environment": {},
            "gpu_uuid": "gpu",
            "readiness_url": "http://localhost/ready",
            "base_url": "http://localhost",
            "engine_settings": {},
        },
        output,
    )
    assert events == ["baseline", "warmup"] + ["request"] * 20 + ["measure", "terminate", "end"]
    assert json.loads((output / "summary.json").read_text())["counts"]["failed"] == 1
    assert "| counts.failed | 1 |" in (output / "summary.md").read_text()
    with pytest.raises(FileExistsError):
        await runner.run(
            {
                "workload": "w",
                "schedule": "s",
                "backend": "pagedcore",
                "server_command": ["server"],
                "request_timeout_seconds": 2,
                "startup_timeout_seconds": 2,
            },
            output,
        )
