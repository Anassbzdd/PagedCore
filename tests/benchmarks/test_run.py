import asyncio
import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from benchmarks.client import ScheduledRequest
from benchmarks.schedules.generate import generate_schedule

from benchmarks import evidence
from benchmarks import run as runner

pytestmark = [pytest.mark.benchmark, pytest.mark.asyncio]


@pytest.mark.parametrize("stall_readiness", [False, True])
async def test_runner_bounds_startup_and_separates_warmup_from_measurement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stall_readiness: bool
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
        try:
            yield Capture()
        finally:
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
            if stall_readiness:
                await asyncio.sleep(0.2)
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
    config = {
        "workload": "w",
        "schedule": "s",
        "backend": "pagedcore",
        "server_command": ["server"],
        "request_timeout_seconds": 2,
        "startup_timeout_seconds": 0.02 if stall_readiness else 2,
        "run_order": 1,
        "environment": {},
        "gpu_uuid": "gpu",
        "readiness_url": "http://localhost/ready",
        "base_url": "http://localhost",
        "engine_settings": {},
    }
    if stall_readiness:
        with pytest.raises(TimeoutError, match="readiness deadline"):
            await runner.run(config, output)
        assert events == ["baseline", "terminate", "end"]
        assert not (output / "summary.json").exists()
        return

    await runner.run(config, output)
    assert events == ["baseline", "warmup"] + ["request"] * 20 + ["measure", "terminate", "end"]
    assert json.loads((output / "summary.json").read_text())["counts"]["failed"] == 1
    assert "| counts.failed | 1 |" in (output / "summary.md").read_text()
    with pytest.raises(FileExistsError):
        await runner.run(config, output)


async def test_runner_replays_schedule_through_loopback_subprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unused_tcp_port: int
) -> None:
    server = tmp_path / "server.py"
    server.write_text(
        """\
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == "/readyz" else 404)
        self.end_headers()

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path != "/v1/generate" or request != {
            "prompt": "private fixture", "max_new_tokens": 1, "ignore_eos": True
        }:
            self.send_error(400)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(
            b'event: token\\ndata: {"request_id":"sample","index":0,'
            b'"text_delta":"private response"}\\n\\n'
            b'event: done\\ndata: {"request_id":"sample","output_tokens":1,'
            b'"finish_reason":"length","text_delta":""}\\n\\n'
        )


HTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
""",
        encoding="utf-8",
    )
    monkeypatch.setattr(evidence.pynvml, "nvmlInit", lambda: None)
    monkeypatch.setattr(evidence.pynvml, "nvmlShutdown", lambda: None)
    monkeypatch.setattr(evidence.pynvml, "nvmlDeviceGetHandleByUUID", lambda uuid: uuid)
    monkeypatch.setattr(evidence.pynvml, "nvmlSystemGetDriverVersion", lambda: "mock")
    monkeypatch.setattr(
        evidence.pynvml,
        "nvmlDeviceGetMemoryInfo",
        lambda handle: SimpleNamespace(total=100, used=2),
    )
    workload = tmp_path / "workload.jsonl"
    workload.write_text(
        '{"prompt":"private fixture","prompt_tokens":2,"max_new_tokens":1,"ignore_eos":true}\n',
        encoding="utf-8",
    )
    schedule = tmp_path / "schedule.json"
    generate_schedule(workload, schedule, rate=2, seed=1, repetition=1)
    base_url = f"http://127.0.0.1:{unused_tcp_port}"
    output = tmp_path / "run"
    await runner.run(
        {
            "workload": str(workload),
            "schedule": str(schedule),
            "backend": "pagedcore",
            "server_command": [sys.executable, str(server), str(unused_tcp_port)],
            "request_timeout_seconds": 3,
            "startup_timeout_seconds": 10,
            "run_order": 1,
            "environment": {},
            "gpu_uuid": "mock",
            "readiness_url": base_url + "/readyz",
            "base_url": base_url,
            "engine_settings": {},
        },
        output,
    )
    raw = (output / "raw.jsonl").read_text(encoding="utf-8")
    records = [json.loads(line) for line in raw.splitlines()]
    assert [row["outcome"] for row in records if row["kind"] == "request"] == ["completed"]
    assert records[-1]["kind"] == "end" and records[-1]["complete"] is True
    assert "private fixture" not in raw and "private response" not in raw
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["counts"]["completed"] == summary["counts"]["attempted"] == 1
    assert "| counts.completed | 1 |" in (output / "summary.md").read_text(encoding="utf-8")
