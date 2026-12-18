import asyncio
import json
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import httpx
import pytest
from benchmarks.analysis import analyze_run
from benchmarks.schedules.generate import generate_schedule

from benchmarks import evidence

pytestmark = [pytest.mark.benchmark, pytest.mark.asyncio]


@pytest.mark.parametrize(
    ("backend", "cancel"), [("pagedcore", False), ("vllm", False), ("pagedcore", True)]
)
async def test_run_persists_private_safe_evidence_through_shutdown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backend: Literal["pagedcore", "vllm"],
    cancel: bool,
) -> None:
    prompts = [" private prompt\n", "private prompt rejected", "private prompt failed"]
    workload = tmp_path / "workload.jsonl"
    workload.write_text(
        "".join(
            json.dumps(dict(prompt=prompt, prompt_tokens=4, max_new_tokens=2, ignore_eos=True))
            + "\n"
            for prompt in prompts
        ),
        encoding="utf-8",
        newline="\n",
    )
    schedule = tmp_path / "schedule.json"
    generate_schedule(workload, schedule, rate=2, seed=1, repetition=1)
    lock = tmp_path / "uv.lock"
    lock.write_bytes(b"frozen lock")
    output = tmp_path / "run.jsonl"
    lifecycle: list[str] = []

    def read_memory(handle: object) -> SimpleNamespace:
        assert handle == "device"
        lifecycle.append("sample")
        if lifecycle.count("sample") == 2:
            raise evidence.pynvml.NVMLError_Unknown()
        used = 123 if lifecycle.count("sample") == 1 else 234
        return SimpleNamespace(total=1000, used=used)

    monkeypatch.setattr(evidence.pynvml, "nvmlInit", lambda: lifecycle.append("init"))
    monkeypatch.setattr(evidence.pynvml, "nvmlShutdown", lambda: lifecycle.append("shutdown"))
    monkeypatch.setattr(evidence.pynvml, "nvmlDeviceGetHandleByUUID", lambda uuid: "device")
    monkeypatch.setattr(evidence.pynvml, "nvmlDeviceGetMemoryInfo", read_memory)
    monkeypatch.setattr(evidence.pynvml, "nvmlSystemGetDriverVersion", lambda: "driver")
    monkeypatch.setattr(
        evidence.subprocess,
        "check_output",
        lambda argv, **kwargs: "revision" if "HEAD" in argv else "",
    )

    def read_records() -> list[dict[str, object]]:
        return [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

    async def wait_for_sample(phase: str) -> None:
        async with asyncio.timeout(5):
            while not any(
                row["kind"] == "vram" and row["phase"] == phase and row["used_bytes"] == 234
                for row in read_records()
            ):
                await asyncio.sleep(0.01)

    dispatched = asyncio.Event()
    sent_prompts: list[str] = []

    async def handle(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        sent_prompts.append(payload["prompt"])
        assert payload["ignore_eos"] is True
        if backend == "pagedcore":
            assert request.url.path == "/v1/generate"
            assert payload["max_new_tokens"] == 2
        else:
            assert request.url.path == "/v1/completions"
            assert payload["max_tokens"] == 2
            assert payload["add_special_tokens"] is True
        await wait_for_sample("measurement")
        dispatched.set()
        if cancel:
            await asyncio.Future[None]()
        if payload["prompt"] == prompts[1]:
            return httpx.Response(429, text="private output")
        if payload["prompt"] == prompts[2]:
            raise httpx.ReadError("private output")
        assert payload["prompt"] == prompts[0]
        if backend == "pagedcore":
            stream = (
                'event: token\ndata: {"request_id":"backend-id","index":0,'
                '"token_id":123456789,"text_delta":"private output"}\n\n'
                'event: token\ndata: {"request_id":"backend-id","index":1,"text_delta":""}\n\n'
                'event: done\ndata: {"request_id":"backend-id","output_tokens":2,'
                '"finish_reason":"length","text_delta":""}\n\n'
            )
        else:
            stream = (
                'data: {"choices":[{"index":0,"text":"private output","finish_reason":"length"}]}\n\n'
                'data: {"choices":[],"usage":{"prompt_tokens":4,"completion_tokens":2}}\n\n'
                "data: [DONE]\n\n"
            )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=stream)

    async def run() -> None:
        async with evidence.capture_run(
            output,
            repository=tmp_path,
            workload=workload,
            schedule=schedule,
            gpu_uuid="GPU-test",
            provenance=evidence.RunProvenance(backend, 2, {"server": (backend, "serve")}, {}),
            timeout_seconds=2,
        ) as capture:
            await wait_for_sample("startup")
            capture.begin_warmup(engine_settings={"max_model_len": 2048})
            await wait_for_sample("warmup")
            await capture.measure("http://localhost", transport=httpx.MockTransport(handle))

    if cancel:
        task = asyncio.create_task(run())
        await asyncio.wait_for(dispatched.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        await run()

    records = read_records()
    manifest = records[0]
    assert manifest["source_revision"] == "revision"
    assert manifest["source_dirty"] is False
    assert manifest["lock_sha256"] == sha256(lock.read_bytes()).hexdigest()
    assert manifest["workload_sha256"] == sha256(workload.read_bytes()).hexdigest()
    assert manifest["schedule_sha256"] == sha256(schedule.read_bytes()).hexdigest()
    assert manifest["run_order"] == 2
    assert manifest["commands"] == {"server": [backend, "serve"]}
    assert manifest["request_timeout_seconds"] == 2
    assert manifest["idle_baseline_bytes"] == 123
    assert manifest["device_total_bytes"] == 1000
    assert manifest["sample_interval_seconds"] == 0.05

    samples = [row for row in records if row["kind"] == "vram"]
    assert {row["phase"] for row in samples} == {"idle", "startup", "warmup", "measurement"}
    assert samples[0]["gap_seconds"] is None
    assert samples[1]["error"] == "nvml_read_failed"
    assert samples[1]["used_bytes"] is None
    for previous, current in pairwise(samples):
        assert current["gap_seconds"] == current["sampled_at"] - previous["sampled_at"]

    requests = {row["request_id"]: row for row in records if row["kind"] == "request"}
    assert requests.keys() == {0, 1, 2}
    first, second, third = (requests[index] for index in range(3))
    measurement_start = next(
        row["at"] for row in records if row["kind"] == "phase" and row["phase"] == "measurement"
    )
    saved_offsets = json.loads(schedule.read_text(encoding="utf-8"))["arrival_offsets_seconds"]
    assert [requests[index]["scheduled_at"] for index in range(3)] == [
        measurement_start + offset for offset in saved_offsets
    ]
    assert first["deadline_at"] == first["dispatched_at"] + 2
    if cancel:
        assert [first["reason"], second["reason"], third["reason"]] == ["cancelled"] * 3
        assert second["dispatched_at"] is third["dispatched_at"] is None
        assert second["deadline_at"] is third["deadline_at"] is None
        with pytest.raises(ValueError, match="Expected complete"):
            analyze_run(output)
    else:
        assert sorted(sent_prompts) == sorted(prompts)
        assert [first["outcome"], second["outcome"], third["outcome"]] == [
            "completed",
            "rejected",
            "failed",
        ]
        assert second["http_status"] == 429
        assert third["reason"] == "transport_error"
        assert first["observed_output_tokens"] == 2
        [event_at] = first["output_event_times"]
        assert first["scheduled_at"] <= first["dispatched_at"] <= event_at <= first["terminal_at"]
        summary = analyze_run(output)
        counts = summary["counts"]
        assert counts["attempted"] == 3
        assert counts["completed"] == counts["rejected"] == counts["failed"] == 1
        assert counts["failures_by_reason"] == {"transport_error": 1}
        assert summary["error_or_rejection_rate"] == pytest.approx(2 / 3)
        latency = summary["latency_seconds"]
        assert latency["ttft"]["p50"] == event_at - first["dispatched_at"]
        assert latency["terminal_overhead"]["p50"] == first["terminal_at"] - event_at
        assert latency["observed_output_itl"]["p50"] is None
        assert latency["tpot"]["p50"] == 0
    raw = output.read_text(encoding="utf-8")
    assert all(
        secret not in raw
        for secret in ("private prompt", "private output", "123456789", "backend-id")
    )
    assert records[-1]["kind"] == "end"
    assert records[-1]["complete"] is not cancel
    assert lifecycle[-1] == "shutdown"
