"""Raw evidence for one benchmark repetition."""

import asyncio
import json
import platform
import subprocess
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import Literal, TextIO

import httpx
import pynvml  # type: ignore[import-untyped]
from benchmarks.adapters.pagedcore import PagedCoreAdapter
from benchmarks.adapters.vllm import VLLMAdapter
from benchmarks.client import RequestResult, ScheduledRequest, run_requests
from benchmarks.schedules.generate import load_replay

_SAMPLE_INTERVAL = 0.05
_Phase = Literal["idle", "startup", "warmup", "measurement"]


@dataclass(frozen=True, slots=True)
class RunProvenance:
    backend: Literal["pagedcore", "vllm"]
    run_order: int  # One-based position in the actual run sequence.
    commands: dict[str, tuple[str, ...]]
    environment: dict[str, object]


class RunEvidence:
    def __init__(
        self,
        file: TextIO,
        clock: Callable[[], float],
        requests: list[ScheduledRequest],
        provenance: RunProvenance,
        timeout_seconds: float,
    ) -> None:
        self._file = file
        self._clock = clock
        self._requests = requests
        self._provenance = provenance
        self._timeout_seconds = timeout_seconds
        self._phases: list[tuple[float, _Phase]] = [(clock(), "idle")]
        self._last_sample: float | None = None
        self._measured = False

    def _write(self, kind: str, **fields: object) -> None:
        self._file.write(json.dumps({"kind": kind, **fields}, allow_nan=False) + "\n")
        self._file.flush()

    def _begin_phase(self, phase: _Phase) -> float:
        at = self._clock()
        self._phases.append((at, phase))
        self._write("phase", phase=phase, at=at)
        return at

    def begin_warmup(self, *, engine_settings: dict[str, object]) -> None:
        if self._phases[-1][1] != "startup":
            raise RuntimeError("Warmup must follow startup")
        self._write("engine_settings", settings=engine_settings)
        self._begin_phase("warmup")

    async def measure(
        self, base_url: str, *, transport: httpx.AsyncBaseTransport | None = None
    ) -> list[RequestResult]:
        if self._phases[-1][1] != "warmup":
            raise RuntimeError("Measurement must follow warmup and runs once")
        adapter = PagedCoreAdapter() if self._provenance.backend == "pagedcore" else VLLMAdapter()
        start = self._begin_phase("measurement")
        results = await run_requests(
            base_url,
            adapter,
            [
                replace(request, scheduled_at=start + request.scheduled_at)
                for request in self._requests
            ],
            timeout_seconds=self._timeout_seconds,
            transport=transport,
            on_result=lambda result: self._write("request", **asdict(result)),
        )
        self._measured = True
        return results

    def _sample(self, scheduled_at: float, sampled_at: float, used_bytes: int | None) -> None:
        phase = next(phase for at, phase in reversed(self._phases) if at <= sampled_at)
        self._write(
            "vram",
            phase=phase,
            scheduled_at=scheduled_at,
            sampled_at=sampled_at,
            gap_seconds=None if self._last_sample is None else sampled_at - self._last_sample,
            used_bytes=used_bytes,
            error="nvml_read_failed" if used_bytes is None else None,
        )
        self._last_sample = sampled_at


@asynccontextmanager
async def capture_run(
    output: Path,
    *,
    repository: Path,
    workload: Path,
    schedule: Path,
    gpu_uuid: str,
    provenance: RunProvenance,
    timeout_seconds: float,
) -> AsyncIterator[RunEvidence]:
    """Open before server launch to capture the idle baseline and startup.

    Pass launch metadata and resolved settings without request content or raw logs.
    """
    if not isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("Request deadline must be finite and positive")
    if provenance.run_order < 1 or not provenance.commands or not all(provenance.commands.values()):
        raise ValueError("Expected a positive run order and actual command arguments")

    requests, workload_hash, schedule_hash = load_replay(schedule, workload, start_at=0)
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repository, text=True
    ).strip()
    dirty = bool(
        subprocess.check_output(["git", "status", "--porcelain"], cwd=repository, text=True).strip()
    )
    lock_hash = sha256((repository / "uv.lock").read_bytes()).hexdigest()
    clock = asyncio.get_running_loop().time

    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByUUID(gpu_uuid)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8", newline="\n") as file:
            evidence = RunEvidence(file, clock, requests, provenance, timeout_seconds)
            baseline_at = clock()
            baseline = pynvml.nvmlDeviceGetMemoryInfo(handle)
            evidence._write(
                "run",
                schema_version=1,
                **asdict(provenance),
                recorded_at_utc=datetime.now(UTC).isoformat(),
                source_revision=revision,
                source_dirty=dirty,
                lock_sha256=lock_hash,
                workload_sha256=workload_hash,
                schedule_sha256=schedule_hash,
                scheduled_requests=len(requests),
                request_timeout_seconds=timeout_seconds,
                drain_policy="until_terminal_or_request_deadline",
                host_platform=platform.platform(),
                client_python=platform.python_version(),
                gpu_uuid=gpu_uuid,
                driver_version=pynvml.nvmlSystemGetDriverVersion(),
                device_total_bytes=baseline.total,
                idle_baseline_bytes=baseline.used,
                sample_interval_seconds=_SAMPLE_INTERVAL,
            )
            evidence._sample(baseline_at, baseline_at, baseline.used)
            evidence._begin_phase("startup")

            def read_memory() -> tuple[float, int | None]:
                at = clock()
                try:
                    return at, int(pynvml.nvmlDeviceGetMemoryInfo(handle).used)
                except pynvml.NVMLError:
                    return at, None

            stop = asyncio.Event()

            async def sample_memory() -> None:
                interval = 1
                while not stop.is_set():
                    scheduled_at = baseline_at + interval * _SAMPLE_INTERVAL
                    try:
                        await asyncio.wait_for(stop.wait(), max(0, scheduled_at - clock()))
                    except TimeoutError:
                        if stop.is_set():
                            break
                        at, used = await asyncio.to_thread(read_memory)
                        evidence._sample(scheduled_at, at, used)
                        # Skip elapsed ticks instead of filling a gap with fictitious samples.
                        interval = max(
                            interval + 1, int((clock() - baseline_at) / _SAMPLE_INTERVAL) + 1
                        )

            sampler = asyncio.create_task(sample_memory())
            finished = False
            try:
                yield evidence
                finished = evidence._measured
            finally:
                stop.set()
                await sampler
                evidence._write("end", at=clock(), complete=finished)
    finally:
        pynvml.nvmlShutdown()
