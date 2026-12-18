"""Summarize benchmark repetitions from the client's raw evidence."""

import json
from collections import Counter
from collections.abc import Sequence
from itertools import pairwise
from math import isfinite
from pathlib import Path
from random import Random
from statistics import fmean, quantiles
from typing import Any, TypedDict

from benchmarks.client import RequestResult

_MIN_P99_OBSERVATIONS = 1_000
_MIN_REPETITIONS = 5
_BOOTSTRAP_SEED = 0
_BOOTSTRAP_RESAMPLES = 10_000


class Throughput(TypedDict):
    start_at: float
    end_at: float
    last_scheduled_at: float
    offered_window_seconds: float
    drain_seconds: float
    interval_seconds: float | None
    interval_reason: str | None
    completed_output_tokens: int | None
    missing_completed_output_counts: int
    output_tok_per_s: float | None
    output_tok_per_s_reason: str | None
    achieved_req_per_s: float | None


class RunSummary(TypedDict):
    counts: dict[str, object]
    error_or_rejection_rate: float
    stream_granularity: dict[str, int]
    latency_seconds: dict[str, object]
    throughput: Throughput
    sampled_vram: dict[str, object]


def _percentiles(values: list[float], missing: Counter[str]) -> dict[str, object]:
    ordered = sorted(values)
    count = len(ordered)
    report_p99 = count >= _MIN_P99_OBSERVATIONS
    return {
        "count": count,
        "p50": ordered[(count * 50 - 1) // 100] if count else None,
        "p95": ordered[(count * 95 - 1) // 100] if count else None,
        "p99": ordered[(count * 99 - 1) // 100] if report_p99 else None,
        "p99_reason": None if report_p99 else "insufficient_sample",
        "reason": None if count else "no_observations",
        "missing_by_reason": dict(missing),
    }


def _latencies(requests: Sequence[RequestResult]) -> dict[str, object]:
    metrics: dict[str, list[float]] = {
        name: []
        for name in (
            "dispatch_lag",
            "ttft",
            "observed_output_itl",
            "tpot",
            "last_output_latency",
            "end_to_end",
            "terminal_overhead",
        )
    }
    missing: dict[str, Counter[str]] = {name: Counter() for name in metrics}
    for request in requests:
        dispatch = request.dispatched_at
        if dispatch is None:
            missing["dispatch_lag"]["not_dispatched"] += 1
        else:
            metrics["dispatch_lag"].append(dispatch - request.scheduled_at)
        if request.outcome != "completed":
            continue

        events = request.output_event_times
        if dispatch is None:
            raise ValueError("Completed request has no dispatch timestamp")
        metrics["end_to_end"].append(request.terminal_at - dispatch)
        if events:
            metrics["ttft"].append(events[0] - dispatch)
            metrics["last_output_latency"].append(events[-1] - dispatch)
            metrics["terminal_overhead"].append(request.terminal_at - events[-1])
        else:
            for name in ("ttft", "last_output_latency", "terminal_overhead"):
                missing[name]["no_output_events"] += 1
        if len(events) >= 2:
            metrics["observed_output_itl"].extend(right - left for left, right in pairwise(events))
        else:
            missing["observed_output_itl"]["fewer_than_two_output_events"] += 1
        tokens = request.observed_output_tokens
        if tokens is None:
            missing["tpot"]["missing_output_count"] += 1
        elif tokens < 2:
            missing["tpot"]["fewer_than_two_output_tokens"] += 1
        elif not events:
            missing["tpot"]["no_output_events"] += 1
        else:
            metrics["tpot"].append((events[-1] - events[0]) / (tokens - 1))

    return {name: _percentiles(values, missing[name]) for name, values in metrics.items()}


def _throughput(requests: list[RequestResult], completed: list[RequestResult]) -> Throughput:
    start = min(request.scheduled_at for request in requests)
    last_arrival = max(request.scheduled_at for request in requests)
    end = max(
        request.deadline_at
        if request.reason == "timeout" and request.deadline_at is not None
        else request.terminal_at
        for request in requests
    )
    duration = end - start
    missing_counts = sum(request.observed_output_tokens is None for request in completed)
    output_tokens = (
        None
        if missing_counts
        else sum(request.observed_output_tokens or 0 for request in completed)
    )
    return {
        "start_at": start,
        "end_at": end,
        "last_scheduled_at": last_arrival,
        "offered_window_seconds": last_arrival - start,
        "drain_seconds": max(0.0, end - last_arrival),
        "interval_seconds": duration if duration > 0 else None,
        "interval_reason": None if duration > 0 else "nonpositive_interval",
        "completed_output_tokens": output_tokens,
        "missing_completed_output_counts": missing_counts,
        "output_tok_per_s": (
            output_tokens / duration if output_tokens is not None and duration > 0 else None
        ),
        "output_tok_per_s_reason": (
            "missing_output_count"
            if missing_counts
            else "nonpositive_interval"
            if duration <= 0
            else None
        ),
        "achieved_req_per_s": len(completed) / duration if duration > 0 else None,
    }


def _read_run(path: Path) -> tuple[list[dict[str, Any]], list[RequestResult]]:
    with path.open(encoding="utf-8") as file:
        records: list[dict[str, Any]] = [json.loads(line) for line in file]
    if (
        len(records) < 2
        or records[0]["kind"] != "run"
        or records[0].get("schema_version") != 1
        or records[-1]["kind"] != "end"
        or records[-1].get("complete") is not True
    ):
        raise ValueError("Expected complete version-1 run evidence")

    requests = [
        RequestResult(**{key: value for key, value in row.items() if key != "kind"})
        for row in records[1:-1]
        if row["kind"] == "request"
    ]
    attempted = len(requests)
    if not attempted or attempted != records[0]["scheduled_requests"]:
        raise ValueError("Request record count does not match the run manifest")
    if {request.request_id for request in requests} != set(range(attempted)):
        raise ValueError("Expected one request record per scheduled ID")
    for request in requests:
        dispatch = request.dispatched_at
        times = (
            (request.scheduled_at, dispatch, *request.output_event_times, request.terminal_at)
            if dispatch is not None
            else (request.scheduled_at, request.terminal_at)
        )
        if (
            not all(isfinite(at) for at in times)
            or (dispatch is not None and any(right < left for left, right in pairwise(times)))
            or (dispatch is None and request.output_event_times)
            or (request.deadline_at is not None and not isfinite(request.deadline_at))
        ):
            raise ValueError(f"Invalid timestamps for request {request.request_id}")
    return records, requests


def _summarize_run(records: list[dict[str, Any]], requests: list[RequestResult]) -> RunSummary:
    attempted = len(requests)
    completed = [request for request in requests if request.outcome == "completed"]
    failed = [request for request in requests if request.outcome == "failed"]
    rejected = sum(request.outcome == "rejected" for request in requests)
    if len(completed) + len(failed) + rejected != attempted:
        raise ValueError("Unknown request outcome")
    failures = Counter(request.reason or "unspecified" for request in failed)

    baseline = records[0]["idle_baseline_bytes"]
    vram: dict[str, object] = {"idle_baseline_bytes": baseline}
    for phase in ("run", "startup", "warmup", "measurement"):
        samples = [
            row["used_bytes"]
            for row in records
            if row["kind"] == "vram"
            and row["phase"] != "idle"
            and (phase == "run" or row["phase"] == phase)
        ]
        used = [sample for sample in samples if sample is not None]
        peak = max(used, default=None)
        vram[phase] = {
            "sample_count": len(used),
            "failed_reads": len(samples) - len(used),
            "absolute_peak_bytes": peak,
            "baseline_subtracted_peak_bytes": peak - baseline if peak is not None else None,
            "reason": "no_valid_samples" if peak is None else None,
        }

    return {
        "counts": {
            "attempted": attempted,
            "completed": len(completed),
            "rejected": rejected,
            "failed": len(failed),
            "timeouts": failures["timeout"],
            "cancellations": failures["cancelled"],
            "client_failures": failures["client_error"] + failures["transport_error"],
            "failures_by_reason": dict(failures),
            "partial_output_tokens": sum(request.observed_output_tokens or 0 for request in failed),
            "failed_without_output_count": sum(
                request.observed_output_tokens is None for request in failed
            ),
        },
        "error_or_rejection_rate": (len(failed) + rejected) / attempted,
        "stream_granularity": {
            "completed_output_events": sum(
                len(request.output_event_times) for request in completed
            ),
            "completed_without_prompt_count": sum(
                request.observed_prompt_tokens is None for request in completed
            ),
        },
        "latency_seconds": _latencies(requests),
        "throughput": _throughput(requests, completed),
        "sampled_vram": vram,
    }


def analyze_run(path: Path) -> RunSummary:
    """Return a JSON-serializable summary of a complete version-1 evidence file."""
    return _summarize_run(*_read_run(path))


def _bootstrap_throughput(values: Sequence[float | None]) -> dict[str, object]:
    observed = sorted(value for value in values if value is not None)
    count = len(observed)
    if count != len(values):
        reason = "missing_repetition_throughput"
    elif count < _MIN_REPETITIONS:
        reason = "insufficient_repetitions"
    else:
        reason = None

    interval = None
    if reason is None:
        rng = Random(_BOOTSTRAP_SEED)
        means = [fmean(rng.choices(observed, k=count)) for _ in range(_BOOTSTRAP_RESAMPLES)]
        cutoffs = quantiles(means, n=40, method="inclusive")
        interval = [cutoffs[0], cutoffs[-1]]
    return {
        "count": count,
        "missing_repetitions": len(values) - count,
        "ci95": interval,
        "reason": reason,
    }


def analyze_repetitions(paths: Sequence[Path]) -> dict[str, object]:
    """Summarize one backend/workload/offered-rate cell from its repetition files.

    The caller must group paths by offered rate using the frozen schedules.
    """
    if not paths:
        raise ValueError("Expected at least one repetition")

    cell = None
    schedules: set[str] = set()
    repetitions: list[RunSummary] = []
    pooled_requests: list[RequestResult] = []
    for path in paths:
        records, requests = _read_run(path)
        manifest = records[0]
        backend = manifest.get("backend")
        workload = manifest.get("workload_sha256")
        schedule = manifest.get("schedule_sha256")
        if (
            backend not in ("pagedcore", "vllm")
            or not isinstance(workload, str)
            or not workload
            or not isinstance(schedule, str)
            or not schedule
        ):
            raise ValueError("Expected backend, workload, and schedule provenance")
        if cell is not None and cell != (backend, workload):
            raise ValueError("Repetitions must share a backend and workload")
        if schedule in schedules:
            raise ValueError("Expected a distinct schedule for each repetition")
        cell = (backend, workload)
        schedules.add(schedule)
        repetitions.append(_summarize_run(records, requests))
        pooled_requests.extend(requests)

    return {
        "repetitions": repetitions,
        "latency_seconds": _latencies(pooled_requests),
        "throughput_ci": {
            "seed": _BOOTSTRAP_SEED,
            "resamples": _BOOTSTRAP_RESAMPLES,
            "output_tok_per_s": _bootstrap_throughput(
                [run["throughput"]["output_tok_per_s"] for run in repetitions]
            ),
            "achieved_req_per_s": _bootstrap_throughput(
                [run["throughput"]["achieved_req_per_s"] for run in repetitions]
            ),
        },
    }
