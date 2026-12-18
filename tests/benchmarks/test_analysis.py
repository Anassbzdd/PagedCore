import json
from dataclasses import asdict
from pathlib import Path

import pytest
from benchmarks.analysis import analyze_repetitions, analyze_run
from benchmarks.client import RequestResult

pytestmark = pytest.mark.benchmark


def test_analysis_uses_observed_events_and_keeps_failed_attempts(tmp_path: Path) -> None:
    requests = [
        RequestResult(0, 10, 11, 31, (12, 14), 15, 128, 128, 5, 5, "completed", None, 200),
        RequestResult(1, 11, 13, 33, (15, 15, 19), 21, 128, 128, 5, 5, "completed", None, 200),
        RequestResult(2, 12, 12, 32, (), 13, 128, None, 5, None, "rejected", "http_status", 429),
        RequestResult(3, 13, 14, 34, (16,), 35, 128, None, 5, 2, "failed", "timeout", 200),
        RequestResult(4, 14, None, None, (), 13, 128, None, 5, None, "failed", "cancelled", None),
        RequestResult(5, 15, 15, 35, (), 16, 128, None, 5, None, "failed", "client_error", None),
    ]
    records = [
        {"kind": "run", "schema_version": 1, "scheduled_requests": 6, "idle_baseline_bytes": 100},
        {"kind": "vram", "phase": "idle", "used_bytes": 100},
        {"kind": "vram", "phase": "startup", "used_bytes": 300},
        {"kind": "vram", "phase": "measurement", "used_bytes": None},
        {"kind": "vram", "phase": "measurement", "used_bytes": 250},
        *({"kind": "request", **asdict(request)} for request in reversed(requests)),
        {"kind": "end", "complete": True},
    ]
    path = tmp_path / "run.jsonl"
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    summary = json.loads(json.dumps(analyze_run(path), allow_nan=False))
    counts = summary["counts"]
    assert counts["attempted"] == 6
    assert (counts["completed"], counts["rejected"], counts["failed"]) == (2, 1, 3)
    assert (counts["timeouts"], counts["cancellations"], counts["client_failures"]) == (1, 1, 1)
    assert counts["partial_output_tokens"] == 2
    assert summary["error_or_rejection_rate"] == pytest.approx(4 / 6)

    latency = summary["latency_seconds"]
    assert latency["dispatch_lag"]["p95"] == 2
    assert latency["dispatch_lag"]["count"] == 5
    assert latency["ttft"]["p50"] == 1
    assert latency["ttft"]["p95"] == 2
    assert latency["observed_output_itl"]["count"] == 3
    assert latency["observed_output_itl"]["p50"] == 2
    assert latency["observed_output_itl"]["p95"] == 4
    assert latency["tpot"]["p50"] == 0.5
    assert latency["tpot"]["p95"] == 1
    assert latency["last_output_latency"]["p95"] == 6
    assert latency["end_to_end"]["p95"] == 8
    assert latency["terminal_overhead"]["p95"] == 2

    throughput = summary["throughput"]
    assert throughput["start_at"] == 10
    assert throughput["end_at"] == 34
    assert throughput["offered_window_seconds"] == 5
    assert throughput["drain_seconds"] == 19
    assert throughput["output_tok_per_s"] == pytest.approx(10 / 24)
    assert throughput["achieved_req_per_s"] == pytest.approx(2 / 24)

    vram = summary["sampled_vram"]
    assert vram["run"]["absolute_peak_bytes"] == 300
    assert vram["run"]["baseline_subtracted_peak_bytes"] == 200
    assert vram["measurement"]["baseline_subtracted_peak_bytes"] == 150
    assert vram["measurement"]["failed_reads"] == 1
    assert vram["warmup"]["absolute_peak_bytes"] is None


def test_analysis_reports_missing_metrics_without_inventing_values(tmp_path: Path) -> None:
    request = RequestResult(0, 10, 10, 20, (), 11, 128, None, 5, None, "completed", None, 200)
    records = [
        {"kind": "run", "schema_version": 1, "scheduled_requests": 1, "idle_baseline_bytes": 100},
        {"kind": "vram", "phase": "idle", "used_bytes": 100},
        {"kind": "request", **asdict(request)},
        {"kind": "end", "complete": True},
    ]
    path = tmp_path / "run.jsonl"
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    summary = json.loads(json.dumps(analyze_run(path), allow_nan=False))
    assert summary["latency_seconds"]["ttft"]["p50"] is None
    assert summary["latency_seconds"]["ttft"]["missing_by_reason"] == {"no_output_events": 1}
    assert summary["latency_seconds"]["tpot"]["missing_by_reason"] == {"missing_output_count": 1}
    assert summary["latency_seconds"]["observed_output_itl"]["p95"] is None
    assert summary["latency_seconds"]["end_to_end"]["p95"] == 1
    assert summary["throughput"]["output_tok_per_s"] is None
    assert summary["throughput"]["achieved_req_per_s"] == 1
    assert summary["throughput"]["output_tok_per_s_reason"] == "missing_output_count"
    assert summary["sampled_vram"]["run"]["reason"] == "no_valid_samples"
    assert summary["latency_seconds"]["ttft"]["count"] == 0
    assert summary["latency_seconds"]["ttft"]["p99"] is None
    assert summary["latency_seconds"]["ttft"]["p99_reason"] == "insufficient_sample"


def _write_repetition(path: Path, requests: list[RequestResult]) -> Path:
    records = [
        {
            "kind": "run",
            "schema_version": 1,
            "backend": "pagedcore",
            "workload_sha256": "workload",
            "schedule_sha256": path.stem,
            "scheduled_requests": len(requests),
            "idle_baseline_bytes": 100,
        },
        *({"kind": "request", **asdict(request)} for request in requests),
        {"kind": "end", "complete": True},
    ]
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    return path


def test_analysis_keeps_runs_with_no_successes(tmp_path: Path) -> None:
    path = _write_repetition(
        tmp_path / "run.jsonl",
        [
            RequestResult(
                0, 10, 11, 13, (), 12, 128, None, 2, None, "rejected", "http_status", 429
            ),
            RequestResult(1, 11, 12, 14, (13,), 15, 128, None, 2, 1, "failed", "timeout", 200),
        ],
    )
    [run] = analyze_repetitions([path])["repetitions"]
    assert run["counts"]["attempted"] == 2
    assert run["counts"]["completed"] == 0
    assert run["counts"]["rejected"] == 1
    assert run["counts"]["failed"] == run["counts"]["timeouts"] == 1
    assert run["counts"]["partial_output_tokens"] == 1
    assert run["error_or_rejection_rate"] == 1
    assert run["latency_seconds"]["dispatch_lag"]["count"] == 2
    assert run["latency_seconds"]["ttft"]["count"] == 0
    assert run["latency_seconds"]["ttft"]["p95"] is None
    assert run["throughput"]["interval_seconds"] == 4
    assert run["throughput"]["output_tok_per_s"] == run["throughput"]["achieved_req_per_s"] == 0


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        ("missing", "count does not match"),
        ("duplicate", "one request record per scheduled ID"),
        ("interrupted", "Expected complete"),
        ("invalid_order", "Invalid timestamps"),
        ("invalid_outcome", "Unknown request outcome"),
    ],
)
def test_analysis_rejects_evidence_that_cannot_account_for_every_attempt(
    tmp_path: Path, damage: str, message: str
) -> None:
    path = _write_repetition(
        tmp_path / "run.jsonl",
        [
            RequestResult(0, 10, 11, 13, (11, 12), 12, 128, 128, 2, 2, "completed", None, 200),
            RequestResult(
                1, 11, 12, 14, (), 13, 128, None, 2, None, "rejected", "http_status", 429
            ),
        ],
    )
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if damage == "missing":
        del records[2]
    elif damage == "duplicate":
        records[2] = records[1]
    elif damage == "interrupted":
        records[-1]["complete"] = False
    elif damage == "invalid_order":
        records[2]["terminal_at"] = 11
    elif damage == "invalid_outcome":
        records[2]["outcome"] = "unrecognized"
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        analyze_run(path)


def test_pooled_p99_uses_each_metrics_observation_count(tmp_path: Path) -> None:
    paths = []
    for repetition in range(5):
        requests = []
        for index in range(200):
            end = repetition * 200 + index + 1
            events = (float(end),) if end < 1_000 else ()
            requests.append(
                RequestResult(
                    index, 0, 0, 1_001, events, end, 128, 128, 1, 1, "completed", None, 200
                )
            )
        paths.append(_write_repetition(tmp_path / f"run-{repetition}.jsonl", requests))

    single = analyze_run(paths[0])["latency_seconds"]
    assert single["end_to_end"]["p99"] is None
    pooled = analyze_repetitions(paths)["latency_seconds"]
    assert pooled["end_to_end"]["count"] == 1_000
    assert pooled["end_to_end"]["p99"] == 990
    assert pooled["end_to_end"]["p99_reason"] is None
    assert pooled["ttft"]["count"] == 999
    assert pooled["ttft"]["p99"] is None
    assert pooled["ttft"]["p99_reason"] == "insufficient_sample"


def test_throughput_bootstrap_resamples_repetitions(tmp_path: Path) -> None:
    paths = [
        _write_repetition(
            tmp_path / f"run-{index}.jsonl",
            [RequestResult(0, 0, 0, 10, (), duration, 128, 128, 6, 6, "completed", None, 200)],
        )
        for index, duration in enumerate((6, 6, 6, 6, 1))
    ]
    summary = json.loads(json.dumps(analyze_repetitions(paths), allow_nan=False))
    intervals = summary["throughput_ci"]
    assert intervals["seed"] == 0
    assert intervals["resamples"] == 10_000
    assert intervals["output_tok_per_s"] == {
        "count": 5,
        "missing_repetitions": 0,
        "ci95": [1, 4],
        "reason": None,
    }
    assert intervals["achieved_req_per_s"]["ci95"] == pytest.approx([1 / 6, 4 / 6])
    assert analyze_repetitions(paths[::-1])["throughput_ci"] == intervals

    too_few = analyze_repetitions(paths[:4])["throughput_ci"]["output_tok_per_s"]
    assert too_few["ci95"] is None
    assert too_few["reason"] == "insufficient_repetitions"

    missing_path = _write_repetition(
        tmp_path / "missing.jsonl",
        [RequestResult(0, 0, 0, 10, (), 6, 128, 128, 6, None, "completed", None, 200)],
    )
    missing = analyze_repetitions([*paths, missing_path])["throughput_ci"]
    assert missing["output_tok_per_s"] == {
        "count": 5,
        "missing_repetitions": 1,
        "ci95": None,
        "reason": "missing_repetition_throughput",
    }
    assert missing["achieved_req_per_s"]["count"] == 6
    assert missing["achieved_req_per_s"]["ci95"] is not None
    with pytest.raises(ValueError, match="distinct schedule"):
        analyze_repetitions([*paths, paths[0]])
