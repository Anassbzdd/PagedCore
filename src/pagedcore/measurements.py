"""Internal timing arithmetic and bounded worker measurements."""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
from itertools import pairwise
from threading import Lock

from pagedcore.engine_types import (
    CapacityCounts,
    ErrorCode,
    FinishReason,
    MonotonicTimestamp,
    RequestState,
    RequestTiming,
)

_LATENCY_BOUNDS_NS: tuple[int, ...] = (0, *(1_000_000 << power for power in range(25)))


@dataclass(frozen=True, slots=True)
class LatencySummary:
    count: int
    total_ns: int
    p50_ns: int | None
    p95_ns: int | None
    p99_ns: int | None


class _LatencyHistogram:
    def __init__(self) -> None:
        self._buckets = [0] * (len(_LATENCY_BOUNDS_NS) + 1)
        self._count = 0
        self._total_ns = 0
        self._maximum_ns = 0

    def observe(self, elapsed_ns: int) -> None:
        self._buckets[bisect_left(_LATENCY_BOUNDS_NS, elapsed_ns)] += 1
        self._count += 1
        self._total_ns += elapsed_ns
        self._maximum_ns = max(self._maximum_ns, elapsed_ns)

    def _percentile(self, percentile: int) -> int | None:
        if not self._count:
            return None
        remaining = (self._count * percentile + 99) // 100
        for bound, count in zip(_LATENCY_BOUNDS_NS, self._buckets, strict=False):
            remaining -= count
            if remaining <= 0:
                return min(bound, self._maximum_ns)
        return self._maximum_ns

    def snapshot(self) -> LatencySummary:
        return LatencySummary(
            self._count,
            self._total_ns,
            self._percentile(50),
            self._percentile(95),
            self._percentile(99),
        )


@dataclass(frozen=True, slots=True)
class WorkerMetricsSnapshot:
    pending_requests: int
    capacity: CapacityCounts
    accepted_requests: int
    published_tokens: int
    outcomes: tuple[tuple[RequestState, FinishReason | ErrorCode, int], ...]
    ttft: LatencySummary
    itl: LatencySummary
    tpot: LatencySummary
    generation: LatencySummary


class WorkerMeasurements:
    """Aggregate accepted requests without retaining request or token identifiers."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._accepted = 0
        self._published = 0
        self._outcomes: Counter[tuple[RequestState, FinishReason | ErrorCode]] = Counter()
        self._ttft = _LatencyHistogram()
        self._itl = _LatencyHistogram()
        self._tpot = _LatencyHistogram()
        self._generation = _LatencyHistogram()

    def accept(self) -> None:
        with self._lock:
            self._accepted += 1

    def publish(
        self,
        arrival: MonotonicTimestamp,
        previous: MonotonicTimestamp | None,
        published: MonotonicTimestamp,
    ) -> None:
        with self._lock:
            self._published += 1
            if previous is None:
                self._ttft.observe(published - arrival)
            else:
                self._itl.observe(published - previous)

    def finish(
        self,
        timing: RequestTiming,
        output_tokens: int,
        state: RequestState,
        reason: FinishReason | ErrorCode,
    ) -> None:
        with self._lock:
            if isinstance(reason, (FinishReason, ErrorCode)):
                self._outcomes[state, reason] += 1
            if timing.generation_terminal is not None:
                self._generation.observe(timing.generation_terminal - timing.arrival)
            if (
                output_tokens >= 2
                and timing.first_token is not None
                and timing.last_token is not None
            ):
                self._tpot.observe((timing.last_token - timing.first_token) // (output_tokens - 1))

    def snapshot(self, pending_requests: int, capacity: CapacityCounts) -> WorkerMetricsSnapshot:
        with self._lock:
            return WorkerMetricsSnapshot(
                pending_requests,
                capacity,
                self._accepted,
                self._published,
                tuple((state, reason, count) for (state, reason), count in self._outcomes.items()),
                self._ttft.snapshot(),
                self._itl.snapshot(),
                self._tpot.snapshot(),
                self._generation.snapshot(),
            )


@dataclass(frozen=True, slots=True)
class InternalLatencies:
    ttft_seconds: float | None
    itl_seconds: tuple[float, ...]
    tpot_seconds: float | None
    generation_seconds: float | None
    stream_seconds: float | None


def analyze_internal_timing(
    timing: RequestTiming,
    token_times: tuple[MonotonicTimestamp, ...],
) -> InternalLatencies:
    """Token times are mailbox publications, including empty text deltas, on one clock."""
    values = (
        timing.arrival,
        timing.admission,
        *token_times,
        timing.generation_terminal,
    )
    present = [value for value in values if value is not None]
    endpoints = (timing.first_token, timing.last_token, timing.transport_terminal)
    if any(
        type(value) is not int or value < 0 for value in (*present, *endpoints) if value is not None
    ):
        raise ValueError("timestamps must be nonnegative integer nanoseconds")
    if present != sorted(present):
        raise ValueError("internal timestamps must be ordered on one monotonic clock")
    # Transport can close before the worker observes cancellation and terminates generation.
    if timing.transport_terminal is not None and timing.transport_terminal < timing.arrival:
        raise ValueError("transport termination must not precede arrival")
    first = token_times[0] if token_times else None
    last = token_times[-1] if token_times else None
    if timing.first_token != first or timing.last_token != last:
        raise ValueError("token timing endpoints disagree with publications")

    def elapsed(end: MonotonicTimestamp | None) -> float | None:
        return None if end is None else (end - timing.arrival) / 1_000_000_000

    gaps = tuple((right - left) / 1_000_000_000 for left, right in pairwise(token_times))
    return InternalLatencies(
        elapsed(first),
        gaps,
        sum(gaps) / len(gaps) if gaps else None,
        elapsed(timing.generation_terminal),
        elapsed(timing.transport_terminal),
    )
