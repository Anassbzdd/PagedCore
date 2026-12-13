from dataclasses import replace
from typing import Any

import pytest

from pagedcore.engine_types import (
    CapacityCounts,
    FinishReason,
    MonotonicTimestamp,
    RequestState,
    RequestTiming,
)
from pagedcore.measurements import LatencySummary, WorkerMeasurements, analyze_internal_timing

pytestmark = pytest.mark.unit


def ns(milliseconds: int) -> MonotonicTimestamp:
    return MonotonicTimestamp(milliseconds * 1_000_000)


def test_synthetic_internal_timing_separates_generation_from_delivery() -> None:
    timing = RequestTiming(ns(100), ns(120), ns(150), ns(190), ns(195), ns(210))
    times = (ns(150), ns(160), ns(190))
    result = analyze_internal_timing(timing, times)
    assert result.ttft_seconds == 0.05
    assert result.itl_seconds == (0.01, 0.03)
    assert result.tpot_seconds == 0.02
    assert result.generation_seconds == 0.095
    assert result.stream_seconds == 0.11

    # The last publication is 90 ms after arrival. Delay both terminal events.
    delayed = analyze_internal_timing(
        replace(timing, generation_terminal=ns(220), transport_terminal=ns(255)), times
    )
    assert delayed == replace(result, generation_seconds=0.12, stream_seconds=0.155)


def test_worker_metrics_pool_token_gaps_and_sample_tpot_once_per_request() -> None:
    measurements = WorkerMeasurements()
    for arrival, publications, terminal, reason in (
        (100, (150, 160, 190), 210, FinishReason.LENGTH),
        (200, (220, 280), 330, FinishReason.EOS),
        (300, (315,), 325, FinishReason.LENGTH),
        (400, (), 410, FinishReason.EOS),
    ):
        measurements.accept()
        times = tuple(ns(value) for value in publications)
        previous = None
        for published in times:
            measurements.publish(ns(arrival), previous, published)
            previous = published
        timing = RequestTiming(
            arrival=ns(arrival),
            first_token=times[0] if times else None,
            last_token=times[-1] if times else None,
            generation_terminal=ns(terminal),
        )
        measurements.finish(timing, len(times), RequestState.COMPLETED, reason)

    snapshot = measurements.snapshot(0, CapacityCounts(8, 8, 0, 0, 0, 0))
    assert (snapshot.accepted_requests, snapshot.published_tokens) == (4, 6)
    assert snapshot.ttft == LatencySummary(3, ns(85), ns(32), ns(50), ns(50))
    # ITL ranks the three individual gaps (10, 30, 60 ms). TPOT ranks two means.
    assert snapshot.itl == LatencySummary(3, ns(100), ns(32), ns(60), ns(60))
    assert snapshot.tpot == LatencySummary(2, ns(80), ns(32), ns(60), ns(60))
    assert snapshot.generation == LatencySummary(4, ns(275), ns(32), ns(130), ns(130))


@pytest.mark.parametrize(
    "records, expected",
    [
        # Two completions overlap. A rejection and a timed-out partial result
        # stay in the interval; only the completed requests earn throughput.
        (
            (
                (1000, 1200, 2000, True, 3),
                (1500, 1600, 1700, False, 0),
                (1250, 1450, 2100, True, 7),
                (2000, 2200, 5000, False, 50),
            ),
            (2.5, 0.5),
        ),
        (((1000, 1000, 5000, False, 50),), (0.0, 0.0)),
        (((1000, 1000, 1000, True, 1),), (None, None)),
        ((), (None, None)),
    ],
)
def test_benchmark_throughput_definition_on_synthetic_records(
    records: tuple[tuple[int, int, int, bool, int], ...],
    expected: tuple[float | None, float | None],
) -> None:
    # Reference example for benchmark analysis. All times are milliseconds on one client clock.
    assert all(scheduled <= dispatch <= terminal for scheduled, dispatch, terminal, _, _ in records)
    duration_ms = max((record[2] for record in records), default=0) - min(
        (record[0] for record in records), default=0
    )
    completed_tokens = [tokens for _, _, _, completed, tokens in records if completed]
    duration_seconds = duration_ms / 1000
    rates = (
        (sum(completed_tokens) / duration_seconds, len(completed_tokens) / duration_seconds)
        if duration_seconds
        else (None, None)
    )
    assert rates == expected


@pytest.mark.parametrize("count", [0, 1])
def test_undefined_token_latencies_are_missing(count: int) -> None:
    times = (ns(10),) if count else ()
    endpoint = ns(10) if count else None
    result = analyze_internal_timing(
        RequestTiming(ns(0), ns(1), endpoint, endpoint, ns(20), ns(30)), times
    )
    assert result.ttft_seconds == (0.01 if count else None)
    assert result.itl_seconds == ()
    assert result.tpot_seconds is None


def test_equal_publication_times_and_unfinished_generation() -> None:
    result = analyze_internal_timing(RequestTiming(ns(5), ns(6), ns(10), ns(10)), (ns(10), ns(10)))
    assert result.itl_seconds == (0.0,)
    assert result.tpot_seconds == 0.0
    assert result.generation_seconds is None
    assert result.stream_seconds is None


@pytest.mark.parametrize("active", [False, True])
@pytest.mark.parametrize("generation_terminal", [None, ns(40)])
def test_disconnect_can_precede_worker_terminal(
    active: bool, generation_terminal: MonotonicTimestamp | None
) -> None:
    times = (ns(20), ns(22)) if active else ()
    timing = RequestTiming(
        arrival=ns(5),
        admission=ns(10) if active else None,
        first_token=times[0] if times else None,
        last_token=times[-1] if times else None,
        generation_terminal=generation_terminal,
        transport_terminal=ns(25),
    )

    result = analyze_internal_timing(timing, times)

    assert result.stream_seconds == 0.02
    assert result.generation_seconds == (None if generation_terminal is None else 0.035)
    assert result.ttft_seconds == (0.015 if active else None)
    assert result.itl_seconds == ((0.002,) if active else ())
    assert result.tpot_seconds == (0.002 if active else None)


@pytest.mark.parametrize(
    "field,value",
    [
        ("arrival", ns(-1)),
        ("admission", ns(60)),
        ("first_token", ns(51)),
        ("last_token", None),
        ("generation_terminal", ns(80)),
        ("transport_terminal", ns(-1)),
    ],
)
def test_inconsistent_timestamps_fail(field: str, value: Any) -> None:
    timing = RequestTiming(ns(0), ns(20), ns(50), ns(90), ns(95), ns(110))
    with pytest.raises(ValueError):
        analyze_internal_timing(replace(timing, **{field: value}), (ns(50), ns(70), ns(90)))


def test_transport_cannot_terminate_before_arrival() -> None:
    timing = RequestTiming(arrival=ns(5), transport_terminal=ns(4))
    with pytest.raises(ValueError):
        analyze_internal_timing(timing, ())


@pytest.mark.parametrize("value", [True, 1.5, "25"])
def test_transport_timestamp_requires_integer_nanoseconds(value: Any) -> None:
    timing = RequestTiming(arrival=ns(0), transport_terminal=value)
    with pytest.raises(ValueError, match="nonnegative integer nanoseconds"):
        analyze_internal_timing(timing, ())
