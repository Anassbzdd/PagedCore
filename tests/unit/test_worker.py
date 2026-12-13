import asyncio
from concurrent.futures import Future
from threading import Event, Thread
from time import monotonic_ns
from unittest.mock import Mock, patch

import pytest
import torch

import pagedcore.requests as requests_module
from pagedcore.config import PagedCoreConfig
from pagedcore.engine_types import (
    CapacityCounts,
    ErrorCode,
    FinishReason,
    GenerationCancelled,
    GenerationCompleted,
    GenerationFailed,
    KVReservation,
    MonotonicTimestamp,
    RequestId,
    RequestState,
    RequestTiming,
    TransportStatus,
)
from pagedcore.kv_cache import KVAllocator, KVStateError
from pagedcore.measurements import analyze_internal_timing
from pagedcore.requests import ActiveRequests, GenerationRequest, PendingRequests, RequestInput
from pagedcore.worker import WorkerIteration, WorkerTerminationRequired

pytestmark = pytest.mark.unit


def make_request(
    config: PagedCoreConfig, name: str, *, limit: int = 4, prompt_tokens: int = 2
) -> GenerationRequest:
    return GenerationRequest(
        RequestInput(
            RequestId(name), MonotonicTimestamp(monotonic_ns()), (1,) * prompt_tokens, limit, False
        ),
        config,
    )


class FakeModel:
    def __init__(self, *, first_tokens: dict[str, int] | None = None) -> None:
        self.calls: list[tuple[str, tuple[str, ...]]] = []
        self.first_tokens = first_tokens or {}

    def prefill(self, request: GenerationRequest, allocator: KVAllocator) -> int:
        self.calls.append(("prefill", (str(request.request_id),)))
        kv = torch.zeros((22, len(request.inputs.prompt_ids), 4, 64), dtype=torch.float16)
        allocator.append(request.request_id, kv, kv)
        return self.first_tokens.get(str(request.request_id), 5)

    def decode(
        self,
        requests: tuple[GenerationRequest, ...],
        tokens: tuple[int, ...],
        allocator: KVAllocator,
    ) -> tuple[int, ...]:
        self.calls.append(("decode", tuple(str(request.request_id) for request in requests)))
        assert tokens == tuple(5 if request.output_tokens == 1 else 6 for request in requests)
        kv = torch.zeros((22, 1, 4, 64), dtype=torch.float16)
        for request in requests:
            allocator.append(request.request_id, kv, kv)
        return (6,) * len(requests)


def make_worker(
    config: PagedCoreConfig,
    model: FakeModel,
    *,
    pending: PendingRequests | None = None,
    pool_blocks: int = 4,
) -> tuple[WorkerIteration, PendingRequests, ActiveRequests, KVAllocator]:
    if pending is None:
        pending = PendingRequests(config)
    active = ActiveRequests(config)
    allocator = KVAllocator(torch.empty((22, 2, pool_blocks, 16, 4, 64), dtype=torch.float16))
    return WorkerIteration(pending, active, allocator, model), pending, active, allocator


@pytest.mark.asyncio
async def test_live_worker_timing_and_ownership(monkeypatch: pytest.MonkeyPatch) -> None:
    now_ns = 0
    monkeypatch.setattr(requests_module, "monotonic_ns", lambda: now_ns)
    decode_times = iter((50_000_000, 90_000_000, 95_000_000))

    class TimedModel(FakeModel):
        def prefill(self, request: GenerationRequest, allocator: KVAllocator) -> int:
            nonlocal now_ns
            assert request.timing == RequestTiming(
                MonotonicTimestamp(0), MonotonicTimestamp(10_000_000)
            )
            now_ns = 30_000_000
            return super().prefill(request, allocator)

        def decode(
            self,
            requests: tuple[GenerationRequest, ...],
            tokens: tuple[int, ...],
            allocator: KVAllocator,
        ) -> tuple[int, ...]:
            nonlocal now_ns
            now_ns = next(decode_times)
            choices = super().decode(requests, tokens, allocator)
            return (2,) if now_ns == 95_000_000 else choices

    config = PagedCoreConfig()
    worker, pending, _, _ = make_worker(config, TimedModel())
    request = make_request(config, "timed", prompt_tokens=16)
    assert request.timing is None
    assert pending.try_enqueue(request)
    assert worker.metrics_snapshot().pending_requests == 1

    now_ns = 10_000_000
    worker.run_once()
    generating = worker.metrics_snapshot()
    assert generating.capacity == CapacityCounts(4, 2, 2, 2, 1, 17)
    assert generating.pending_requests == 0
    assert generating.published_tokens == 2
    assert generating.generation.count == generating.tpot.count == 0
    assert request.timing is not None
    assert request.timing.generation_terminal is None

    worker.run_once()
    worker.run_once()
    terminal = await request.wait_terminal()
    first = await request.next_token()
    middle = await request.next_token()
    last = await request.next_token()
    assert first is not None and middle is not None and last is not None
    assert request.timing == RequestTiming(
        MonotonicTimestamp(0),
        MonotonicTimestamp(10_000_000),
        first.published_at,
        last.published_at,
        terminal.terminal_at,
    )
    assert (first.published_at, middle.published_at, last.published_at, terminal.terminal_at) == (
        30_000_000,
        50_000_000,
        90_000_000,
        95_000_000,
    )
    finished = worker.metrics_snapshot()
    assert finished.accepted_requests == 1
    assert finished.published_tokens == 3
    assert finished.outcomes == ((RequestState.COMPLETED, FinishReason.EOS, 1),)
    assert (finished.ttft.count, finished.ttft.total_ns) == (1, 30_000_000)
    assert (finished.itl.count, finished.itl.total_ns) == (2, 60_000_000)
    assert (finished.itl.p50_ns, finished.itl.p95_ns, finished.itl.p99_ns) == (
        32_000_000,
        40_000_000,
        40_000_000,
    )
    assert (finished.tpot.count, finished.tpot.total_ns) == (1, 30_000_000)
    assert (finished.generation.count, finished.generation.total_ns) == (1, 95_000_000)
    assert finished.capacity == CapacityCounts(4, 2, 2, 2, 1, 19)

    assert request.finish(FinishReason.LENGTH) is terminal
    worker.run_once()
    cleaned = worker.metrics_snapshot()
    assert cleaned.capacity == CapacityCounts(4, 4, 0, 0, 0, 0)
    assert cleaned.outcomes == finished.outcomes
    assert cleaned.generation == finished.generation
    assert generating.capacity.active_slots == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["pending", "prefill", "decode"])
async def test_transport_can_terminate_before_worker_generation(
    monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    now_ns = 10_000_000
    monkeypatch.setattr(requests_module, "monotonic_ns", lambda: now_ns)
    config = PagedCoreConfig()
    model = FakeModel()
    worker, pending, _, _ = make_worker(config, model)
    request = make_request(config, "early-disconnect")
    assert pending.try_enqueue(request)
    token_times = ()
    if stage != "pending":
        now_ns = 20_000_000
        if stage == "prefill":

            def disconnect_during_prefill(request, allocator):
                nonlocal now_ns
                now_ns = 30_000_000
                request.finish_transport(
                    TransportStatus.DISCONNECTED,
                    None,
                    cancel_reason=ErrorCode.CLIENT_DISCONNECTED,
                )
                timing = request.timing
                assert timing.generation_terminal is None
                assert analyze_internal_timing(timing, ()).generation_seconds is None
                now_ns = 40_000_000
                return 5

            monkeypatch.setattr(model, "prefill", disconnect_during_prefill)
            worker.run_once()
        else:
            worker.run_once()
            events = [await request.next_token() for _ in range(request.output_tokens)]
            assert all(event is not None for event in events)
            token_times = tuple(event.published_at for event in events)
            assert token_times == (20_000_000, 20_000_000)

    if stage != "prefill":
        now_ns = 30_000_000
        request.finish_transport(
            TransportStatus.DISCONNECTED,
            None,
            cancel_reason=ErrorCode.CLIENT_DISCONNECTED,
        )
        timing = request.timing
        assert timing is not None and timing.generation_terminal is None
        assert analyze_internal_timing(timing, token_times).generation_seconds is None

    now_ns = 40_000_000
    worker.run_once()
    terminal = await request.wait_terminal()
    timing = request.timing
    assert timing is not None
    assert isinstance(terminal, GenerationCancelled)
    assert terminal.reason is ErrorCode.CLIENT_DISCONNECTED
    assert timing.generation_terminal == terminal.terminal_at == 40_000_000
    assert timing.transport_terminal == 30_000_000
    assert timing.admission == (None if stage == "pending" else 20_000_000)
    assert timing.first_token == timing.last_token == (20_000_000 if stage == "decode" else None)
    result = analyze_internal_timing(timing, token_times)
    assert result.generation_seconds == 0.03
    assert result.stream_seconds == 0.02
    worker.run_once()
    assert worker.metrics_snapshot().capacity == CapacityCounts(4, 4, 0, 0, 0, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["pending_cancel", "eos", "slow_consumer", "model_failure"])
async def test_worker_metrics_count_only_successful_publications(
    monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    stamps = iter(range(0, 100_000_000, 1_000_000))
    monkeypatch.setattr(requests_module, "monotonic_ns", lambda: next(stamps))
    config = PagedCoreConfig(token_queue_size=1, max_pending_requests=1)
    model = FakeModel(first_tokens={"private-id": 2} if outcome == "eos" else None)
    if outcome == "model_failure":
        monkeypatch.setattr(model, "prefill", Mock(side_effect=RuntimeError("private detail")))
    worker, pending, _, _ = make_worker(config, model)
    request = make_request(config, "private-id")
    assert pending.try_enqueue(request)
    rejected = make_request(config, "rejected")
    assert not pending.try_enqueue(rejected)
    assert rejected.timing is None
    if outcome == "pending_cancel":
        request.signal_cancel(ErrorCode.CLIENT_DISCONNECTED)

    worker.run_once()
    worker.run_once()

    timing = request.timing
    assert timing is not None and timing.generation_terminal is not None
    if outcome == "pending_cancel":
        assert timing.admission is None
    else:
        assert timing.admission == 1_000_000
    metrics = worker.metrics_snapshot()
    published = int(outcome == "slow_consumer")
    assert metrics.accepted_requests == metrics.generation.count == 1
    assert metrics.published_tokens == metrics.ttft.count == published
    assert metrics.itl.count == metrics.tpot.count == 0
    assert metrics.itl.p99_ns is metrics.tpot.p99_ns is None
    assert timing.first_token == timing.last_token == (2_000_000 if published else None)
    expected_outcomes = {
        "pending_cancel": (RequestState.CANCELLED, ErrorCode.CLIENT_DISCONNECTED),
        "eos": (RequestState.COMPLETED, FinishReason.EOS),
        "slow_consumer": (RequestState.CANCELLED, ErrorCode.SLOW_CONSUMER),
        "model_failure": (RequestState.FAILED, ErrorCode.WORKER_FAILURE),
    }
    assert metrics.outcomes == ((*expected_outcomes[outcome], 1),)
    assert metrics.capacity == CapacityCounts(4, 4, 0, 0, 0, 0)
    assert "private" not in repr(metrics)


@pytest.mark.asyncio
async def test_foreign_thread_cannot_consume_or_run_worker_iteration() -> None:
    config = PagedCoreConfig()
    worker, pending, active, allocator = make_worker(config, FakeModel())
    request = make_request(config, "cancelled")
    assert pending.try_enqueue(request)
    request.signal_cancel(ErrorCode.CLIENT_DISCONNECTED)

    with pytest.raises(RuntimeError, match="model worker"):
        await asyncio.to_thread(worker.run_once)
    with pytest.raises(RuntimeError, match="model worker"):
        await asyncio.to_thread(worker.run_forever)
    with pytest.raises(RuntimeError, match="model worker"):
        await asyncio.to_thread(pending.remove_cancelled)

    assert pending.peek() is request
    assert active.snapshot() == ()
    assert allocator.capacity().owned_blocks == 0
    worker.run_once()
    assert pending.peek() is None


@pytest.mark.asyncio
async def test_enqueue_between_idle_check_and_wait_is_not_lost() -> None:
    class IdleAgain(Exception):
        pass

    config = PagedCoreConfig()
    pending = PendingRequests(config)
    request = make_request(config, "new")
    model = FakeModel()
    loop = asyncio.get_running_loop()
    entering_wait = asyncio.Event()
    enqueued = Event()
    wait = pending._work_ready.wait

    def wait_at_idle() -> None:
        if enqueued.is_set():
            raise IdleAgain
        loop.call_soon_threadsafe(entering_wait.set)
        assert enqueued.wait(timeout=5)
        assert wait(timeout=5)

    def run_worker() -> None:
        worker, _, active, allocator = make_worker(config, model, pending=pending)
        run_once = worker.run_once
        iterations = 0

        def run_bounded_iteration() -> None:
            nonlocal iterations
            iterations += 1
            assert iterations <= 10, "Worker did not return to idle"
            run_once()

        with (
            patch.object(worker, "run_once", side_effect=run_bounded_iteration),
            patch.object(pending._work_ready, "wait", side_effect=wait_at_idle),
            pytest.raises(IdleAgain),
        ):
            worker.run_forever()
        assert len(pending) == 0
        assert active.snapshot() == ()
        assert allocator.capacity() == CapacityCounts(4, 4, 0, 0, 0, 0)

    thread = asyncio.create_task(asyncio.to_thread(run_worker))
    try:
        await asyncio.wait_for(entering_wait.wait(), timeout=5)
        assert pending.try_enqueue(request)
    finally:
        enqueued.set()
        await asyncio.wait_for(thread, timeout=10)

    assert model.calls == [("prefill", ("new",))] + [("decode", ("new",))] * 3
    outcome = await asyncio.wait_for(request.wait_terminal(), timeout=5)
    assert isinstance(outcome, GenerationCompleted)
    assert outcome.output_tokens == 4


@pytest.mark.asyncio
async def test_stop_wakes_idle_worker_even_before_it_enters_event_wait() -> None:
    config = PagedCoreConfig()
    pending = PendingRequests(config)
    model = FakeModel()
    entering_wait = Event()
    allow_wait = Event()
    ready: Future[WorkerIteration] = Future()
    wait = pending._work_ready.wait

    def wait_at_idle() -> None:
        entering_wait.set()
        assert allow_wait.wait(timeout=5)
        assert wait(timeout=5), "Worker stop wakeup was lost"

    def run_worker() -> None:
        worker, _, active, allocator = make_worker(config, model, pending=pending)
        ready.set_result(worker)
        worker.run_forever()
        assert not active.snapshot()
        assert allocator.capacity() == CapacityCounts(4, 4, 0, 0, 0, 0)

    with patch.object(pending._work_ready, "wait", side_effect=wait_at_idle) as idle_wait:
        thread = Thread(target=run_worker, daemon=True)
        thread.start()
        try:
            worker = ready.result(timeout=5)
            assert await asyncio.to_thread(entering_wait.wait, 5)
            worker.request_stop()
            worker.request_stop()
            assert not worker.is_ready
            assert not pending.try_enqueue(make_request(config, "late"))
            allow_wait.set()
            await asyncio.to_thread(worker.stop, timeout=5)
        finally:
            pending.request_stop()
            allow_wait.set()
            thread.join(5)
    idle_wait.assert_called_once_with()
    assert not thread.is_alive()
    assert not model.calls


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("phase", "stuck"),
    [
        pytest.param("prefill", False, id="graceful-prefill"),
        pytest.param("decode", False, id="graceful-decode"),
        pytest.param("decode", True, id="stuck-decode"),
    ],
)
async def test_stop_during_model_call_drains_work_or_reports_timeout(
    phase: str, stuck: bool
) -> None:
    config = PagedCoreConfig()
    pending = PendingRequests(config)
    running = make_request(config, "running")
    queued = make_request(config, "queued")
    assert pending.try_enqueue(running)
    assert pending.try_enqueue(queued)
    in_model = Event()
    allow_model_return = Event()

    class BlockingModel(FakeModel):
        def prefill(self, request: GenerationRequest, allocator: KVAllocator) -> int:
            token = super().prefill(request, allocator)
            if phase == "prefill":
                self.wait_in_model(allocator)
            return token

        def decode(
            self,
            requests: tuple[GenerationRequest, ...],
            tokens: tuple[int, ...],
            allocator: KVAllocator,
        ) -> tuple[int, ...]:
            choices = super().decode(requests, tokens, allocator)
            self.wait_in_model(allocator)
            return choices

        def wait_in_model(self, allocator: KVAllocator) -> None:
            before = allocator.capacity()
            assert before.owned_blocks == before.reserved_blocks == before.active_slots == 1
            in_model.set()
            assert allow_model_return.wait(timeout=10)
            assert allocator.capacity() == before

    model = BlockingModel()
    ready: Future[tuple[WorkerIteration, Mock]] = Future()
    final_capacity: Future[CapacityCounts] = Future()

    def run_worker() -> None:
        worker, _, active, allocator = make_worker(config, model, pending=pending)
        with patch.object(allocator, "release_all", wraps=allocator.release_all) as release:
            ready.set_result((worker, release))
            worker.run_forever()
            assert not active.snapshot()
            final_capacity.set_result(allocator.capacity())

    thread = Thread(target=run_worker, daemon=True)
    thread.start()
    try:
        worker, release = ready.result(timeout=5)
        assert await asyncio.to_thread(in_model.wait, 5)
        if stuck:
            with pytest.raises(WorkerTerminationRequired, match="shutdown budget"):
                await asyncio.to_thread(worker.stop, timeout=0.01)
            assert thread.is_alive()
        else:
            worker.request_stop()
        assert not worker.is_ready
        assert not pending.try_enqueue(make_request(config, "late"))
        assert running.cancellation_reason is ErrorCode.SERVER_SHUTDOWN
        assert queued.cancellation_reason is ErrorCode.SERVER_SHUTDOWN
        release.assert_not_called()
        assert len(pending) == 1
        if not stuck:
            allow_model_return.set()
            await asyncio.to_thread(worker.stop, timeout=5)
    finally:
        # Unblock the fake only after checking that a timed-out join did not reclaim it.
        pending.request_stop()
        allow_model_return.set()
        thread.join(5)

    assert not thread.is_alive()
    release.assert_called_once_with(running.request_id)
    assert final_capacity.result(timeout=0) == CapacityCounts(4, 4, 0, 0, 0, 0)
    assert not pending
    for request, count in ((running, int(phase == "decode")), (queued, 0)):
        outcome = await asyncio.wait_for(request.wait_terminal(), timeout=5)
        assert isinstance(outcome, GenerationCancelled)
        assert outcome.reason is ErrorCode.SERVER_SHUTDOWN
        assert outcome.output_tokens == count
        assert await asyncio.wait_for(request.next_token(), timeout=5) is None
    assert model.calls == (
        [("prefill", ("running",)), ("decode", ("running",))]
        if phase == "decode"
        else [("prefill", ("running",))]
    )


@pytest.mark.asyncio
async def test_stop_racing_with_reservation_rolls_back_before_prefill() -> None:
    config = PagedCoreConfig()
    model = FakeModel()
    worker, pending, active, allocator = make_worker(config, model)
    request = make_request(config, "queued")
    assert pending.try_enqueue(request)
    create = allocator.create

    def reserve_then_stop(reservation: KVReservation) -> None:
        create(reservation)
        worker.request_stop()

    with patch.object(allocator, "create", side_effect=reserve_then_stop):
        worker.run_forever()

    assert not model.calls
    assert not pending
    assert not active.snapshot()
    assert allocator.capacity() == CapacityCounts(4, 4, 0, 0, 0, 0)
    outcome = await asyncio.wait_for(request.wait_terminal(), timeout=5)
    assert isinstance(outcome, GenerationCancelled)
    assert outcome.reason is ErrorCode.SERVER_SHUTDOWN


@pytest.mark.asyncio
@pytest.mark.parametrize("admit_first", [False, True])
async def test_cancellation_signals_worker_for_pending_and_active_requests(
    admit_first: bool,
) -> None:
    config = PagedCoreConfig()
    worker, pending, active, allocator = make_worker(config, FakeModel())
    request = make_request(config, "cancelled")
    assert pending.try_enqueue(request)
    if admit_first:
        worker.run_once()
        assert active.snapshot() == (request,)

    pending._work_ready.clear()
    await asyncio.to_thread(request.signal_cancel, ErrorCode.CLIENT_DISCONNECTED)
    assert pending._work_ready.is_set()

    worker.run_once()
    assert len(pending) == 0
    assert active.snapshot() == ()
    assert allocator.capacity() == CapacityCounts(4, 4, 0, 0, 0, 0)
    outcome = await asyncio.wait_for(request.wait_terminal(), timeout=5)
    assert isinstance(outcome, GenerationCancelled)
    assert outcome.reason is ErrorCode.CLIENT_DISCONNECTED


@pytest.mark.asyncio
async def test_one_prefill_then_one_decode_batch_per_iteration() -> None:
    config = PagedCoreConfig()
    model = FakeModel()
    worker, pending, active, allocator = make_worker(config, model)
    requests = [make_request(config, name) for name in ("a", "b", "c")]
    assert all(pending.try_enqueue(request) for request in requests)

    worker.run_once()
    assert model.calls == [("prefill", ("a",)), ("decode", ("a",))]
    assert active.snapshot() == (requests[0],)
    assert pending.peek() is requests[1]
    assert allocator.capacity() == CapacityCounts(4, 3, 1, 1, 1, 3)

    worker.run_once()
    assert model.calls[-2:] == [("prefill", ("b",)), ("decode", ("a", "b"))]
    assert active.snapshot() == tuple(requests[:2])
    assert pending.peek() is requests[2]
    assert allocator.capacity() == CapacityCounts(4, 2, 2, 2, 2, 7)


@pytest.mark.asyncio
async def test_worker_preserves_fifo_until_cleanup_returns_credits() -> None:
    config = PagedCoreConfig()
    model = FakeModel()
    worker, pending, active, allocator = make_worker(config, model)
    resident = make_request(config, "resident", prompt_tokens=15, limit=3)
    head = make_request(config, "head", prompt_tokens=33, limit=2)
    follower = make_request(config, "follower", limit=2)
    assert all(pending.try_enqueue(request) for request in (resident, head, follower))

    worker.run_once()
    # Three physical blocks are free, but only two unreserved credits remain.
    assert allocator.capacity() == CapacityCounts(4, 3, 1, 2, 1, 16)
    assert active.has_slot()

    worker.run_once()
    assert model.calls == [
        ("prefill", ("resident",)),
        ("decode", ("resident",)),
        ("decode", ("resident",)),
    ]
    assert resident.state is RequestState.COMPLETED
    assert active.snapshot() == (resident,)
    assert pending.peek() is head
    assert len(pending) == 2
    assert allocator.capacity() == CapacityCounts(4, 2, 2, 2, 1, 17)
    for request in (head, follower):
        assert request.state is RequestState.PENDING
        with pytest.raises(KeyError):
            allocator.block_table(request.request_id)

    worker.run_once()
    assert model.calls[-2:] == [("prefill", ("head",)), ("decode", ("head",))]
    assert active.snapshot() == (head,)
    assert pending.peek() is follower
    assert allocator.capacity() == CapacityCounts(4, 1, 3, 3, 1, 34)

    worker.run_once()
    assert model.calls[-2:] == [("prefill", ("follower",)), ("decode", ("follower",))]
    assert active.snapshot() == (follower,)
    assert not pending
    worker.run_once()
    assert active.snapshot() == ()
    assert allocator.capacity() == CapacityCounts(4, 4, 0, 0, 0, 0)


@pytest.mark.asyncio
async def test_worker_enforces_default_32_slot_limit_with_spare_credits() -> None:
    config = PagedCoreConfig(token_queue_size=34)
    model = FakeModel()
    worker, pending, active, allocator = make_worker(config, model, pool_blocks=100)
    requests = tuple(make_request(config, str(index), limit=34) for index in range(33))
    waiting = requests[-1]
    assert all(pending.try_enqueue(request) for request in requests)

    for count in range(1, 33):
        worker.run_once()
        assert active.snapshot() == requests[:count]
    counts = allocator.capacity()
    assert counts.active_slots == 32
    assert counts.total_blocks - counts.reserved_blocks >= waiting.inputs.required_kv_blocks
    assert pending.peek() is waiting

    call_count = len(model.calls)
    worker.run_once()
    assert model.calls[call_count:] == [
        ("decode", tuple(str(request.request_id) for request in requests[:32])),
    ]
    assert requests[0].state is RequestState.COMPLETED
    assert waiting.state is RequestState.PENDING
    assert active.snapshot() == requests[:32]
    assert pending.peek() is waiting

    worker.run_once()
    assert model.calls[-2:] == [
        ("prefill", (str(waiting.request_id),)),
        ("decode", tuple(str(request.request_id) for request in requests[1:])),
    ]
    assert active.snapshot() == requests[1:]
    assert allocator.capacity().active_slots == 32
    assert not pending
    with pytest.raises(KeyError):
        allocator.block_table(requests[0].request_id)

    for request in requests[1:]:
        request.signal_cancel(ErrorCode.CLIENT_DISCONNECTED)
    worker.run_once()
    assert active.snapshot() == ()
    assert allocator.capacity() == CapacityCounts(100, 100, 0, 0, 0, 0)


@pytest.mark.asyncio
async def test_arrivals_during_decode_join_next_batch_without_skipping_active_requests() -> None:
    config = PagedCoreConfig()
    model = FakeModel()
    worker, pending, active, allocator = make_worker(config, model)
    first, second, third = (make_request(config, name) for name in ("a", "b", "c"))
    arrivals = iter((second, third))
    decode = model.decode
    assert pending.try_enqueue(first)

    def enqueue_during_decode(
        requests: tuple[GenerationRequest, ...], tokens: tuple[int, ...], pool: KVAllocator
    ) -> tuple[int, ...]:
        assert pending.try_enqueue(next(arrivals))
        return decode(requests, tokens, pool)

    with patch.object(model, "decode", side_effect=enqueue_during_decode):
        worker.run_once()
        assert second.state is RequestState.PENDING
        assert active.snapshot() == (first,)
        worker.run_once()
        assert third.state is RequestState.PENDING
        assert active.snapshot() == (first, second)
        assert (first.output_tokens, second.output_tokens) == (3, 2)
    worker.run_once()
    assert (first.output_tokens, second.output_tokens, third.output_tokens) == (4, 3, 2)
    assert first.state is RequestState.COMPLETED
    worker.run_once()
    worker.run_once()
    worker.run_once()

    assert model.calls == [
        ("prefill", ("a",)),
        ("decode", ("a",)),
        ("prefill", ("b",)),
        ("decode", ("a", "b")),
        ("prefill", ("c",)),
        ("decode", ("a", "b", "c")),
        ("decode", ("b", "c")),
        ("decode", ("c",)),
    ]
    assert all(request.output_tokens == 4 for request in (first, second, third))
    assert not pending
    assert active.snapshot() == ()
    assert allocator.capacity() == CapacityCounts(4, 4, 0, 0, 0, 0)


@pytest.mark.asyncio
async def test_cleanup_releases_finished_request_before_next_admission() -> None:
    config = PagedCoreConfig(max_active_sequences=1)
    model = FakeModel()
    worker, pending, active, allocator = make_worker(config, model)
    first, second = (make_request(config, name, limit=2) for name in ("first", "second"))
    assert pending.try_enqueue(first)
    assert pending.try_enqueue(second)

    worker.run_once()
    assert first.state is RequestState.COMPLETED
    assert active.snapshot() == (first,)
    assert pending.peek() is second
    assert allocator.capacity() == CapacityCounts(4, 3, 1, 1, 1, 3)

    worker.run_once()
    assert model.calls == [
        ("prefill", ("first",)),
        ("decode", ("first",)),
        ("prefill", ("second",)),
        ("decode", ("second",)),
    ]
    assert active.snapshot() == (second,)
    assert allocator.capacity() == CapacityCounts(4, 3, 1, 1, 1, 3)
    outcome = await first.wait_terminal()
    assert isinstance(outcome, GenerationCompleted)
    assert outcome.finish_reason is FinishReason.LENGTH


@pytest.mark.asyncio
async def test_cancelled_active_request_is_cleaned_before_admission() -> None:
    config = PagedCoreConfig(max_active_sequences=1)
    model = FakeModel()
    worker, pending, active, allocator = make_worker(config, model)
    first, second = (make_request(config, name) for name in ("first", "second"))
    assert pending.try_enqueue(first)
    assert pending.try_enqueue(second)
    worker.run_once()

    first.signal_cancel(ErrorCode.CLIENT_DISCONNECTED)
    worker.run_once()
    assert active.snapshot() == (second,)
    assert allocator.capacity() == CapacityCounts(4, 3, 1, 1, 1, 3)
    outcome = await first.wait_terminal()
    assert isinstance(outcome, GenerationCancelled)
    assert outcome.reason is ErrorCode.CLIENT_DISCONNECTED


@pytest.mark.asyncio
async def test_prefill_eos_emits_no_token_and_skips_decode() -> None:
    config = PagedCoreConfig()
    model = FakeModel(first_tokens={"eos": 2})
    worker, pending, active, allocator = make_worker(config, model)
    request = make_request(config, "eos")
    assert pending.try_enqueue(request)

    worker.run_once()
    assert model.calls == [("prefill", ("eos",))]
    outcome = await request.wait_terminal()
    assert isinstance(outcome, GenerationCompleted)
    assert outcome.finish_reason is FinishReason.EOS
    assert outcome.output_tokens == 0
    assert active.snapshot() == (request,)

    worker.run_once()
    assert not active.snapshot()
    assert allocator.capacity() == CapacityCounts(4, 4, 0, 0, 0, 0)
    worker.run_once()
    assert allocator.capacity() == CapacityCounts(4, 4, 0, 0, 0, 0)


@pytest.mark.asyncio
async def test_pending_cancellation_is_removed_before_admitting_next_head() -> None:
    config = PagedCoreConfig()
    model = FakeModel()
    worker, pending, active, allocator = make_worker(config, model)
    cancelled, next_request = (make_request(config, name) for name in ("cancelled", "next"))
    assert pending.try_enqueue(cancelled)
    assert pending.try_enqueue(next_request)
    cancelled.signal_cancel(ErrorCode.CLIENT_DISCONNECTED)

    worker.run_once()
    assert model.calls == [("prefill", ("next",)), ("decode", ("next",))]
    assert active.snapshot() == (next_request,)
    assert allocator.capacity() == CapacityCounts(4, 3, 1, 1, 1, 3)
    outcome = await cancelled.wait_terminal()
    assert isinstance(outcome, GenerationCancelled)
    assert outcome.reason is ErrorCode.CLIENT_DISCONNECTED


@pytest.mark.asyncio
async def test_one_token_limit_finishes_after_prefill_without_decode() -> None:
    config = PagedCoreConfig()
    model = FakeModel()
    worker, pending, active, allocator = make_worker(config, model)
    request = make_request(config, "one", limit=1)
    assert pending.try_enqueue(request)

    worker.run_once()
    assert model.calls == [("prefill", ("one",))]
    outcome = await request.wait_terminal()
    assert isinstance(outcome, GenerationCompleted)
    assert outcome.finish_reason is FinishReason.LENGTH
    assert outcome.output_tokens == 1
    assert active.snapshot() == (request,)
    assert allocator.capacity() == CapacityCounts(4, 3, 1, 1, 1, 2)


@pytest.mark.asyncio
async def test_cancellation_after_admission_prevents_prefill() -> None:
    config = PagedCoreConfig()
    model = FakeModel()
    worker, pending, active, allocator = make_worker(config, model)
    request = make_request(config, "cancelled")
    assert pending.try_enqueue(request)
    admit = active.try_admit_next

    def admit_then_cancel(queue: PendingRequests, pool: KVAllocator) -> GenerationRequest | None:
        admitted = admit(queue, pool)
        if admitted is not None:
            admitted.signal_cancel(ErrorCode.CLIENT_DISCONNECTED)
        return admitted

    with patch.object(active, "try_admit_next", side_effect=admit_then_cancel):
        worker.run_once()
    assert model.calls == []
    assert request.state is RequestState.CANCELLED
    outcome = await asyncio.wait_for(request.wait_terminal(), timeout=5)
    assert isinstance(outcome, GenerationCancelled)
    assert outcome.reason is ErrorCode.CLIENT_DISCONNECTED
    assert outcome.output_tokens == 0
    assert allocator.capacity() == CapacityCounts(4, 4, 0, 1, 1, 0)
    worker.run_once()
    assert active.snapshot() == ()
    assert allocator.capacity() == CapacityCounts(4, 4, 0, 0, 0, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_at", [RequestState.PREFILLING, RequestState.DECODING])
async def test_cancellation_during_model_call_suppresses_token_and_releases_at_next_boundary(
    cancel_at: RequestState,
) -> None:
    config = PagedCoreConfig()
    model = FakeModel()
    worker, pending, active, allocator = make_worker(config, model)
    resident = make_request(config, "resident")
    cancelled = make_request(config, "cancelled")
    assert pending.try_enqueue(resident)
    worker.run_once()
    assert pending.try_enqueue(cancelled)

    prefill = model.prefill
    decode = model.decode

    def cancel_in_prefill(request: GenerationRequest, pool: KVAllocator) -> int:
        token = prefill(request, pool)
        assert request is cancelled
        assert request.state is RequestState.PREFILLING
        request.signal_cancel(ErrorCode.CLIENT_DISCONNECTED)
        return token

    def cancel_in_decode(
        requests: tuple[GenerationRequest, ...], tokens: tuple[int, ...], pool: KVAllocator
    ) -> tuple[int, ...]:
        choices = decode(requests, tokens, pool)
        assert cancelled in requests
        assert cancelled.state is RequestState.DECODING
        cancelled.signal_cancel(ErrorCode.CLIENT_DISCONNECTED)
        return choices

    if cancel_at is RequestState.PREFILLING:
        with patch.object(model, "prefill", side_effect=cancel_in_prefill):
            worker.run_once()
        assert model.calls[-1] == ("decode", ("resident",))
        prior_tokens = 0
    else:
        with patch.object(model, "decode", side_effect=cancel_in_decode):
            worker.run_once()
        assert model.calls[-1] == ("decode", ("resident", "cancelled"))
        prior_tokens = 1

    outcome = await asyncio.wait_for(cancelled.wait_terminal(), timeout=5)
    assert isinstance(outcome, GenerationCancelled)
    assert outcome.reason is ErrorCode.CLIENT_DISCONNECTED
    assert outcome.output_tokens == prior_tokens
    assert await asyncio.wait_for(cancelled.next_token(), timeout=5) is None
    assert resident.output_tokens == 3
    assert active.snapshot() == (resident, cancelled)
    assert allocator.capacity() == CapacityCounts(4, 2, 2, 2, 2, 6 + prior_tokens)
    assert allocator.block_table(cancelled.request_id)

    worker.run_once()
    assert resident.output_tokens == 4
    assert active.snapshot() == (resident,)
    assert allocator.capacity() == CapacityCounts(4, 3, 1, 1, 1, 5)
    with pytest.raises(KeyError):
        allocator.block_table(cancelled.request_id)
    worker.run_once()
    assert not pending
    assert active.snapshot() == ()
    assert allocator.capacity() == CapacityCounts(4, 4, 0, 0, 0, 0)


@pytest.mark.asyncio
async def test_slow_consumer_releases_capacity_without_stalling_another_request() -> None:
    config = PagedCoreConfig(token_queue_size=2)
    model = FakeModel()
    slow = make_request(config, "slow")
    healthy = make_request(config, "healthy", limit=2)
    finished: Future[None] = Future()

    def run_worker() -> None:
        try:
            worker, pending, active, allocator = make_worker(config, model)
            assert pending.try_enqueue(slow)
            worker.run_once()
            assert slow.output_tokens == 2
            assert pending.try_enqueue(healthy)
            worker.run_once()
            assert slow.state is RequestState.CANCELLED
            assert healthy.state is RequestState.COMPLETED
            assert active.snapshot() == (slow, healthy)
            assert allocator.capacity() == CapacityCounts(4, 2, 2, 2, 2, 7)

            worker.run_once()
            assert not pending
            assert active.snapshot() == ()
            assert allocator.capacity() == CapacityCounts(4, 4, 0, 0, 0, 0)
        except Exception as error:
            finished.set_exception(error)
        else:
            finished.set_result(None)

    Thread(target=run_worker, daemon=True).start()
    await asyncio.wait_for(asyncio.shield(asyncio.wrap_future(finished)), timeout=5)

    assert model.calls[-1] == ("decode", ("slow", "healthy"))
    outcome = await asyncio.wait_for(slow.wait_terminal(), timeout=5)
    assert isinstance(outcome, GenerationCancelled)
    assert outcome.reason is ErrorCode.SLOW_CONSUMER
    assert outcome.output_tokens == 2
    assert await asyncio.wait_for(slow.next_token(), timeout=5) is None
    completed = await asyncio.wait_for(healthy.wait_terminal(), timeout=5)
    assert isinstance(completed, GenerationCompleted)
    assert completed.output_tokens == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["prefill", "decode", "decode_count"])
async def test_recoverable_model_failure_releases_only_affected_requests(fault: str) -> None:
    config = PagedCoreConfig()
    model = FakeModel()
    worker, pending, active, allocator = make_worker(config, model)
    running = make_request(config, "running", limit=3)
    failed = make_request(config, "failed")
    assert pending.try_enqueue(running)
    worker.run_once()
    assert pending.try_enqueue(failed)
    prefill, decode = model.prefill, model.decode

    def fail_prefill(request: GenerationRequest, pool: KVAllocator) -> int:
        prefill(request, pool)
        raise RuntimeError("injected prefill failure after writing KV")

    def fail_decode(
        requests: tuple[GenerationRequest, ...], tokens: tuple[int, ...], pool: KVAllocator
    ) -> tuple[int, ...]:
        assert requests == (running, failed)
        decode(requests, tokens, pool)
        if fault == "decode_count":
            return (6,)
        raise RuntimeError("injected decode failure after writing KV")

    with patch.object(
        model,
        "prefill" if fault == "prefill" else "decode",
        side_effect=fail_prefill if fault == "prefill" else fail_decode,
    ):
        worker.run_once()

    affected = (failed,) if fault == "prefill" else (running, failed)
    for request in affected:
        outcome = await asyncio.wait_for(request.wait_terminal(), timeout=5)
        assert isinstance(outcome, GenerationFailed)
        assert outcome.error.code is ErrorCode.WORKER_FAILURE
        assert outcome.error.message == "Generation failed."
        assert await request.next_token() is None
    if fault == "prefill":
        assert isinstance(await running.wait_terminal(), GenerationCompleted)
    assert allocator.capacity().owned_blocks == 2
    following = make_request(config, "following", limit=1)
    assert pending.try_enqueue(following)
    with patch.object(allocator, "release_all", wraps=allocator.release_all) as release:
        worker.run_once()
        worker.run_once()
        worker.run_once()
        assert [call.args[0] for call in release.call_args_list] == [
            running.request_id,
            failed.request_id,
            following.request_id,
        ]
    assert isinstance(await following.wait_terminal(), GenerationCompleted)
    assert worker.is_ready
    assert not active.snapshot()
    assert allocator.capacity() == CapacityCounts(4, 4, 0, 0, 0, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["token", "terminal_during_cleanup", "terminal_unavailable"])
async def test_notification_fault_does_not_strand_request_ownership(fault: str) -> None:
    config = PagedCoreConfig()
    worker, pending, active, allocator = make_worker(config, FakeModel())
    request = make_request(config, "notify")
    assert pending.try_enqueue(request)
    if fault == "terminal_during_cleanup":
        worker.run_once()
        await asyncio.sleep(0)  # Observe the existing notification before cancellation.
        request.signal_cancel(ErrorCode.CLIENT_DISCONNECTED)

    waiter = None
    if fault != "terminal_unavailable":
        waiter = asyncio.create_task(request.wait_terminal())
        await asyncio.sleep(0)
    loop = asyncio.get_running_loop()
    schedule = loop.call_soon_threadsafe
    failures = 0

    def reject_notification(callback):
        nonlocal failures
        if failures == 0 or fault == "terminal_unavailable":
            failures += 1
            raise RuntimeError("injected rejection on an open loop")
        return schedule(callback)

    with patch.object(loop, "call_soon_threadsafe", side_effect=reject_notification):
        worker.run_once()
        worker.run_once()

    assert failures == (3 if fault == "terminal_unavailable" else 1)
    outcome = await asyncio.wait_for(waiter or request.wait_terminal(), timeout=5)
    if fault == "terminal_during_cleanup":
        assert isinstance(outcome, GenerationCancelled)
        assert outcome.reason is ErrorCode.CLIENT_DISCONNECTED
    else:
        assert isinstance(outcome, GenerationFailed)
        assert outcome.error.code is ErrorCode.WORKER_FAILURE
        assert outcome.output_tokens == 0
    assert await request.next_token() is None
    assert worker.is_ready
    assert not active.snapshot()
    assert allocator.capacity() == CapacityCounts(4, 4, 0, 0, 0, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fault", ["ownership", "ownership_mismatch", "cuda", "release_before", "release_after"]
)
async def test_unsafe_failure_stops_serving_without_retrying_cleanup(fault: str) -> None:
    config = PagedCoreConfig()
    model = FakeModel()
    worker, pending, active, allocator = make_worker(config, model)
    running = make_request(config, "running")
    waiting = make_request(config, "waiting")
    assert pending.try_enqueue(running)
    worker.run_once()
    assert pending.try_enqueue(waiting)
    original_release = allocator.release_all

    def fail_release(request_id: RequestId) -> None:
        if fault == "release_after":
            original_release(request_id)
        raise RuntimeError("injected cleanup failure")

    def fail_prefill(request: GenerationRequest, pool: KVAllocator) -> int:
        if fault == "ownership":
            raise KVStateError("injected ownership failure")
        if fault == "ownership_mismatch":
            original_release(request.request_id)
        raise RuntimeError("injected model failure")

    if fault.startswith("release_"):
        running.signal_cancel(ErrorCode.CLIENT_DISCONNECTED)
        stage = patch.object(allocator, "release_all", side_effect=fail_release)
    else:
        stage = patch.object(model, "prefill", side_effect=fail_prefill)

    device = torch.device("cuda" if fault == "cuda" else "cpu")
    with (
        patch.object(KVAllocator, "device", device),
        patch.object(allocator, "release_all", wraps=original_release) as release,
        stage as failing_operation,
    ):
        with pytest.raises(WorkerTerminationRequired, match="Process termination required"):
            worker.run_forever()
        assert not worker.is_ready
        assert not pending.try_enqueue(make_request(config, "new"))
        with pytest.raises(WorkerTerminationRequired, match="Process termination required"):
            worker.run_once()
        assert failing_operation.call_count == 1
        release.assert_not_called()

    assert not pending
    assert isinstance(await waiting.wait_terminal(), GenerationFailed)
    assert isinstance(
        await running.wait_terminal(),
        GenerationCancelled if fault.startswith("release_") else GenerationFailed,
    )
    assert active.snapshot() == ((running,) if fault.startswith("release_") else (running, waiting))
    assert allocator.capacity().owned_blocks == (0 if fault == "release_after" else 1)


def test_closed_loop_during_publication_releases_worker_ownership() -> None:
    config = PagedCoreConfig()
    worker, pending, active, allocator = make_worker(config, FakeModel())
    loop = asyncio.new_event_loop()

    async def prepare() -> GenerationRequest:
        return make_request(config, "closed")

    try:
        request = loop.run_until_complete(prepare())
        assert pending.try_enqueue(request)
        schedule = loop.call_soon_threadsafe

        def close_then_schedule(callback):
            loop.close()
            return schedule(callback)

        with patch.object(loop, "call_soon_threadsafe", side_effect=close_then_schedule):
            worker.run_once()
            worker.run_once()
        assert request.state is RequestState.CANCELLED
        assert request.cancellation_reason is ErrorCode.CLIENT_DISCONNECTED
        assert request.output_tokens == 0
        assert worker.is_ready
        assert not active.snapshot()
        assert allocator.capacity() == CapacityCounts(4, 4, 0, 0, 0, 0)
    finally:
        loop.close()
