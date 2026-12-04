import asyncio
from threading import Event
from time import monotonic_ns
from unittest.mock import patch

import pytest
import torch

from pagedcore.config import PagedCoreConfig
from pagedcore.engine_types import (
    CapacityCounts,
    ErrorCode,
    FinishReason,
    GenerationCancelled,
    GenerationCompleted,
    MonotonicTimestamp,
    RequestId,
    RequestState,
)
from pagedcore.kv_cache import KVAllocator
from pagedcore.requests import ActiveRequests, GenerationRequest, PendingRequests, RequestInput
from pagedcore.worker import WorkerIteration

pytestmark = pytest.mark.unit


def make_request(config: PagedCoreConfig, name: str, *, limit: int = 4) -> GenerationRequest:
    return GenerationRequest(
        RequestInput(RequestId(name), MonotonicTimestamp(monotonic_ns()), (1, 3), limit, False),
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
    config: PagedCoreConfig, model: FakeModel, *, pending: PendingRequests | None = None
) -> tuple[WorkerIteration, PendingRequests, ActiveRequests, KVAllocator]:
    if pending is None:
        pending = PendingRequests(config)
    active = ActiveRequests(config)
    allocator = KVAllocator(torch.empty((22, 2, 4, 16, 4, 64), dtype=torch.float16))
    return WorkerIteration(pending, active, allocator, model), pending, active, allocator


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
    assert allocator.capacity() == CapacityCounts(4, 4, 0, 1, 1, 0)
    worker.run_once()
    assert allocator.capacity() == CapacityCounts(4, 4, 0, 0, 0, 0)
