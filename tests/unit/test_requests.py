import asyncio
from concurrent.futures import Future
from threading import Barrier, Thread
from time import monotonic_ns
from unittest.mock import patch

import pytest
import torch

from pagedcore.config import PagedCoreConfig
from pagedcore.engine_types import (
    CapacityCounts,
    EngineError,
    ErrorCode,
    FinishReason,
    GenerationCancelled,
    GenerationCompleted,
    GenerationFailed,
    KVReservation,
    MonotonicTimestamp,
    RequestId,
    RequestState,
)
from pagedcore.kv_cache import KVAllocator
from pagedcore.requests import ActiveRequests, GenerationRequest, PendingRequests, RequestInput

pytestmark = pytest.mark.unit


def make_request(
    config: PagedCoreConfig,
    name: str = "request",
    *,
    prompt_tokens: int = 2,
    max_new_tokens: int = 8,
) -> GenerationRequest:
    inputs = RequestInput(
        RequestId(name),
        MonotonicTimestamp(monotonic_ns()),
        (1,) * prompt_tokens,
        max_new_tokens,
        False,
    )
    return GenerationRequest(inputs, config)


def make_allocator(blocks: int) -> KVAllocator:
    return KVAllocator(torch.empty((22, 2, blocks, 16, 4, 64), dtype=torch.float16))


def start_prefill(config: PagedCoreConfig, *, max_new_tokens: int = 8) -> GenerationRequest:
    request = make_request(config, max_new_tokens=max_new_tokens)
    pending = PendingRequests(config)
    assert pending.try_enqueue(request)
    assert pending.pop() is request
    assert ActiveRequests(config).add(request)
    request.start_prefill()
    return request


@pytest.mark.asyncio
async def test_pending_queue_bounds_and_fifo_after_cancellation() -> None:
    config = PagedCoreConfig(max_pending_requests=3)
    pending = PendingRequests(config)
    first, cancelled, third, fourth = [make_request(config, str(i)) for i in range(4)]
    assert all(pending.try_enqueue(request) for request in (first, cancelled, third))
    assert not pending.try_enqueue(fourth)
    assert fourth.state is RequestState.VALIDATED
    assert pending.peek() is first

    await asyncio.to_thread(cancelled.signal_cancel, ErrorCode.CLIENT_DISCONNECTED)
    assert pending.remove_cancelled() == (cancelled,)
    assert pending.try_enqueue(fourth)
    assert len(pending) == 3
    assert [pending.pop() for _ in range(3)] == [first, third, fourth]
    assert pending.peek() is None
    assert pending.pop() is None
    assert not pending.try_enqueue(cancelled)


@pytest.mark.asyncio
async def test_pending_queue_concurrent_producers_cannot_exceed_capacity() -> None:
    config = PagedCoreConfig(max_pending_requests=1)
    pending = PendingRequests(config)
    requests = [make_request(config, str(i)) for i in range(2)]
    ready = Barrier(len(requests), timeout=5)

    def enqueue(request: GenerationRequest) -> bool:
        ready.wait()
        return pending.try_enqueue(request)

    results = await asyncio.gather(*(asyncio.to_thread(enqueue, request) for request in requests))
    assert results.count(True) == 1
    assert len(pending) == 1
    assert pending.peek() is requests[results.index(True)]
    assert requests[results.index(False)].state is RequestState.VALIDATED


@pytest.mark.asyncio
async def test_cancellation_before_enqueue_leaves_request_out_of_pending_queue() -> None:
    config = PagedCoreConfig()
    request = make_request(config)
    pending = PendingRequests(config)
    request.signal_cancel(ErrorCode.CLIENT_DISCONNECTED)

    assert not pending.try_enqueue(request)
    assert not pending
    assert request.state is RequestState.VALIDATED


@pytest.mark.asyncio
async def test_active_slot_stays_occupied_until_explicit_removal() -> None:
    config = PagedCoreConfig(max_active_sequences=1)
    pending = PendingRequests(config)
    active = ActiveRequests(config)
    first, second = (make_request(config, name) for name in ("first", "second"))
    for request in (first, second):
        assert pending.try_enqueue(request)
        assert pending.pop() is request

    assert active.add(first)
    assert active.snapshot() == (first,)
    assert first.state is RequestState.ADMITTED
    assert not active.has_slot()
    with pytest.raises(ValueError, match="terminal"):
        active.remove(first.request_id)
    first.finish(ErrorCode.SERVER_SHUTDOWN)
    with pytest.raises(RuntimeError, match="No active"):
        active.add(second)
    assert second.state is RequestState.PENDING
    with pytest.raises(RuntimeError, match="model worker"):
        await asyncio.to_thread(active.remove, first.request_id)

    active.remove(first.request_id)
    assert active.has_slot()
    assert active.add(second)
    assert active.snapshot() == (second,)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("prompt_tokens", "max_new_tokens", "credits"),
    [(1, 1, 1), (15, 2, 1), (16, 1, 1), (16, 2, 2), (17, 1, 2), (2047, 1, 128)],
)
async def test_admission_reserves_exact_maximum_kv_demand(
    prompt_tokens: int, max_new_tokens: int, credits: int
) -> None:
    config = PagedCoreConfig()
    pending = PendingRequests(config)
    active = ActiveRequests(config)
    allocator = make_allocator(credits)
    request = make_request(config, prompt_tokens=prompt_tokens, max_new_tokens=max_new_tokens)
    assert pending.try_enqueue(request)

    assert active.try_admit_next(pending, allocator) is request

    assert request.state is RequestState.ADMITTED
    assert not pending
    assert active.snapshot() == (request,)
    assert allocator.block_table(request.request_id) == ()
    assert allocator.capacity() == CapacityCounts(credits, credits, 0, credits, 1, 0)


@pytest.mark.asyncio
async def test_admission_preserves_fifo_during_credit_pressure() -> None:
    config = PagedCoreConfig(max_active_sequences=3)
    pending = PendingRequests(config)
    active = ActiveRequests(config)
    allocator = make_allocator(3)
    resident = make_request(config, "resident")
    head = make_request(config, "head", prompt_tokens=33)
    follower = make_request(config, "follower")
    assert all(pending.try_enqueue(request) for request in (resident, head, follower))
    assert active.try_admit_next(pending, allocator) is resident
    before = allocator.capacity()
    assert before == CapacityCounts(3, 3, 0, 1, 1, 0)
    assert active.has_slot()

    assert active.try_admit_next(pending, allocator) is None
    assert pending.peek() is head
    assert len(pending) == 2
    assert active.snapshot() == (resident,)
    assert head.state is follower.state is RequestState.PENDING
    assert allocator.capacity() == before
    for request in (head, follower):
        with pytest.raises(KeyError):
            allocator.block_table(request.request_id)

    resident.finish(ErrorCode.SERVER_SHUTDOWN)
    allocator.release_all(resident.request_id)
    active.remove(resident.request_id)
    assert active.try_admit_next(pending, allocator) is head
    assert pending.peek() is follower
    assert active.snapshot() == (head,)
    assert allocator.capacity() == CapacityCounts(3, 3, 0, 3, 1, 0)


@pytest.mark.asyncio
async def test_admission_waits_for_a_slot_when_credits_are_available() -> None:
    config = PagedCoreConfig(max_active_sequences=1)
    pending = PendingRequests(config)
    active = ActiveRequests(config)
    allocator = make_allocator(2)
    first = make_request(config, "first")
    second = make_request(config, "second")
    assert pending.try_enqueue(first)
    assert pending.try_enqueue(second)
    assert active.try_admit_next(pending, allocator) is first

    assert active.try_admit_next(pending, allocator) is None
    assert pending.peek() is second
    assert second.state is RequestState.PENDING
    assert active.snapshot() == (first,)
    assert allocator.capacity() == CapacityCounts(2, 2, 0, 1, 1, 0)

    first.finish(ErrorCode.SERVER_SHUTDOWN)
    allocator.release_all(first.request_id)
    active.remove(first.request_id)
    assert active.try_admit_next(pending, allocator) is second
    assert allocator.capacity() == CapacityCounts(2, 2, 0, 1, 1, 0)
    assert active.try_admit_next(pending, allocator) is None


@pytest.mark.asyncio
async def test_admission_rejects_a_head_that_cannot_fit_an_empty_pool() -> None:
    config = PagedCoreConfig()
    pending = PendingRequests(config)
    active = ActiveRequests(config)
    allocator = make_allocator(1)
    oversized = make_request(config, "oversized", prompt_tokens=17)
    follower = make_request(config, "follower")
    assert pending.try_enqueue(oversized)
    assert pending.try_enqueue(follower)

    assert active.try_admit_next(pending, allocator) is None
    assert not active.snapshot()
    assert pending.peek() is follower
    assert allocator.capacity() == CapacityCounts(1, 1, 0, 0, 0, 0)
    terminal = await oversized.wait_terminal()
    assert isinstance(terminal, GenerationFailed)
    assert terminal.error.code is ErrorCode.KV_CAPACITY_EXCEEDED

    assert active.try_admit_next(pending, allocator) is follower


@pytest.mark.asyncio
async def test_admission_rolls_back_credits_if_cancellation_wins() -> None:
    config = PagedCoreConfig()
    pending = PendingRequests(config)
    active = ActiveRequests(config)
    allocator = make_allocator(1)
    request = make_request(config)
    assert pending.try_enqueue(request)
    reserve = allocator.create

    def reserve_then_cancel(reservation: KVReservation) -> None:
        reserve(reservation)
        request.signal_cancel(ErrorCode.CLIENT_DISCONNECTED)

    with patch.object(allocator, "create", side_effect=reserve_then_cancel):
        assert active.try_admit_next(pending, allocator) is None
    assert pending.peek() is request
    assert request.state is RequestState.PENDING
    assert not active.snapshot()
    assert allocator.capacity() == CapacityCounts(1, 1, 0, 0, 0, 0)
    assert active.try_admit_next(pending, allocator) is None


@pytest.mark.asyncio
async def test_stalled_loop_does_not_grow_mailbox_or_block_terminal_notification() -> None:
    config = PagedCoreConfig()
    request = start_prefill(config, max_new_tokens=config.max_new_tokens)
    loop = asyncio.get_running_loop()

    def generate() -> GenerationCancelled:
        for token in range(config.token_queue_size):
            assert request.publish_token(token)
        for token in range(config.token_queue_size, config.max_new_tokens):
            assert not request.publish_token(token)
        assert request._tokens.qsize() == config.token_queue_size
        outcome = request.finish(FinishReason.LENGTH)
        assert isinstance(outcome, GenerationCancelled)
        return outcome

    result: Future[GenerationCancelled] = Future()

    def run_worker() -> None:
        try:
            result.set_result(generate())
        except Exception as error:
            result.set_exception(error)

    with patch.object(loop, "call_soon_threadsafe", wraps=loop.call_soon_threadsafe) as notify:
        # Keep the loop stalled. A regression that blocks publication must time out.
        Thread(target=run_worker, daemon=True).start()
        outcome = result.result(timeout=5)
        assert notify.call_count == 1
        assert len(notify.call_args.args) == 1
    assert outcome.reason is ErrorCode.SLOW_CONSUMER
    assert outcome.output_tokens == config.token_queue_size
    assert await asyncio.wait_for(request.wait_terminal(), timeout=5) is outcome
    assert await asyncio.wait_for(request.next_token(), timeout=5) is None


@pytest.mark.asyncio
async def test_notification_rearms_after_loop_observes_mailbox() -> None:
    request = start_prefill(PagedCoreConfig(token_queue_size=2))
    loop = asyncio.get_running_loop()
    callbacks = []
    with patch.object(loop, "call_soon_threadsafe", side_effect=callbacks.append):
        assert request.publish_token(3)
        assert request.publish_token(4)
        assert len(callbacks) == 1
        callbacks.pop()()
        assert (await request.next_token()).token_id == 3
        assert (await request.next_token()).token_id == 4
        assert request.publish_token(5)
        assert len(callbacks) == 1
        callbacks.pop()()
        assert (await request.next_token()).token_id == 5


@pytest.mark.asyncio
async def test_successful_terminal_preserves_buffered_tokens_in_order() -> None:
    request = start_prefill(PagedCoreConfig(token_queue_size=2))

    def generate() -> GenerationCompleted:
        assert request.publish_token(10)
        request.start_decode()
        assert request.publish_token(11)
        outcome = request.finish(FinishReason.EOS)
        assert isinstance(outcome, GenerationCompleted)
        return outcome

    outcome = await asyncio.to_thread(generate)
    assert await asyncio.wait_for(request.wait_terminal(), timeout=5) is outcome
    first = await asyncio.wait_for(request.next_token(), timeout=5)
    second = await asyncio.wait_for(request.next_token(), timeout=5)
    assert first is not None and second is not None
    assert (first.index, first.token_id) == (0, 10)
    assert (second.index, second.token_id) == (1, 11)
    assert request.inputs.arrival <= first.published_at <= second.published_at
    assert second.published_at <= outcome.terminal_at
    assert outcome.output_tokens == 2
    assert await asyncio.wait_for(request.next_token(), timeout=5) is None
    request.signal_cancel(ErrorCode.CLIENT_DISCONNECTED)
    assert request.cancellation_reason is None
    assert request.finish(ErrorCode.SERVER_SHUTDOWN) is outcome
    assert not request.publish_token(12)


@pytest.mark.asyncio
async def test_reader_rearms_after_draining_and_waits_for_next_publication() -> None:
    request = start_prefill(PagedCoreConfig(token_queue_size=1))
    for index in range(3):
        reader = asyncio.create_task(request.next_token())
        await asyncio.sleep(0)
        assert not reader.done()
        assert await asyncio.to_thread(request.publish_token, index + 5)
        token = await asyncio.wait_for(reader, timeout=5)
        assert token is not None
        assert (token.index, token.token_id) == (index, index + 5)

    reader = asyncio.create_task(request.next_token())
    await asyncio.sleep(0)
    assert not reader.done()
    await asyncio.to_thread(request.finish, FinishReason.EOS)
    assert await asyncio.wait_for(reader, timeout=5) is None


@pytest.mark.asyncio
async def test_cancelled_waiter_leaves_terminal_available_to_another_waiter() -> None:
    request = start_prefill(PagedCoreConfig())
    waiter = asyncio.create_task(request.wait_terminal())
    await asyncio.sleep(0)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter

    error = EngineError(ErrorCode.WORKER_FAILURE, "Generation failed.")
    assert request.publish_token(20)
    outcome = await asyncio.to_thread(request.finish, error)
    assert isinstance(outcome, GenerationFailed)
    assert outcome.error == error
    assert outcome.output_tokens == 1
    assert await asyncio.wait_for(request.wait_terminal(), timeout=5) is outcome
    assert await asyncio.wait_for(request.next_token(), timeout=5) is None


@pytest.mark.asyncio
async def test_cancel_signal_wins_over_token_publication_and_normal_finish() -> None:
    request = start_prefill(PagedCoreConfig())
    await asyncio.to_thread(request.signal_cancel, ErrorCode.CLIENT_DISCONNECTED)
    request.signal_cancel(ErrorCode.SERVER_SHUTDOWN)
    assert not await asyncio.to_thread(request.publish_token, 5)
    outcome = await asyncio.to_thread(request.finish, FinishReason.EOS)
    assert isinstance(outcome, GenerationCancelled)
    assert outcome.reason is ErrorCode.CLIENT_DISCONNECTED
    assert outcome.output_tokens == 0
    assert await asyncio.wait_for(request.wait_terminal(), timeout=5) is outcome


@pytest.mark.parametrize("close_during_publish", [False, True])
def test_closed_loop_rejects_token_and_worker_can_resolve_cancellation(
    close_during_publish: bool,
) -> None:
    loop = asyncio.new_event_loop()

    async def prepare() -> GenerationRequest:
        return start_prefill(PagedCoreConfig())

    try:
        request = loop.run_until_complete(prepare())
        if close_during_publish:
            schedule = loop.call_soon_threadsafe

            def close_then_schedule(callback):
                loop.close()
                return schedule(callback)

            with patch.object(loop, "call_soon_threadsafe", side_effect=close_then_schedule):
                assert not request.publish_token(7)
        else:
            assert request.publish_token(6)  # A notification is still queued.
            loop.close()
            assert not request.publish_token(7)
        assert request.cancellation_reason is ErrorCode.CLIENT_DISCONNECTED
        outcome = request.finish(ErrorCode.CLIENT_DISCONNECTED)
        assert isinstance(outcome, GenerationCancelled)
        assert outcome.output_tokens == (0 if close_during_publish else 1)
    finally:
        loop.close()
