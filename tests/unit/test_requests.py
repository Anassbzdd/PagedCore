import asyncio
from concurrent.futures import Future
from threading import Barrier, Thread
from time import monotonic_ns
from unittest.mock import patch

import pytest

from pagedcore.config import PagedCoreConfig
from pagedcore.engine_types import (
    EngineError,
    ErrorCode,
    FinishReason,
    GenerationCancelled,
    GenerationCompleted,
    GenerationFailed,
    MonotonicTimestamp,
    RequestId,
    RequestState,
)
from pagedcore.requests import ActiveRequests, GenerationRequest, PendingRequests, RequestInput

pytestmark = pytest.mark.unit


def make_request(config: PagedCoreConfig, name: str = "request") -> GenerationRequest:
    return GenerationRequest(
        RequestInput(RequestId(name), MonotonicTimestamp(monotonic_ns()), (1, 5), 8, False),
        config,
    )


def start_prefill(config: PagedCoreConfig) -> GenerationRequest:
    request = make_request(config)
    pending = PendingRequests(config)
    assert pending.try_enqueue(request)
    assert pending.pop() is request
    ActiveRequests(config).add(request)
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

    active.add(first)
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
    active.add(second)
    assert active.snapshot() == (second,)


@pytest.mark.asyncio
async def test_stalled_loop_does_not_grow_mailbox_or_block_terminal_notification() -> None:
    request = start_prefill(PagedCoreConfig(token_queue_size=2))
    loop = asyncio.get_running_loop()

    def generate() -> GenerationCancelled:
        assert request.publish_token(3)
        assert request.publish_token(4)
        assert not request.publish_token(5)
        assert not request.publish_token(6)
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
    assert outcome.output_tokens == 2
    assert await asyncio.wait_for(request.wait_terminal(), timeout=5) is outcome
    assert await asyncio.wait_for(request.next_token(), timeout=5) is None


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
