from __future__ import annotations

import asyncio
from contextlib import suppress
from dataclasses import dataclass, field
from queue import Empty, Queue
from threading import Event, Lock, Thread, current_thread
from time import monotonic_ns
from typing import TYPE_CHECKING

from pagedcore.config import PagedCoreConfig
from pagedcore.engine_types import (
    CancellationReason,
    CapacityCounts,
    EngineError,
    ErrorCode,
    FinishReason,
    GenerationCancelled,
    GenerationCompleted,
    GenerationFailed,
    GenerationTerminal,
    KVReservation,
    MonotonicTimestamp,
    RequestId,
    RequestState,
    RequestTiming,
    TokenEvent,
    TransportStatus,
    TransportTerminal,
    validate_request_transition,
)
from pagedcore.lifecycle_logging import log_lifecycle
from pagedcore.measurements import WorkerMeasurements, WorkerMetricsSnapshot

if TYPE_CHECKING:
    from pagedcore.kv_cache import KVAllocator


class NotificationError(RuntimeError):
    """The open consumer loop rejected a notification."""


@dataclass(frozen=True, slots=True)
class RequestInput:
    request_id: RequestId
    arrival: MonotonicTimestamp
    prompt_ids: tuple[int, ...] = field(repr=False)
    max_new_tokens: int
    ignore_eos: bool

    @property
    def required_kv_blocks(self) -> int:
        # Prefill selects the first token. Each later output caches one prior token.
        cached_tokens = len(self.prompt_ids) + self.max_new_tokens - 1
        return (cached_tokens + 15) // 16


class GenerationRequest:
    """Create on the consumer event loop with already validated input."""

    def __init__(self, inputs: RequestInput, config: PagedCoreConfig) -> None:
        self._inputs = inputs
        self._loop = asyncio.get_running_loop()
        self._tokens: Queue[TokenEvent] = Queue(maxsize=config.token_queue_size)
        self._token_ready = asyncio.Event()
        self._terminal_future: asyncio.Future[GenerationTerminal] = self._loop.create_future()
        self._lock = Lock()
        self._notification_pending = False
        self._state = RequestState.VALIDATED
        self._cancellation: CancellationReason | None = None
        self._work_ready: Event | None = None
        self._terminal: GenerationTerminal | None = None
        self._transport_terminal: TransportTerminal | None = None
        self._output_tokens = 0
        self._measurements: WorkerMeasurements | None = None
        self._arrival: MonotonicTimestamp | None = None
        self._admission: MonotonicTimestamp | None = None
        self._first_token: MonotonicTimestamp | None = None
        self._last_token: MonotonicTimestamp | None = None
        self._log_transition(RequestState.RECEIVED, self._state)

    @property
    def inputs(self) -> RequestInput:
        return self._inputs

    @property
    def request_id(self) -> RequestId:
        return self._inputs.request_id

    @property
    def state(self) -> RequestState:
        with self._lock:
            return self._state

    @property
    def cancellation_reason(self) -> CancellationReason | None:
        with self._lock:
            return self._cancellation

    @property
    def output_tokens(self) -> int:
        with self._lock:
            return self._output_tokens

    @property
    def timing(self) -> RequestTiming | None:
        with self._lock:
            return self._timing()

    @property
    def transport_terminal(self) -> TransportTerminal | None:
        with self._lock:
            return self._transport_terminal

    def finish_transport(
        self,
        status: TransportStatus,
        error: EngineError | None,
        *,
        cancel_reason: CancellationReason | None = None,
    ) -> None:
        with self._lock:
            if self._transport_terminal is None:
                self._transport_terminal = TransportTerminal(
                    self.request_id, MonotonicTimestamp(monotonic_ns()), status, error
                )
                if cancel_reason is not None:
                    self._signal_cancel(cancel_reason)
                log_lifecycle(
                    self.request_id,
                    event="transport_terminal",
                    previous_state=None,
                    state=status.value,
                    started_at=self.inputs.arrival,
                    finished_at=self._transport_terminal.terminal_at,
                    prompt_tokens=len(self.inputs.prompt_ids),
                    requested_output_tokens=self.inputs.max_new_tokens,
                    output_tokens=self._output_tokens,
                    reason=error.code if error is not None else cancel_reason,
                )

    def _timing(self) -> RequestTiming | None:
        if self._arrival is None:
            return None
        return RequestTiming(
            self._arrival,
            self._admission,
            self._first_token,
            self._last_token,
            None if self._terminal is None else self._terminal.terminal_at,
            None if self._transport_terminal is None else self._transport_terminal.terminal_at,
        )

    def signal_cancel(self, reason: CancellationReason) -> None:
        with self._lock:
            self._signal_cancel(reason)

    def _signal_cancel(self, reason: CancellationReason) -> None:
        if self._terminal is None and self._cancellation is None:
            self._cancellation = reason
            if self._work_ready is not None:
                self._work_ready.set()

    def _mark_pending(
        self, work_ready: Event, measurements: WorkerMeasurements
    ) -> CancellationReason | None:
        with self._lock:
            if self._cancellation is not None:
                return self._cancellation
            self._transition(RequestState.PENDING)
            self._arrival = MonotonicTimestamp(monotonic_ns())
            self._measurements = measurements
            measurements.accept()
            self._work_ready = work_ready
            return None

    def _mark_admitted(self) -> bool:
        with self._lock:
            if self._cancellation is not None:
                return False
            self._transition(RequestState.ADMITTED)
            self._admission = MonotonicTimestamp(monotonic_ns())
            return True

    def start_prefill(self) -> bool:
        with self._lock:
            if self._cancellation is not None:
                return False
            self._transition(RequestState.PREFILLING)
            return True

    def start_decode(self) -> None:
        with self._lock:
            self._transition(RequestState.DECODING)

    def _transition(
        self, state: RequestState, reason: FinishReason | ErrorCode | None = None
    ) -> None:
        validate_request_transition(self._state, state)
        previous_state = self._state
        self._state = state
        self._log_transition(previous_state, state, reason)

    def _log_transition(
        self,
        previous_state: RequestState | None,
        state: RequestState,
        reason: FinishReason | ErrorCode | None = None,
    ) -> None:
        log_lifecycle(
            self.request_id,
            event="generation_transition",
            previous_state=None if previous_state is None else previous_state.value,
            state=state.value,
            started_at=self.inputs.arrival,
            prompt_tokens=len(self.inputs.prompt_ids),
            requested_output_tokens=self.inputs.max_new_tokens,
            output_tokens=self._output_tokens,
            reason=reason,
        )

    def publish_token(self, token_id: int) -> bool:
        """Worker publication. Return false when output must stop."""
        with self._lock:
            if self._terminal is not None or self._cancellation is not None:
                return False
            if self._state not in (RequestState.PREFILLING, RequestState.DECODING):
                raise ValueError("Token publication requires prefill or decode")
            if self._output_tokens >= self.inputs.max_new_tokens:
                raise ValueError("Token publication exceeds the output limit")
            if self._tokens.full():
                self._cancellation = ErrorCode.SLOW_CONSUMER
                return False
            if not self._notify_loop():
                self._cancellation = ErrorCode.CLIENT_DISCONNECTED
                self._discard_tokens()
                return False
            # The callback takes the same lock and observes the enqueue below.
            stamp = MonotonicTimestamp(monotonic_ns())
            event = TokenEvent(self.request_id, self._output_tokens, token_id, stamp)
            self._tokens.put_nowait(event)
            self._output_tokens += 1
            if self._first_token is None:
                self._first_token = stamp
            if self._measurements is not None and self._arrival is not None:
                self._measurements.publish(self._arrival, self._last_token, stamp)
            self._last_token = stamp
            return True

    def finish(self, result: FinishReason | EngineError | CancellationReason) -> GenerationTerminal:
        """Resolve generation on the worker. Resource cleanup has its own lifetime."""
        with self._lock:
            if self._terminal is not None:
                return self._terminal
            stamp = MonotonicTimestamp(monotonic_ns())
            terminal: GenerationTerminal
            if isinstance(result, EngineError):
                terminal = GenerationFailed(self.request_id, stamp, self._output_tokens, result)
            else:
                reason = self._cancellation or result
                if isinstance(reason, FinishReason):
                    terminal = GenerationCompleted(
                        self.request_id, stamp, self._output_tokens, reason
                    )
                else:
                    terminal = GenerationCancelled(
                        self.request_id, stamp, self._output_tokens, reason
                    )
            outcome: FinishReason | ErrorCode
            if isinstance(terminal, GenerationCompleted):
                outcome = terminal.finish_reason
            elif isinstance(terminal, GenerationCancelled):
                outcome = terminal.reason
            else:
                outcome = terminal.error.code
            self._transition(terminal.state, outcome)
            self._terminal = terminal
            self._work_ready = None
            if self._measurements is not None:
                timing = self._timing()
                assert timing is not None
                self._measurements.finish(timing, self._output_tokens, terminal.state, outcome)
                self._measurements = None
            if not isinstance(terminal, GenerationCompleted):
                self._discard_tokens()
            try:
                self._notify_loop()
            except NotificationError:
                # Retry the wakeup without rewriting the outcome or blocking cleanup.
                with suppress(NotificationError):
                    self._notify_loop()
            return terminal

    def _discard_tokens(self) -> None:
        with suppress(Empty):
            while True:
                self._tokens.get_nowait()

    def _notify_loop(self) -> bool:
        # The lock covers both enqueue and the notification flag. The loop can
        # only rearm the notification after it observes the published state.
        if self._loop.is_closed():
            return False
        if not self._notification_pending:
            try:
                self._loop.call_soon_threadsafe(self._on_notification)
            except Exception:
                if not self._loop.is_closed():
                    raise NotificationError("Consumer notification failed") from None
                return False
            self._notification_pending = True
        return True

    def _on_notification(self) -> None:
        with self._lock:
            self._notification_pending = False
            if not self._tokens.empty() or self._terminal is not None:
                self._token_ready.set()
            if self._terminal is not None and not self._terminal_future.done():
                self._terminal_future.set_result(self._terminal)

    async def next_token(self) -> TokenEvent | None:
        """A single loop consumer reads until None before delivering completion."""
        while True:
            with self._lock:
                try:
                    return self._tokens.get_nowait()
                except Empty:
                    if self._terminal is not None:
                        return None
                    self._token_ready.clear()
            await self._token_ready.wait()

    async def wait_terminal(self) -> GenerationTerminal:
        with self._lock:
            if self._terminal is not None:
                return self._terminal
        # A cancelled stream waiter must leave the shared outcome available.
        return await asyncio.shield(self._terminal_future)


class PendingRequests:
    """HTTP producers append. The single model worker inspects and removes."""

    def __init__(self, config: PagedCoreConfig) -> None:
        self._limit = config.max_pending_requests
        self._requests: dict[RequestId, GenerationRequest] = {}
        self._lock = Lock()
        self._work_ready = Event()
        self._worker: Thread | None = None
        self._active: ActiveRequests | None = None
        self._accepting = True
        self._stop_requested = False
        self._measurements = WorkerMeasurements()

    def bind_worker(self, active: ActiveRequests) -> None:
        with self._lock:
            if self._worker is not None:
                raise RuntimeError("Pending queue already has a model worker")
            self._worker = current_thread()
            self._active = active

    def _check_worker(self) -> None:
        if self._worker is not None and current_thread() is not self._worker:
            raise RuntimeError("Pending queue consumption belongs to the model worker")

    def try_enqueue(self, request: GenerationRequest) -> bool:
        """Return false if closed, full, or cancelled before insertion."""
        return self.try_enqueue_with_error(request) is None

    def try_enqueue_with_error(self, request: GenerationRequest) -> ErrorCode | None:
        """Insert atomically and return the reason for any rejection."""
        with self._lock:
            if not self._accepting:
                return ErrorCode.MODEL_UNAVAILABLE
            if request.request_id in self._requests:
                raise ValueError("Request is already pending")
            if len(self._requests) == self._limit:
                return ErrorCode.PENDING_QUEUE_FULL
            cancellation = request._mark_pending(self._work_ready, self._measurements)
            if cancellation is not None:
                return cancellation
            self._requests[request.request_id] = request
            self._work_ready.set()
            return None

    def metrics_snapshot(self, capacity: CapacityCounts) -> WorkerMetricsSnapshot:
        with self._lock:
            return self._measurements.snapshot(len(self._requests), capacity)

    @property
    def accepting(self) -> bool:
        with self._lock:
            return self._accepting

    def close(self) -> tuple[GenerationRequest, ...]:
        self._check_worker()
        with self._lock:
            self._accepting = False
            requests = tuple(self._requests.values())
            self._requests.clear()
            return requests

    @property
    def stop_requested(self) -> bool:
        with self._lock:
            return self._stop_requested

    def request_stop(self) -> None:
        with self._lock:
            if self._stop_requested:
                return
            self._accepting = False
            self._stop_requested = True
            # Admission registers the active slot before popping the pending entry.
            for request in self._requests.values():
                request.signal_cancel(ErrorCode.SERVER_SHUTDOWN)
            if self._active is not None:
                self._active.signal_shutdown()
            self._work_ready.set()

    def wait_for_work(self) -> None:
        self._check_worker()
        with self._lock:
            if self._requests or self._stop_requested:
                return
            self._work_ready.clear()
        self._work_ready.wait()

    def peek(self) -> GenerationRequest | None:
        self._check_worker()
        with self._lock:
            return next(iter(self._requests.values()), None)

    def pop(self) -> GenerationRequest | None:
        self._check_worker()
        with self._lock:
            first_id = next(iter(self._requests), None)
            return None if first_id is None else self._requests.pop(first_id)

    def remove_cancelled(self) -> tuple[GenerationRequest, ...]:
        self._check_worker()
        with self._lock:
            cancelled = [
                request_id
                for request_id, request in self._requests.items()
                if request.cancellation_reason is not None
            ]
            return tuple(self._requests.pop(request_id) for request_id in cancelled)

    def __len__(self) -> int:
        with self._lock:
            return len(self._requests)


class ActiveRequests:
    """Worker-owned active slots, including terminal requests awaiting cleanup."""

    def __init__(self, config: PagedCoreConfig) -> None:
        self._worker = current_thread()
        self._limit = config.max_active_sequences
        self._requests: dict[RequestId, GenerationRequest] = {}
        self._lock = Lock()

    def _check_worker(self) -> None:
        if current_thread() is not self._worker:
            raise RuntimeError("Active requests belong to the model worker")

    def has_slot(self) -> bool:
        self._check_worker()
        return len(self._requests) < self._limit

    def try_admit_next(
        self, pending: PendingRequests, allocator: KVAllocator
    ) -> GenerationRequest | None:
        if not self.has_slot():
            return None
        request = pending.peek()
        if request is None or request.cancellation_reason is not None:
            return None

        credits = request.inputs.required_kv_blocks
        capacity = allocator.capacity()
        if credits > capacity.total_blocks:
            pending.pop()
            request.finish(
                EngineError(
                    ErrorCode.KV_CAPACITY_EXCEEDED,
                    "Request exceeds total KV pool capacity",
                )
            )
            return None
        if credits > capacity.total_blocks - capacity.reserved_blocks:
            return None

        allocator.create(KVReservation(request.request_id, credits))
        admitted = False
        try:
            admitted = self.add(request)
        finally:
            if not admitted:
                allocator.release_all(request.request_id)
        if not admitted:
            return None

        # Only this worker removes entries. Producer appends cannot change the head.
        pending.pop()
        return request

    def add(self, request: GenerationRequest) -> bool:
        """Record a granted reservation's admission unless cancellation won the race."""
        if not self.has_slot():
            raise RuntimeError("No active request slot available")
        if request.request_id in self._requests:
            raise ValueError("Request is already active")
        with self._lock:
            if not request._mark_admitted():
                return False
            self._requests[request.request_id] = request
            return True

    def signal_shutdown(self) -> None:
        with self._lock:
            for request in self._requests.values():
                request.signal_cancel(ErrorCode.SERVER_SHUTDOWN)

    def snapshot(self) -> tuple[GenerationRequest, ...]:
        self._check_worker()
        return tuple(self._requests.values())

    def remove(self, request_id: RequestId) -> None:
        """Return the slot after the caller releases the request's KV resources."""
        self._check_worker()
        request = self._requests[request_id]
        if request.state not in (
            RequestState.COMPLETED,
            RequestState.CANCELLED,
            RequestState.FAILED,
        ):
            raise ValueError("Active slot release requires a terminal request")
        with self._lock:
            del self._requests[request_id]
