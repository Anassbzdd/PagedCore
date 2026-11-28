from __future__ import annotations

import asyncio
from contextlib import suppress
from dataclasses import dataclass, field
from queue import Empty, Full, Queue
from threading import Lock, current_thread
from time import monotonic_ns

from pagedcore.config import PagedCoreConfig
from pagedcore.engine_types import (
    CancellationReason,
    EngineError,
    ErrorCode,
    FinishReason,
    GenerationCancelled,
    GenerationCompleted,
    GenerationFailed,
    GenerationTerminal,
    MonotonicTimestamp,
    RequestId,
    RequestState,
    TokenEvent,
    validate_request_transition,
)


@dataclass(frozen=True, slots=True)
class RequestInput:
    request_id: RequestId
    arrival: MonotonicTimestamp
    prompt_ids: tuple[int, ...] = field(repr=False)
    max_new_tokens: int
    ignore_eos: bool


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
        self._terminal: GenerationTerminal | None = None
        self._output_tokens = 0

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

    def signal_cancel(self, reason: CancellationReason) -> None:
        with self._lock:
            if self._terminal is None and self._cancellation is None:
                self._cancellation = reason

    def _mark_pending(self) -> bool:
        with self._lock:
            if self._cancellation is not None:
                return False
            self._transition(RequestState.PENDING)
            return True

    def _mark_admitted(self) -> None:
        with self._lock:
            self._transition(RequestState.ADMITTED)

    def start_prefill(self) -> None:
        with self._lock:
            self._transition(RequestState.PREFILLING)

    def start_decode(self) -> None:
        with self._lock:
            self._transition(RequestState.DECODING)

    def _transition(self, state: RequestState) -> None:
        validate_request_transition(self._state, state)
        self._state = state

    def publish_token(self, token_id: int) -> bool:
        """Worker publication. Return false when output must stop."""
        with self._lock:
            if self._terminal is not None or self._cancellation is not None:
                return False
            if self._state not in (RequestState.PREFILLING, RequestState.DECODING):
                raise ValueError("Token publication requires prefill or decode")
            if self._output_tokens >= self.inputs.max_new_tokens:
                raise ValueError("Token publication exceeds the output limit")
            event = TokenEvent(
                self.request_id, self._output_tokens, token_id, MonotonicTimestamp(monotonic_ns())
            )
            try:
                self._tokens.put_nowait(event)
            except Full:
                self._cancellation = ErrorCode.SLOW_CONSUMER
                return False
            if not self._notify_loop():
                self._cancellation = ErrorCode.CLIENT_DISCONNECTED
                self._discard_tokens()
                return False
            self._output_tokens += 1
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
            self._transition(terminal.state)
            self._terminal = terminal
            if not isinstance(terminal, GenerationCompleted):
                self._discard_tokens()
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
            except RuntimeError:
                if not self._loop.is_closed():
                    raise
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
        # A cancelled stream waiter must leave the shared outcome available.
        return await asyncio.shield(self._terminal_future)


class PendingRequests:
    """HTTP producers append. The single model worker inspects and removes."""

    def __init__(self, config: PagedCoreConfig) -> None:
        self._limit = config.max_pending_requests
        self._requests: dict[RequestId, GenerationRequest] = {}
        self._lock = Lock()

    def try_enqueue(self, request: GenerationRequest) -> bool:
        """Return false if full or if cancellation arrived before insertion."""
        with self._lock:
            if request.request_id in self._requests:
                raise ValueError("Request is already pending")
            if len(self._requests) == self._limit or not request._mark_pending():
                return False
            self._requests[request.request_id] = request
            return True

    def peek(self) -> GenerationRequest | None:
        with self._lock:
            return next(iter(self._requests.values()), None)

    def pop(self) -> GenerationRequest | None:
        with self._lock:
            first_id = next(iter(self._requests), None)
            return None if first_id is None else self._requests.pop(first_id)

    def remove_cancelled(self) -> tuple[GenerationRequest, ...]:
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

    def _check_worker(self) -> None:
        if current_thread() is not self._worker:
            raise RuntimeError("Active requests belong to the model worker")

    def has_slot(self) -> bool:
        self._check_worker()
        return len(self._requests) < self._limit

    def add(self, request: GenerationRequest) -> None:
        """Record admission after the caller grants KV credits."""
        if not self.has_slot():
            raise RuntimeError("No active request slot available")
        if request.request_id in self._requests:
            raise ValueError("Request is already active")
        request._mark_admitted()
        self._requests[request.request_id] = request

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
        del self._requests[request_id]
