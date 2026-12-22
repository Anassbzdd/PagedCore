"""FastAPI lifecycle and request preprocessing for the single paged model worker."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections import Counter
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from threading import TIMEOUT_MAX, Thread
from time import monotonic_ns
from uuid import uuid4

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from starlette.requests import ClientDisconnect
from starlette.types import Message, Receive, Scope, Send
from transformers import AutoTokenizer
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from pagedcore.config import PagedCoreConfig, load_config
from pagedcore.engine_types import (
    CancellationReason,
    CapacityCounts,
    EngineError,
    ErrorCode,
    GenerationCancelled,
    GenerationCompleted,
    GenerationFailed,
    GenerationTerminal,
    MonotonicTimestamp,
    RequestId,
    RequestState,
    TransportStatus,
)
from pagedcore.kv_cache import KVAllocator, allocate_kv_pool
from pagedcore.lifecycle_logging import configure_lifecycle_logging, log_lifecycle
from pagedcore.measurements import WorkerMeasurements
from pagedcore.requests import ActiveRequests, GenerationRequest, PendingRequests, RequestInput
from pagedcore.weights import load_weights
from pagedcore.worker import PagedTokenModel, WorkerIteration, WorkerTerminationRequired

_LOG = logging.getLogger(__name__)
_BYTE_FALLBACK = re.compile(r"<0x[0-9A-Fa-f]{2}>")
_WRITE_DEADLINE = EngineError(ErrorCode.SLOW_CONSUMER, "Stream write deadline exceeded.")
_MAILBOX_FULL = EngineError(ErrorCode.SLOW_CONSUMER, "Stream token mailbox is full.")
_RENDER_FAILURE = EngineError(ErrorCode.WORKER_FAILURE, "Generation failed.")
_EMPTY_METRICS = WorkerMeasurements().snapshot(0, CapacityCounts(0, 0, 0, 0, 0, 0))
_PRE_STREAM_ERRORS = {
    ErrorCode.INVALID_REQUEST: (400, "Request validation failed."),
    ErrorCode.REQUEST_BODY_TOO_LARGE: (413, "Request body is too large."),
    ErrorCode.CONTEXT_LIMIT_EXCEEDED: (413, "Request exceeds the model context limit."),
    ErrorCode.KV_CAPACITY_EXCEEDED: (422, "Request exceeds total KV pool capacity."),
    ErrorCode.PREPROCESSING_CAPACITY_EXCEEDED: (429, "Preprocessing capacity is exhausted."),
    ErrorCode.PENDING_QUEUE_FULL: (429, "The pending request queue is full."),
    ErrorCode.STREAM_CAPACITY_EXCEEDED: (429, "Generation stream capacity is exhausted."),
    ErrorCode.MODEL_UNAVAILABLE: (503, "The model is unavailable."),
}


class PreprocessingError(ValueError):
    def __init__(self, code: ErrorCode) -> None:
        super().__init__(code.value)
        self.code = code


@dataclass(slots=True)
class _Runtime:
    tokenizer: PreTrainedTokenizerBase
    pending: PendingRequests
    worker: WorkerIteration
    config: PagedCoreConfig
    total_kv_blocks: int
    tokenizer_executor: ThreadPoolExecutor
    # Only the service event loop accesses HTTP capacity after startup.
    preprocessing_in_use: int = 0
    tokenizer_jobs: set[asyncio.Future[tuple[int, ...]]] = field(default_factory=set)
    streams_in_use: int = 0

    def acquire_stream(self) -> None:
        limit = (
            self.config.max_preprocessing_requests
            + self.config.max_pending_requests
            + self.config.max_active_sequences
        )
        if self.streams_in_use >= limit:
            raise PreprocessingError(ErrorCode.STREAM_CAPACITY_EXCEEDED)
        self.streams_in_use += 1

    def release_stream(self) -> None:
        self.streams_in_use -= 1

    def release_preprocessing(self, job: asyncio.Future[tuple[int, ...]] | None) -> None:
        if job is not None and not job.cancelled():
            job.exception()
        self.preprocessing_in_use -= 1


def _unique_json_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return fields


async def _read_generation_fields(
    request: Request, config: PagedCoreConfig
) -> tuple[str, int, bool]:
    body = bytearray()
    async for chunk in request.stream():
        if len(chunk) > config.max_request_body_bytes - len(body):
            raise PreprocessingError(ErrorCode.REQUEST_BODY_TOO_LARGE)
        body.extend(chunk)

    media_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if media_type != "application/json":
        raise PreprocessingError(ErrorCode.INVALID_REQUEST)
    try:
        fields: object = json.loads(body.decode("utf-8"), object_pairs_hook=_unique_json_fields)
    except (ValueError, RecursionError):
        raise PreprocessingError(ErrorCode.INVALID_REQUEST) from None
    if not isinstance(fields, dict) or fields.keys() - {"prompt", "max_new_tokens", "ignore_eos"}:
        raise PreprocessingError(ErrorCode.INVALID_REQUEST)

    prompt = fields.get("prompt")
    max_new_tokens = fields.get("max_new_tokens", config.default_max_new_tokens)
    ignore_eos = fields.get("ignore_eos", False)
    if (
        not isinstance(prompt, str)
        or not prompt
        or type(max_new_tokens) is not int
        or not config.min_new_tokens <= max_new_tokens <= config.max_new_tokens
        or type(ignore_eos) is not bool
    ):
        raise PreprocessingError(ErrorCode.INVALID_REQUEST)
    try:
        prompt.encode("utf-8")
    except UnicodeEncodeError:
        raise PreprocessingError(ErrorCode.INVALID_REQUEST) from None
    return prompt, max_new_tokens, ignore_eos


def _tokenize_prompt(tokenizer: PreTrainedTokenizerBase, prompt: str) -> tuple[int, ...]:
    try:
        return tuple(tokenizer.encode(prompt, add_special_tokens=True, truncation=False))
    except Exception:
        # Tokenizer diagnostics may contain submitted text.
        raise PreprocessingError(ErrorCode.MODEL_UNAVAILABLE) from None


async def prepare_generation(
    request: Request,
    *,
    request_id: RequestId | None = None,
    arrival: MonotonicTimestamp | None = None,
) -> GenerationRequest:
    """Validate and enqueue a request before the response stream opens."""
    if arrival is None:
        arrival = MonotonicTimestamp(monotonic_ns())
    if request_id is None:
        request_id = RequestId(uuid4().hex)
    runtime: _Runtime | None = request.app.state.runtime
    if runtime is None or not runtime.worker.is_ready:
        raise PreprocessingError(ErrorCode.MODEL_UNAVAILABLE)
    config = runtime.config
    if runtime.preprocessing_in_use >= config.max_preprocessing_requests:
        raise PreprocessingError(ErrorCode.PREPROCESSING_CAPACITY_EXCEEDED)
    runtime.preprocessing_in_use += 1

    job: asyncio.Future[tuple[int, ...]] | None = None
    try:
        prompt, max_new_tokens, ignore_eos = await _read_generation_fields(request, config)
        if not runtime.worker.is_ready:
            raise PreprocessingError(ErrorCode.MODEL_UNAVAILABLE)
        loop = asyncio.get_running_loop()
        job = loop.run_in_executor(
            runtime.tokenizer_executor, _tokenize_prompt, runtime.tokenizer, prompt
        )
        runtime.tokenizer_jobs.add(job)
        job.add_done_callback(runtime.tokenizer_jobs.discard)
        # Cancelling the handler cannot stop an already-running tokenizer thread.
        prompt_ids = await asyncio.shield(job)

        if len(prompt_ids) + max_new_tokens > config.context_limit:
            raise PreprocessingError(ErrorCode.CONTEXT_LIMIT_EXCEEDED)
        inputs = RequestInput(request_id, arrival, prompt_ids, max_new_tokens, ignore_eos)
        if inputs.required_kv_blocks > runtime.total_kv_blocks:
            raise PreprocessingError(ErrorCode.KV_CAPACITY_EXCEEDED)

        generation = GenerationRequest(inputs, config)
        rejection = runtime.pending.try_enqueue_with_error(generation)
        if rejection is not None:
            raise PreprocessingError(rejection)
        return generation
    finally:
        if job is not None and not job.done():
            job.add_done_callback(runtime.release_preprocessing)
        else:
            runtime.release_preprocessing(job)


def _sse_frame(event: str, data: dict[str, object]) -> tuple[str, str]:
    return event, f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n"


async def _generation_events(
    generation: GenerationRequest, tokenizer: PreTrainedTokenizerBase
) -> AsyncGenerator[tuple[str, str], None]:
    token_ids: list[int] = []
    sent_chars = 0
    special_ids = set(tokenizer.all_special_ids)

    def decode() -> str:
        return tokenizer.decode(
            token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )

    while (event := await generation.next_token()) is not None:
        token_ids.append(event.token_id)
        delta = ""
        if event.token_id not in special_ids:
            piece = tokenizer.convert_ids_to_tokens(event.token_id)
            # TinyLlama's byte fallback can revise a whole run when another byte
            # arrives. A non-byte token closes the run; skipped specials don't.
            if not _BYTE_FALLBACK.fullmatch(piece):
                text = decode()
                delta = text[sent_chars:]
                sent_chars = len(text)
        yield _sse_frame(
            "token",
            {
                "request_id": event.request_id,
                "index": event.index,
                "token_id": event.token_id,
                "text_delta": delta,
            },
        )

    terminal = await generation.wait_terminal()
    if isinstance(terminal, GenerationCompleted):
        yield _sse_frame(
            "done",
            {
                "request_id": terminal.request_id,
                "output_tokens": terminal.output_tokens,
                "finish_reason": terminal.finish_reason.value,
                "text_delta": decode()[sent_chars:] if token_ids else "",
            },
        )
    elif isinstance(terminal, GenerationFailed):
        yield _sse_frame(
            "error",
            {
                "request_id": terminal.request_id,
                "error": {"code": terminal.error.code.value, "message": terminal.error.message},
            },
        )


class _StreamWriteTimeout(TimeoutError):
    pass


class _GenerationResponse(Response):
    media_type = "text/event-stream"

    def __init__(
        self,
        generation: GenerationRequest,
        tokenizer: PreTrainedTokenizerBase,
        write_timeout: float,
        *,
        release_stream: Callable[[], None] | None = None,
    ) -> None:
        self.status_code = 200
        self.background = None
        self.init_headers()
        self._generation = generation
        self._events = _generation_events(generation, tokenizer)
        self._write_timeout = write_timeout
        self._release_stream = release_stream

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await self._serve(receive, send)
        finally:
            if self._release_stream is not None:
                self._release_stream()

    async def _serve(self, receive: Receive, send: Send) -> None:
        terminal = asyncio.create_task(self._generation.wait_terminal())
        disconnect = asyncio.create_task(self._listen_for_disconnect(receive))
        stream = asyncio.create_task(self._stream(send, terminal))
        status = TransportStatus.FAILED
        error: EngineError | None = None
        try:
            finished, _ = await asyncio.wait(
                (disconnect, stream), return_when=asyncio.FIRST_COMPLETED
            )
            # A disconnect after the final body may be ready in the same loop turn.
            if stream in finished:
                status, error = stream.result()
            else:
                disconnect.result()
                status = TransportStatus.DISCONNECTED
        except ClientDisconnect:
            status = TransportStatus.DISCONNECTED
        except _StreamWriteTimeout:
            error = _WRITE_DEADLINE
        except asyncio.CancelledError:
            status = TransportStatus.DISCONNECTED
            raise
        finally:
            cancel_reason: CancellationReason | None = None
            if error is not None and error.code is ErrorCode.SLOW_CONSUMER:
                cancel_reason = ErrorCode.SLOW_CONSUMER
            elif status is not TransportStatus.CLOSED:
                cancel_reason = ErrorCode.CLIENT_DISCONNECTED
            self._generation.finish_transport(status, error, cancel_reason=cancel_reason)
            for task in (stream, disconnect, terminal):
                task.cancel()
            await asyncio.gather(stream, disconnect, terminal, return_exceptions=True)
            await self._events.aclose()
        if self.background is not None:
            await self.background()

    @staticmethod
    async def _listen_for_disconnect(receive: Receive) -> None:
        while (await receive())["type"] != "http.disconnect":
            pass

    async def _stream(
        self, send: Send, terminal: asyncio.Task[GenerationTerminal]
    ) -> tuple[TransportStatus, EngineError | None]:
        start: Message = {
            "type": "http.response.start",
            "status": self.status_code,
            "headers": self.raw_headers,
        }
        if not await self._write(send, start, terminal):
            return self._interrupted_outcome(terminal.result())

        while True:
            try:
                rendered = await anext(self._events, None)
            except Exception:
                self._generation.signal_cancel(ErrorCode.CLIENT_DISCONNECTED)
                _, frame = _sse_frame(
                    "error",
                    {
                        "request_id": self._generation.request_id,
                        "error": {"code": _RENDER_FAILURE.code, "message": _RENDER_FAILURE.message},
                    },
                )
                await self._write(
                    send,
                    {
                        "type": "http.response.body",
                        "body": frame.encode(self.charset),
                        "more_body": False,
                    },
                )
                return TransportStatus.FAILED, _RENDER_FAILURE
            if rendered is None:
                break
            event, frame = rendered
            body: Message = {
                "type": "http.response.body",
                "body": frame.encode(self.charset),
                "more_body": True,
            }
            watch_terminal = terminal if event == "token" else None
            if not await self._write(send, body, watch_terminal):
                outcome = terminal.result()
                if isinstance(outcome, GenerationCancelled):
                    return self._interrupted_outcome(outcome)
                # The failed generation discarded its mailbox. The next frame is its error.

        outcome = await terminal
        if isinstance(outcome, GenerationCancelled) and outcome.reason is ErrorCode.SLOW_CONSUMER:
            return self._interrupted_outcome(outcome)
        await self._write(send, {"type": "http.response.body", "body": b"", "more_body": False})
        if (
            isinstance(outcome, GenerationCancelled)
            and outcome.reason is ErrorCode.CLIENT_DISCONNECTED
        ):
            return TransportStatus.DISCONNECTED, None
        return TransportStatus.CLOSED, None

    @staticmethod
    def _interrupted_outcome(
        outcome: GenerationTerminal,
    ) -> tuple[TransportStatus, EngineError | None]:
        if isinstance(outcome, GenerationFailed):
            return TransportStatus.FAILED, outcome.error
        if isinstance(outcome, GenerationCancelled):
            if outcome.reason is ErrorCode.SLOW_CONSUMER:
                return TransportStatus.FAILED, _MAILBOX_FULL
            if outcome.reason is ErrorCode.CLIENT_DISCONNECTED:
                return TransportStatus.DISCONNECTED, None
        return TransportStatus.FAILED, None

    async def _write(
        self, send: Send, message: Message, terminal: asyncio.Task[GenerationTerminal] | None = None
    ) -> bool:
        deadline = asyncio.timeout(self._write_timeout)
        try:
            async with deadline:
                if terminal is None:
                    await send(message)
                    return True
                write = asyncio.ensure_future(send(message))
                try:
                    finished, _ = await asyncio.wait(
                        (write, terminal), return_when=asyncio.FIRST_COMPLETED
                    )
                    if write not in finished and not isinstance(
                        terminal.result(), GenerationCompleted
                    ):
                        return False
                    # Completion still owes the client every accepted token.
                    await write
                    return True
                finally:
                    if not write.done():
                        write.cancel()
                        await asyncio.gather(write, return_exceptions=True)
                    elif not write.cancelled():
                        write.exception()
        except TimeoutError as exc:
            if deadline.expired():
                raise _StreamWriteTimeout from exc
            raise ClientDisconnect from exc
        except OSError as exc:
            raise ClientDisconnect from exc


def _run_worker(
    config: PagedCoreConfig, pending: PendingRequests, initialized: Future[_Runtime]
) -> None:
    if not initialized.set_running_or_notify_cancel():
        return
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            config.model_id, revision=config.model_revision, trust_remote_code=False
        )
        model = PagedTokenModel(load_weights())
        allocator = KVAllocator(allocate_kv_pool(config))
        worker = WorkerIteration(pending, ActiveRequests(config), allocator, model)
        runtime = _Runtime(
            tokenizer,
            pending,
            worker,
            config,
            allocator.ownership_counts().total_blocks,
            ThreadPoolExecutor(
                max_workers=config.max_preprocessing_requests,
                thread_name_prefix="pagedcore-tokenizer",
            ),
        )
    except Exception as error:
        initialized.set_exception(error)
        return

    initialized.set_result(runtime)
    try:
        worker.run_forever()
    except WorkerTerminationRequired:
        _LOG.critical("Worker stopped unsafely. Process termination required.")


def create_app(config: PagedCoreConfig | None = None) -> FastAPI:
    running = False
    rejected_requests = 0

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        nonlocal running
        if running:
            raise RuntimeError("The app already owns a model worker")
        settings = load_config() if config is None else config
        configure_lifecycle_logging(settings.log_level)
        pending = PendingRequests(settings)
        initialized: Future[_Runtime] = Future()
        thread = Thread(
            target=_run_worker,
            args=(settings, pending, initialized),
            name="pagedcore-model",
            daemon=False,
        )
        thread.start()
        running = True
        try:
            runtime = await asyncio.wrap_future(initialized)
        except asyncio.CancelledError:
            pending.request_stop()
            raise
        except Exception:
            running = False
            raise

        app.state.runtime = runtime
        try:
            yield
        finally:
            runtime.worker.request_stop()
            runtime.tokenizer_executor.shutdown(wait=False, cancel_futures=True)
            loop = asyncio.get_running_loop()
            deadline = loop.time() + settings.shutdown_timeout_seconds
            try:
                await asyncio.to_thread(
                    runtime.worker.stop, timeout=min(settings.shutdown_timeout_seconds, TIMEOUT_MAX)
                )
                if runtime.tokenizer_jobs:
                    _, unfinished = await asyncio.wait(
                        runtime.tokenizer_jobs, timeout=max(0.0, deadline - loop.time())
                    )
                    if unfinished:
                        raise WorkerTerminationRequired(
                            "Tokenization did not stop within the shutdown budget. "
                            "Process termination required."
                        )
            except WorkerTerminationRequired:
                _LOG.critical("Graceful shutdown failed. Process termination required.")
                raise
            # Keep ownership attached to the app if safe shutdown was not proved.
            app.state.runtime = None
            running = False

    app = FastAPI(lifespan=lifespan)
    app.state.runtime = None

    @app.post("/v1/generate")
    async def generate(request: Request) -> Response:
        nonlocal rejected_requests
        request_id = RequestId(uuid4().hex)
        arrival = MonotonicTimestamp(monotonic_ns())
        runtime: _Runtime | None = app.state.runtime
        try:
            if runtime is None or not runtime.worker.is_ready:
                raise PreprocessingError(ErrorCode.MODEL_UNAVAILABLE)
            runtime.acquire_stream()
            response: _GenerationResponse | None = None
            try:
                generation = await prepare_generation(
                    request, request_id=request_id, arrival=arrival
                )
                response = _GenerationResponse(
                    generation,
                    runtime.tokenizer,
                    runtime.config.stream_write_timeout_seconds,
                    release_stream=runtime.release_stream,
                )
                return response
            finally:
                if response is None:
                    runtime.release_stream()
        except PreprocessingError as error:
            status, message = _PRE_STREAM_ERRORS[error.code]
            rejected_requests += 1
            log_lifecycle(
                request_id,
                event="request_rejected",
                previous_state="received",
                state="rejected",
                started_at=arrival,
                prompt_tokens=None,
                requested_output_tokens=None,
                output_tokens=0,
                reason=error.code,
            )
            return JSONResponse(
                status_code=status,
                content={"error": {"code": error.code.value, "message": message}},
            )

    @app.get("/healthz")
    async def health() -> Response:
        return Response(status_code=200)

    @app.get("/readyz")
    async def ready() -> Response:
        runtime: _Runtime | None = app.state.runtime
        return Response(status_code=200 if runtime is not None and runtime.worker.is_ready else 503)

    @app.get("/metrics")
    async def metrics() -> JSONResponse:
        runtime: _Runtime | None = app.state.runtime
        snapshot = _EMPTY_METRICS if runtime is None else runtime.worker.metrics_snapshot()
        block_tokens = 0 if runtime is None else runtime.config.block_tokens
        capacity = snapshot.capacity
        totals: Counter[RequestState] = Counter()
        outcomes = []
        for state, reason, count in snapshot.outcomes:
            totals[state] += count
            outcomes.append({"state": state.value, "reason": reason.value, "count": count})

        total_slots = capacity.total_blocks * block_tokens
        occupied_slots = capacity.owned_blocks * block_tokens
        return JSONResponse(
            {
                "accepted_requests": snapshot.accepted_requests,
                "completed_requests": totals[RequestState.COMPLETED],
                "failed_requests": totals[RequestState.FAILED],
                "rejected_requests": rejected_requests,
                "cancelled_requests": totals[RequestState.CANCELLED],
                "emitted_tokens": snapshot.published_tokens,
                "pending_requests": snapshot.pending_requests,
                "active_sequences": capacity.active_slots,
                "kv_cache": {
                    "total_blocks": capacity.total_blocks,
                    "occupied_blocks": capacity.owned_blocks,
                    "reserved_blocks": capacity.reserved_blocks,
                    "live_cached_token_slots": capacity.live_cached_token_slots,
                    "block_occupancy": capacity.owned_blocks / capacity.total_blocks
                    if capacity.total_blocks
                    else 0.0,
                    "reservation_ratio": capacity.reserved_blocks / capacity.total_blocks
                    if capacity.total_blocks
                    else 0.0,
                    "slot_fill": capacity.live_cached_token_slots / occupied_slots
                    if occupied_slots
                    else 0.0,
                    "effective_pool_fill": capacity.live_cached_token_slots / total_slots
                    if total_slots
                    else 0.0,
                },
                "outcomes": outcomes,
                "latency": {
                    name: {
                        **asdict(summary),
                        "mean_ns": summary.total_ns / summary.count if summary.count else None,
                    }
                    for name, summary in (
                        ("ttft", snapshot.ttft),
                        ("itl", snapshot.itl),
                        ("tpot", snapshot.tpot),
                        ("generation", snapshot.generation),
                    )
                },
            }
        )

    return app
