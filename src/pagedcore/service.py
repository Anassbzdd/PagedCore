"""FastAPI lifecycle and request preprocessing for the single paged model worker."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from threading import TIMEOUT_MAX, Thread
from time import monotonic_ns
from uuid import uuid4

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from transformers import AutoTokenizer
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from pagedcore.config import PagedCoreConfig, load_config
from pagedcore.engine_types import ErrorCode, MonotonicTimestamp, RequestId
from pagedcore.kv_cache import KVAllocator, allocate_kv_pool
from pagedcore.requests import ActiveRequests, GenerationRequest, PendingRequests, RequestInput
from pagedcore.weights import load_weights
from pagedcore.worker import PagedTokenModel, WorkerIteration, WorkerTerminationRequired

_LOG = logging.getLogger(__name__)
_PRE_STREAM_ERRORS = {
    ErrorCode.INVALID_REQUEST: (400, "Request validation failed."),
    ErrorCode.REQUEST_BODY_TOO_LARGE: (413, "Request body is too large."),
    ErrorCode.CONTEXT_LIMIT_EXCEEDED: (413, "Request exceeds the model context limit."),
    ErrorCode.KV_CAPACITY_EXCEEDED: (422, "Request exceeds total KV pool capacity."),
    ErrorCode.PREPROCESSING_CAPACITY_EXCEEDED: (429, "Preprocessing capacity is exhausted."),
    ErrorCode.PENDING_QUEUE_FULL: (429, "The pending request queue is full."),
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
    # Only the service event loop accesses preprocessing state after startup.
    preprocessing_in_use: int = 0
    tokenizer_jobs: set[asyncio.Future[tuple[int, ...]]] = field(default_factory=set)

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
    return tuple(tokenizer.encode(prompt, add_special_tokens=True, truncation=False))


async def prepare_generation(request: Request, *, enqueue: bool = True) -> GenerationRequest:
    """Validate a request and, when streaming is available, enqueue it."""
    arrival = MonotonicTimestamp(monotonic_ns())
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
        inputs = RequestInput(
            RequestId(uuid4().hex), arrival, prompt_ids, max_new_tokens, ignore_eos
        )
        if inputs.required_kv_blocks > runtime.total_kv_blocks:
            raise PreprocessingError(ErrorCode.KV_CAPACITY_EXCEEDED)

        generation = GenerationRequest(inputs, config)
        rejection = runtime.pending.try_enqueue_with_error(generation, enqueue=enqueue)
        if rejection is not None:
            raise PreprocessingError(rejection)
        return generation
    finally:
        if job is not None and not job.done():
            job.add_done_callback(runtime.release_preprocessing)
        else:
            runtime.release_preprocessing(job)


def _run_worker(
    config: PagedCoreConfig, pending: PendingRequests, initialized: Future[_Runtime]
) -> None:
    if not initialized.set_running_or_notify_cancel():
        return
    try:
        tokenizer = AutoTokenizer.from_pretrained(config.model_id, revision=config.model_revision)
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
    except WorkerTerminationRequired as error:
        _LOG.critical("%s", error)


def create_app() -> FastAPI:
    running = False

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        nonlocal running
        if running:
            raise RuntimeError("The app already owns a model worker")
        config = load_config()
        pending = PendingRequests(config)
        initialized: Future[_Runtime] = Future()
        thread = Thread(
            target=_run_worker,
            args=(config, pending, initialized),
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
            deadline = loop.time() + config.shutdown_timeout_seconds
            try:
                await asyncio.to_thread(
                    runtime.worker.stop, timeout=min(config.shutdown_timeout_seconds, TIMEOUT_MAX)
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
            except WorkerTerminationRequired as error:
                _LOG.critical("Graceful shutdown failed. %s", error)
                raise
            # Keep ownership attached to the app if safe shutdown was not proved.
            app.state.runtime = None
            running = False

    app = FastAPI(lifespan=lifespan)
    app.state.runtime = None

    @app.post("/v1/generate")
    async def generate(request: Request) -> Response:
        try:
            # Requests can be validated before token delivery is available.
            await prepare_generation(request, enqueue=False)
        except PreprocessingError as error:
            status, message = _PRE_STREAM_ERRORS[error.code]
            return JSONResponse(
                status_code=status,
                content={"error": {"code": error.code.value, "message": message}},
            )
        return Response(status_code=501)

    @app.get("/readyz")
    async def ready() -> Response:
        runtime: _Runtime | None = app.state.runtime
        return Response(status_code=200 if runtime is not None and runtime.worker.is_ready else 503)

    return app
