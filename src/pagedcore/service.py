"""FastAPI lifecycle for the single paged model worker."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from concurrent.futures import Future
from contextlib import asynccontextmanager
from dataclasses import dataclass
from threading import Thread

from fastapi import FastAPI, Response
from transformers import AutoTokenizer
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from pagedcore.config import PagedCoreConfig, load_config
from pagedcore.kv_cache import KVAllocator, allocate_kv_pool
from pagedcore.requests import ActiveRequests, PendingRequests
from pagedcore.weights import load_weights
from pagedcore.worker import PagedTokenModel, WorkerIteration, WorkerTerminationRequired

_LOG = logging.getLogger(__name__)
_SHUTDOWN_TIMEOUT_SECONDS = 10.0


@dataclass(frozen=True, slots=True)
class _Runtime:
    tokenizer: PreTrainedTokenizerBase
    pending: PendingRequests
    worker: WorkerIteration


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
    except Exception as error:
        initialized.set_exception(error)
        return

    initialized.set_result(_Runtime(tokenizer, pending, worker))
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
            try:
                await asyncio.to_thread(runtime.worker.stop, timeout=_SHUTDOWN_TIMEOUT_SECONDS)
            except WorkerTerminationRequired as error:
                _LOG.critical("Graceful shutdown failed. %s", error)
                raise
            # Keep ownership attached to the app if safe shutdown was not proved.
            app.state.runtime = None
            running = False

    app = FastAPI(lifespan=lifespan)
    app.state.runtime = None

    @app.get("/readyz")
    async def ready() -> Response:
        runtime: _Runtime | None = app.state.runtime
        return Response(status_code=200 if runtime is not None and runtime.worker.is_ready else 503)

    return app
