import asyncio
import logging
import multiprocessing
from contextlib import contextmanager
from threading import Event, current_thread
from time import monotonic, monotonic_ns
from unittest.mock import Mock, patch

import pytest
import torch
from fastapi import Request
from httpx import ASGITransport, AsyncClient

from pagedcore import service
from pagedcore.engine_types import (
    CapacityCounts,
    ErrorCode,
    GenerationCancelled,
    MonotonicTimestamp,
    RequestId,
)
from pagedcore.kv_cache import KVAllocator
from pagedcore.requests import GenerationRequest, RequestInput
from pagedcore.worker import WorkerTerminationRequired

pytestmark = pytest.mark.service


class BlockingModel:
    def __init__(self):
        self.entered = Event()
        self.resume = Event()

    def prefill(self, request, allocator):
        kv = torch.zeros((22, 1, 4, 64), dtype=torch.float16)
        allocator.append(request.request_id, kv, kv)
        assert allocator.capacity() == CapacityCounts(2, 1, 1, 1, 1, 1)
        self.entered.set()
        self.resume.wait()
        return 5


@contextmanager
def fake_runtime(model):
    tokenizer = Mock()
    weights = Mock()
    pool = torch.empty((22, 2, 2, 16, 4, 64), dtype=torch.float16)
    with (
        patch.object(
            service.AutoTokenizer, "from_pretrained", return_value=tokenizer
        ) as load_tokenizer,
        patch.object(service, "load_weights", return_value=weights) as load_weights,
        patch.object(service, "allocate_kv_pool", return_value=pool) as allocate_pool,
        patch.object(service, "PagedTokenModel", return_value=model),
    ):
        yield tokenizer, load_tokenizer, load_weights, allocate_pool


def make_request(name):
    return GenerationRequest(
        RequestInput(RequestId(name), MonotonicTimestamp(monotonic_ns()), (1,), 2, False),
        service.load_config(),
    )


@pytest.mark.asyncio
async def test_readiness_follows_initialization_and_worker_shutdown(monkeypatch):
    model = BlockingModel()
    startup_steps = []
    main_thread = current_thread()
    stopping = Event()
    original_stop = service.WorkerIteration.stop

    def stop(worker, *, timeout):
        assert timeout == 5
        stopping.set()
        original_stop(worker, timeout=timeout)

    monkeypatch.setenv("PAGEDCORE_SHUTDOWN_TIMEOUT_SECONDS", "5")
    monkeypatch.setattr(service.WorkerIteration, "stop", stop)
    with fake_runtime(model) as (tokenizer, load_tokenizer, load_weights, allocate_pool):

        def record_loader(loader, phase):
            def load(*args, **kwargs):
                assert current_thread() is not main_thread
                startup_steps.append(phase)
                return loader.return_value

            loader.side_effect = load

        record_loader(load_tokenizer, "tokenizer")
        record_loader(load_weights, "weights")
        record_loader(allocate_pool, "pool")
        app = service.create_app()
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            assert (await client.get("/readyz")).status_code == 503
            lifespan = app.router.lifespan_context(app)
            await lifespan.__aenter__()
            try:
                runtime = app.state.runtime
                assert runtime.tokenizer is tokenizer
                assert startup_steps == ["tokenizer", "weights", "pool"]
                config = service.load_config()
                load_tokenizer.assert_called_once_with(
                    config.model_id, revision=config.model_revision
                )
                load_weights.assert_called_once_with()
                allocate_pool.assert_called_once_with(config)
                assert (await client.get("/readyz")).status_code == 200
                active = make_request("active")
                assert runtime.pending.try_enqueue(active)
                assert await asyncio.to_thread(model.entered.wait, 5)
                tokenizer.encode.return_value = [1]

                async def receive():
                    return {
                        "type": "http.request",
                        "body": b'{"prompt":"x","max_new_tokens":2}',
                    }

                queued = await service.prepare_generation(
                    Request(
                        {
                            "type": "http",
                            "app": app,
                            "headers": [(b"content-type", b"application/json")],
                        },
                        receive,
                    )
                )
            finally:
                shutdown = asyncio.create_task(lifespan.__aexit__(None, None, None))
                try:
                    assert await asyncio.to_thread(stopping.wait, 5)
                    assert (await client.get("/readyz")).status_code == 503
                    assert not runtime.pending.try_enqueue(make_request("late"))
                finally:
                    model.resume.set()
                    await shutdown

            assert app.state.runtime is None
            assert runtime.worker.metrics_snapshot().capacity == CapacityCounts(2, 2, 0, 0, 0, 0)
            for request in (active, queued):
                terminal = await request.wait_terminal()
                assert isinstance(terminal, GenerationCancelled)
                assert terminal.reason is ErrorCode.SERVER_SHUTDOWN


@pytest.mark.asyncio
async def test_failed_initialization_never_publishes_readiness():
    entered = Event()
    resume = Event()

    def fail_pool(config):
        entered.set()
        assert resume.wait(timeout=10)
        raise RuntimeError("KV pool does not fit")

    with fake_runtime(BlockingModel()) as (_, _, _, allocate_pool):
        allocate_pool.side_effect = fail_pool
        app = service.create_app()

        async def startup():
            async with app.router.lifespan_context(app):
                pytest.fail("Startup should fail before entering the lifespan")

        starting = asyncio.create_task(startup())
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="http://test"
            ) as client:
                assert (await client.get("/readyz")).status_code == 503
        finally:
            resume.set()
            with pytest.raises(RuntimeError, match="KV pool does not fit"):
                await starting

        assert app.state.runtime is None
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            assert (await client.get("/readyz")).status_code == 503


def run_stuck_service(report):
    async def run():
        model = BlockingModel()
        with (
            fake_runtime(model),
            patch.object(KVAllocator, "release_all", autospec=True) as release,
        ):
            app = service.create_app()
            try:
                async with app.router.lifespan_context(app):
                    runtime = app.state.runtime
                    request = make_request("stuck")
                    assert runtime.pending.try_enqueue(request)
                    assert await asyncio.to_thread(model.entered.wait, 5)
                    started = monotonic()
            except WorkerTerminationRequired as error:
                assert app.state.runtime is runtime
                assert not runtime.worker.is_ready
                assert request.cancellation_reason is ErrorCode.SERVER_SHUTDOWN
                release.assert_not_called()
                report.send((monotonic() - started, str(error)))
            else:
                raise AssertionError("Stuck shutdown did not require process termination")

    logging.basicConfig(level=logging.CRITICAL)
    with report:
        asyncio.run(run())


def test_stuck_worker_requires_external_process_termination(record_property):
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    child = context.Process(target=run_stuck_service, args=(sender,))
    with receiver, sender:
        child.start()
        try:
            sender.close()
            assert receiver.poll(45), "Child did not report its graceful shutdown failure"
            elapsed, error = receiver.recv()
            assert 10 <= elapsed < 15
            assert "shutdown budget" in error
            assert "Process termination required" in error
            assert child.is_alive()
            started = monotonic()
            child.kill()
            child.join(timeout=5)
            record_property("graceful_wait_seconds", elapsed)
            record_property("external_termination_seconds", monotonic() - started)
            assert child.exitcode not in (0, None)
        finally:
            if child.is_alive():
                child.kill()
                child.join(timeout=5)
    child.close()
