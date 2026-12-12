import asyncio
import json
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
from tokenizers import Tokenizer, decoders, models
from transformers import PreTrainedTokenizerFast

from pagedcore import service
from pagedcore.engine_types import (
    CapacityCounts,
    ErrorCode,
    GenerationCancelled,
    GenerationCompleted,
    GenerationFailed,
    MonotonicTimestamp,
    RequestId,
    TransportStatus,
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


@pytest.fixture
def streaming_tokenizer():
    backend = Tokenizer(
        models.WordLevel(
            {
                "<unk>": 0,
                "prompt": 1,
                "</s>": 2,
                "▁Hello\n": 3,
                "<0xC3>": 4,
                "<0xA9>": 5,
                "<0xFF>": 6,
                "▁world": 7,
            },
            unk_token="<unk>",
        )
    )
    backend.decoder = decoders.Sequence(
        [
            decoders.Replace("▁", " "),
            decoders.ByteFallback(),
            decoders.Fuse(),
            decoders.Strip(" ", 1, 0),
        ]
    )
    return PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="</s>", unk_token="<unk>")


def parse_sse(response):
    assert response.headers["content-type"].split(";")[0] == "text/event-stream"
    body = response.text
    assert not body or body.endswith("\n\n")
    frames = []
    for frame in body.removesuffix("\n\n").split("\n\n") if body else ():
        event, data = frame.splitlines()
        assert event.startswith("event: ") and data.startswith("data: ")
        frames.append((event.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    assert len({payload["request_id"] for _, payload in frames}) == bool(frames)
    return frames


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("choices", "ignore_eos", "output_ids", "deltas", "finish", "flush"),
    [
        ((2,), False, (), (), "eos", ""),
        ((3, 4, 2, 5), True, (3, 4, 2, 5), ("Hello\n", "", "", ""), "length", "é"),
        ((3, 4, 2), False, (3, 4), ("Hello\n", ""), "eos", "�"),
        ((4, 5, 2, 6, 7), True, (4, 5, 2, 6, 7), ("", "", "", "", "��� world"), "length", ""),
    ],
)
async def test_generate_streams_one_frame_per_token_then_done(
    streaming_tokenizer, choices, ignore_eos, output_ids, deltas, finish, flush
):
    model = Mock()
    model.prefill.return_value = choices[0]
    model.decode.side_effect = [(token,) for token in choices[1:]]
    with fake_runtime(model) as (_, load_tokenizer, *_):
        load_tokenizer.return_value = streaming_tokenizer
        app = service.create_app()
        async with (
            app.router.lifespan_context(app),
            AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
        ):
            response = await asyncio.wait_for(
                client.post(
                    "/v1/generate",
                    json={
                        "prompt": "prompt",
                        "max_new_tokens": len(choices),
                        "ignore_eos": ignore_eos,
                    },
                ),
                timeout=5,
            )
    assert response.status_code == 200
    frames = parse_sse(response)
    assert [event for event, _ in frames] == ["token"] * len(output_ids) + ["done"]
    request_id = frames[-1][1]["request_id"]
    assert [payload for _, payload in frames[:-1]] == [
        {"request_id": request_id, "index": index, "token_id": token, "text_delta": delta}
        for index, (token, delta) in enumerate(zip(output_ids, deltas, strict=True))
    ]
    assert frames[-1][1] == {
        "request_id": request_id,
        "output_tokens": len(output_ids),
        "finish_reason": finish,
        "text_delta": flush,
    }
    assert "".join(payload["text_delta"] for _, payload in frames) == streaming_tokenizer.decode(
        output_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("cancelled", [False, True])
async def test_generation_failure_or_cancellation_never_sends_done(streaming_tokenizer, cancelled):
    def prefill(request, _allocator):
        if cancelled:
            request.signal_cancel(ErrorCode.CLIENT_DISCONNECTED)
            return 3
        raise RuntimeError("private model failure")

    model = Mock()
    model.prefill.side_effect = prefill
    with fake_runtime(model) as (_, load_tokenizer, *_):
        load_tokenizer.return_value = streaming_tokenizer
        app = service.create_app()
        async with (
            app.router.lifespan_context(app),
            AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
        ):
            response = await asyncio.wait_for(
                client.post("/v1/generate", json={"prompt": "prompt", "max_new_tokens": 1}),
                timeout=5,
            )
    assert response.status_code == 200
    frames = parse_sse(response)
    if cancelled:
        assert frames == []
    else:
        [(event, payload)] = frames
        assert event == "error"
        assert payload["error"] == {"code": "worker_failure", "message": "Generation failed."}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "trigger",
    [
        "disconnect",
        "send_error",
        "mailbox",
        "worker_failure",
        "token_timeout",
        "done_timeout",
        "success_drain",
    ],
)
async def test_blocked_write_is_supervised(streaming_tokenizer, monkeypatch, trigger):
    output_limit = {"done_timeout": 1, "success_drain": 2}.get(trigger, 8)
    deadline = "0.2" if trigger.endswith("_timeout") else "30"
    monkeypatch.setenv("PAGEDCORE_STREAM_WRITE_TIMEOUT_SECONDS", deadline)
    monkeypatch.setenv("PAGEDCORE_TOKEN_QUEUE_SIZE", "1")
    resume = Event()
    requests = []
    released = Event()
    releases = []
    model = Mock()
    release_all = KVAllocator.release_all

    def release(allocator, request_id):
        release_all(allocator, request_id)
        releases.append(request_id)
        released.set()

    monkeypatch.setattr(KVAllocator, "release_all", release)

    def prefill(request, allocator):
        requests.append(request)
        kv = torch.zeros((22, 1, 4, 64), dtype=torch.float16)
        allocator.append(request.request_id, kv, kv)
        assert allocator.capacity() == CapacityCounts(2, 1, 1, 1, 1, 1)
        return 3

    def decode(_requests, _tokens, _allocator):
        assert resume.wait(5)
        if trigger == "worker_failure":
            raise RuntimeError("private model failure")
        return (4,)

    model.prefill.side_effect = prefill
    model.decode.side_effect = decode
    incoming = asyncio.Queue()
    incoming.put_nowait(
        {
            "type": "http.request",
            "body": json.dumps({"prompt": "prompt", "max_new_tokens": output_limit}).encode(),
        }
    )
    blocked = asyncio.Event()
    abort_write = asyncio.Event()
    write_cancelled = asyncio.Event()
    sent = []

    async def send(message):
        event = b"event: done\n" if trigger == "done_timeout" else b"event: token\n"
        if message.get("body", b"").startswith(event) and not blocked.is_set():
            blocked.set()
            try:
                await abort_write.wait()
            except asyncio.CancelledError:
                write_cancelled.set()
                raise
            if trigger == "send_error":
                raise BrokenPipeError
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "method": "POST",
        "path": "/v1/generate",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
    }
    with fake_runtime(model) as (_, load_tokenizer, *_):
        load_tokenizer.return_value = streaming_tokenizer
        app = service.create_app()
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            response = asyncio.create_task(app(scope, incoming.get, send))
            writing = asyncio.create_task(blocked.wait())
            try:
                finished, _ = await asyncio.wait(
                    (writing, response), timeout=2, return_when=asyncio.FIRST_COMPLETED
                )
                if response in finished:
                    response.result()
                assert writing in finished, sent
                [request] = requests
                if trigger == "disconnect":
                    incoming.put_nowait({"type": "http.disconnect"})
                elif trigger == "send_error":
                    abort_write.set()
                elif trigger in {"mailbox", "worker_failure"}:
                    resume.set()
                elif trigger == "success_drain":
                    resume.set()
                    assert isinstance(
                        await asyncio.wait_for(request.wait_terminal(), timeout=2),
                        GenerationCompleted,
                    )
                    assert not response.done()
                    abort_write.set()

                await asyncio.wait_for(response, timeout=2)
                transport = request.transport_terminal
                assert transport is not None
                assert request.timing.transport_terminal == transport.terminal_at
                assert write_cancelled.is_set() == (trigger not in {"send_error", "success_drain"})
                if trigger in {"disconnect", "send_error", "token_timeout"}:
                    assert not released.is_set()
                    assert request.timing.generation_terminal is None
            finally:
                resume.set()
                writing.cancel()
                response.cancel()
                await asyncio.gather(response, writing, return_exceptions=True)

            generation = await asyncio.wait_for(request.wait_terminal(), timeout=2)
            assert await asyncio.to_thread(released.wait, 2)
            async with asyncio.timeout(2):
                while runtime.worker.metrics_snapshot().capacity.active_slots:
                    await asyncio.sleep(0.001)
            assert runtime.worker.metrics_snapshot().capacity == CapacityCounts(2, 2, 0, 0, 0, 0)

    assert releases == [generation.request_id]
    assert sent[0]["status"] == 200
    bodies = [message["body"] for message in sent[1:]]
    if trigger == "success_drain":
        assert isinstance(generation, GenerationCompleted)
        assert transport.status is TransportStatus.CLOSED
        assert transport.error is None
        assert [body.split(b"\n", 1)[0] for body in bodies] == [
            b"event: token",
            b"event: token",
            b"event: done",
            b"",
        ]
    elif trigger == "worker_failure":
        assert isinstance(generation, GenerationFailed)
        assert transport.status is TransportStatus.CLOSED
        assert transport.error is None
        assert bodies[0].startswith(b"event: error\n")
        assert b"worker_failure" in bodies[0]
        assert bodies[1:] == [b""]
    elif trigger in {"disconnect", "send_error"}:
        assert isinstance(generation, GenerationCancelled)
        assert generation.reason is ErrorCode.CLIENT_DISCONNECTED
        assert transport.terminal_at <= generation.terminal_at
        assert transport.status is TransportStatus.DISCONNECTED
        assert transport.error is None
        assert bodies == []
    else:
        assert transport.status is TransportStatus.FAILED
        assert transport.error is not None
        assert transport.error.code is ErrorCode.SLOW_CONSUMER
        if trigger == "done_timeout":
            assert isinstance(generation, GenerationCompleted)
            assert generation.terminal_at < transport.terminal_at
            [token] = bodies
            assert token.startswith(b"event: token\n")
        else:
            assert isinstance(generation, GenerationCancelled)
            assert generation.reason is ErrorCode.SLOW_CONSUMER
            assert bodies == []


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
