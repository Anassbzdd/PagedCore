import asyncio
import gc
import json
import logging
import multiprocessing
import socket
import weakref
from contextlib import contextmanager
from threading import Event, current_thread
from time import monotonic, monotonic_ns
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import uvicorn
from fastapi import Request
from httpx import ASGITransport, AsyncClient
from tokenizers import Tokenizer, decoders, models
from transformers import PreTrainedTokenizerFast

from pagedcore import requests as requests_module
from pagedcore import service
from pagedcore.engine_types import (
    CapacityCounts,
    EngineError,
    ErrorCode,
    FinishReason,
    GenerationCancelled,
    GenerationCompleted,
    GenerationFailed,
    MonotonicTimestamp,
    RequestId,
    RequestState,
    RequestTiming,
    TransportStatus,
)
from pagedcore.kv_cache import KVAllocator, KVStateError
from pagedcore.measurements import WorkerMeasurements, analyze_internal_timing
from pagedcore.requests import ActiveRequests, GenerationRequest, PendingRequests, RequestInput
from pagedcore.weights import LayerWeights, TinyLlamaWeights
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
def fake_runtime(model, *, pool_blocks=2):
    tokenizer = Mock()
    weights = Mock()
    pool = torch.empty((22, 2, pool_blocks, 16, 4, 64), dtype=torch.float16)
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
@pytest.mark.parametrize("origin", [0, 9_000_000_000_000_000])
@pytest.mark.parametrize("delivery_failure", [False, True])
@pytest.mark.parametrize("outcome", ["length", "zero_eos", "worker_failure"])
async def test_stream_measurements_use_server_clock_and_preserve_generation(
    streaming_tokenizer, monkeypatch, origin, delivery_failure, outcome
):
    now_ns = origin + 1_000_000
    monkeypatch.setattr(requests_module, "monotonic_ns", lambda: now_ns)
    config = service.load_config()
    request = GenerationRequest(
        RequestInput(RequestId("timed-stream"), MonotonicTimestamp(now_ns), (1,), 1, False),
        config,
    )
    assert request.timing is None
    pending = PendingRequests(config)
    now_ns = origin + 10_000_000
    assert pending.try_enqueue(request)
    now_ns = origin + 20_000_000
    assert ActiveRequests(config).add(request)
    assert pending.pop() is request
    assert request.start_prefill()
    token_times = ()
    if outcome != "zero_eos":
        now_ns = origin + 30_000_000
        assert request.publish_token(4)  # Incomplete UTF-8 produces an empty text delta.
        token_times = (MonotonicTimestamp(now_ns),)
    now_ns = origin + 40_000_000
    result = {
        "length": FinishReason.LENGTH,
        "zero_eos": FinishReason.EOS,
        "worker_failure": EngineError(ErrorCode.WORKER_FAILURE, "Generation failed."),
    }[outcome]
    terminal = request.finish(result)
    metrics = pending.metrics_snapshot(CapacityCounts(0, 0, 0, 0, 0, 0))
    assert request.timing == RequestTiming(
        MonotonicTimestamp(origin + 10_000_000),
        MonotonicTimestamp(origin + 20_000_000),
        token_times[0] if token_times else None,
        token_times[-1] if token_times else None,
        terminal.terminal_at,
    )
    sent = []

    async def send(message):
        nonlocal now_ns
        now_ns = origin + 80_000_000
        body = message.get("body", b"")
        if delivery_failure and body.startswith((b"event: done\n", b"event: error\n")):
            raise BrokenPipeError
        sent.append(message)

    await asyncio.wait_for(
        service._GenerationResponse(request, streaming_tokenizer, 1)({}, asyncio.Queue().get, send),
        timeout=2,
    )
    transport = request.transport_terminal
    assert transport.terminal_at == origin + 80_000_000
    assert transport.status is (
        TransportStatus.DISCONNECTED if delivery_failure else TransportStatus.CLOSED
    )
    assert transport.error is None
    assert request.cancellation_reason is None
    assert await request.wait_terminal() is terminal
    assert request.finish(FinishReason.EOS) is terminal
    request.finish_transport(TransportStatus.FAILED, None)
    assert request.transport_terminal is transport
    assert pending.metrics_snapshot(CapacityCounts(0, 0, 0, 0, 0, 0)) == metrics
    timing = request.timing
    assert timing.generation_terminal == origin + 40_000_000
    latencies = analyze_internal_timing(timing, token_times)
    assert latencies.generation_seconds == 0.03
    assert latencies.stream_seconds == 0.07
    assert latencies.ttft_seconds == (None if outcome == "zero_eos" else 0.02)
    assert terminal.state is (
        RequestState.FAILED if outcome == "worker_failure" else RequestState.COMPLETED
    )
    if outcome == "worker_failure":
        assert terminal.error.code is ErrorCode.WORKER_FAILURE
    else:
        assert terminal.finish_reason is result
    if not delivery_failure:
        bodies = b"".join(message.get("body", b"") for message in sent)
        if outcome == "worker_failure":
            assert b"event: error\n" in bodies and b"event: done\n" not in bodies
        else:
            assert b"event: done\n" in bodies
            assert bodies.count(b"event: token\n") == len(token_times)
            if token_times:
                assert b'"text_delta":""' in bodies


async def post_generation(app, receive, send):
    await app(
        {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "method": "POST",
            "path": "/v1/generate",
            "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
        },
        receive,
        send,
    )


async def wait_for_capacity(client, *, active, pending):
    async with asyncio.timeout(5):
        while True:
            metrics = (await client.get("/metrics")).json()
            if (metrics["active_sequences"], metrics["pending_requests"]) == (active, pending):
                return metrics
            await asyncio.sleep(0.001)


@pytest.mark.asyncio
async def test_completed_streams_keep_bounded_transport_slots(streaming_tokenizer):
    config = service.PagedCoreConfig(
        max_preprocessing_requests=1, max_pending_requests=1, max_active_sequences=1
    )
    model = SimpleNamespace(prefill=lambda *_: 3)
    blocked_streams = []
    sending = set()

    async def start_blocked_stream(app):
        inbound = asyncio.Queue()
        inbound.put_nowait(
            {"type": "http.request", "body": b'{"prompt":"prompt","max_new_tokens":1}'}
        )
        writing_done = asyncio.Event()
        never = asyncio.Event()

        async def send(message):
            assert inbound not in sending
            if message.get("body", b"").startswith(b"event: done\n"):
                sending.add(inbound)
                writing_done.set()
                try:
                    await never.wait()
                finally:
                    sending.remove(inbound)

        response = asyncio.create_task(post_generation(app, inbound.get, send))
        blocked_streams.append((inbound, response))
        await asyncio.wait_for(writing_done.wait(), 5)

    with fake_runtime(model) as (_, load_tokenizer, *_):
        load_tokenizer.return_value = streaming_tokenizer
        app = service.create_app(config)
        async with (
            app.router.lifespan_context(app),
            AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
        ):
            try:
                for _ in range(3):
                    await start_blocked_stream(app)
                    await wait_for_capacity(client, active=0, pending=0)
                assert len(sending) == 3
                blocked_receive = Mock(side_effect=AssertionError("Overflow read a body"))
                messages = []

                async def send_rejection(message):
                    messages.append(message)

                overflow = 16
                for _ in range(overflow):
                    await asyncio.wait_for(post_generation(app, blocked_receive, send_rejection), 5)
                blocked_receive.assert_not_called()
                assert len(messages) == 2 * overflow
                assert all(message["status"] == 429 for message in messages[::2])
                assert all(
                    json.loads(message["body"])["error"]["code"] == "stream_capacity_exceeded"
                    for message in messages[1::2]
                )
                assert len(sending) == 3

                inbound, response = blocked_streams[0]
                inbound.put_nowait({"type": "http.disconnect"})
                await asyncio.wait_for(response, 5)
                peer = await client.post(
                    "/v1/generate", json={"prompt": "prompt", "max_new_tokens": 1}
                )
                assert [event for event, _ in parse_sse(peer)] == ["token", "done"]
                assert len(sending) == 2
            finally:
                for _, response in blocked_streams:
                    response.cancel()
                await asyncio.gather(
                    *(response for _, response in blocked_streams), return_exceptions=True
                )
            assert not sending
            assert app.state.runtime.streams_in_use == 0
            final = await wait_for_capacity(client, active=0, pending=0)
            assert final["completed_requests"] == 4
            assert final["rejected_requests"] == overflow


@pytest.mark.asyncio
async def test_request_churn_does_not_retain_requests_or_expand_metrics(
    streaming_tokenizer, caplog, monkeypatch
):
    references = []

    def prefill(request, _allocator):
        references.append(weakref.ref(request))
        match len(references) % 3:
            case 0:
                return 2
            case 1:
                return 3
            case _:
                raise RuntimeError("private-model-diagnostic")

    logger = logging.getLogger("pagedcore.lifecycle")
    caplog.set_level(logging.INFO, logger=logger.name)
    with fake_runtime(SimpleNamespace(prefill=prefill)) as (_, load_tokenizer, *_):
        load_tokenizer.return_value = streaming_tokenizer
        app = service.create_app()
        async with (
            app.router.lifespan_context(app),
            AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
        ):
            monkeypatch.setattr(logger, "propagate", True)
            sizes = []
            for count in (3, 96):
                for _ in range(count - len(references)):
                    response = await client.post(
                        "/v1/generate",
                        json={"prompt": "private-prompt", "max_new_tokens": 1},
                        headers={"authorization": "Bearer private-credential"},
                    )
                    assert response.status_code == 200
                metrics = await wait_for_capacity(client, active=0, pending=0)
                sizes.append(len(json.dumps(metrics)))
                assert metrics["accepted_requests"] == count
                assert metrics["completed_requests"] == 2 * count // 3
                assert metrics["emitted_tokens"] == metrics["failed_requests"] == count // 3
                assert metrics["latency"]["generation"]["count"] == count
                assert {
                    (row["state"], row["reason"], row["count"]) for row in metrics["outcomes"]
                } == {
                    ("completed", "length", count // 3),
                    ("completed", "eos", count // 3),
                    ("failed", "worker_failure", count // 3),
                }
                assert metrics["kv_cache"]["reserved_blocks"] == 0
                gc.collect()
                assert all(reference() is None for reference in references)

    # Integer counters and durations can gain digits without growing label cardinality.
    assert sizes[1] < sizes[0] + 128
    assert "Hello" not in json.dumps(metrics) + caplog.text
    assert "private-" not in json.dumps(metrics) + caplog.text
    assert "token_id" not in json.dumps(metrics) + caplog.text
    assert "request_id" not in json.dumps(metrics)


@pytest.mark.asyncio
@pytest.mark.integration
async def test_http_generation_runs_owned_prefill_and_cached_decode(
    streaming_tokenizer, monkeypatch
):
    # With zero residual projections, the untied head maps prompt -> 3 -> 7
    # -> EOS. The value projection still populates KV at each consumed position.
    width = 2048
    norm = torch.ones(width, dtype=torch.float16)
    dense_zero = torch.zeros((width, width), dtype=torch.float16)
    kv_zero = torch.zeros((256, width), dtype=torch.float16)
    value = kv_zero.clone()
    value[0, :3] = 1
    gate = torch.zeros((1, width), dtype=torch.float16)
    layer = LayerWeights(norm, dense_zero, kv_zero, value, dense_zero, norm, gate, gate, gate.T)
    embedding = torch.zeros((8, width), dtype=torch.float16)
    head = torch.zeros_like(embedding)
    for column, (source, target) in enumerate(((1, 3), (3, 7), (7, 2))):
        embedding[source, column] = 1
        head[target, column] = 1
    weights = TinyLlamaWeights(embedding, (layer,) * 22, norm, head)
    pool = torch.full((22, 2, 2, 16, 4, 64), torch.nan, dtype=torch.float16)
    monkeypatch.setattr(
        service.AutoTokenizer, "from_pretrained", lambda *a, **kw: streaming_tokenizer
    )
    monkeypatch.setattr(service, "load_weights", lambda: weights)
    monkeypatch.setattr(service, "allocate_kv_pool", lambda config: pool)
    app = service.create_app()
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
        asyncio.timeout(20),
    ):
        response = await client.post("/v1/generate", json={"prompt": "prompt", "max_new_tokens": 3})
        frames = parse_sse(response)
        assert [event for event, _ in frames] == ["token", "token", "done"]
        assert [payload["token_id"] for _, payload in frames[:-1]] == [3, 7]
        assert frames[-1][1]["finish_reason"] == "eos"
        assert frames[-1][1]["output_tokens"] == 2
        runtime = app.state.runtime
        await wait_for_capacity(client, active=0, pending=0)
        assert runtime.worker.metrics_snapshot().capacity == CapacityCounts(2, 2, 0, 0, 0, 0)
        assert runtime.streams_in_use == 0

    values = pool[:, 1, :, :, 0, 0]
    [written_block] = values.isfinite().any(dim=(0, 2)).nonzero().flatten().tolist()
    assert torch.all(values[:, written_block, :3] > 0)
    assert torch.isnan(values[:, written_block, 3:]).all()


@pytest.mark.asyncio
async def test_rendering_failure_closes_delivery_without_exposing_tokenizer_error(
    streaming_tokenizer, caplog, monkeypatch
):
    generation_events = service._generation_events

    async def render_after_completion(generation, tokenizer):
        assert isinstance(await generation.wait_terminal(), GenerationCompleted)
        async for event in generation_events(generation, tokenizer):
            yield event

    def decode(*_args, **_kwargs):
        raise RuntimeError("private-rendering-diagnostic")

    monkeypatch.setattr(service, "_generation_events", render_after_completion)
    monkeypatch.setattr(streaming_tokenizer, "decode", decode)
    logger = logging.getLogger("pagedcore.lifecycle")
    caplog.set_level(logging.INFO, logger=logger.name)
    with fake_runtime(SimpleNamespace(prefill=lambda *_: 3)) as (_, load_tokenizer, *_):
        load_tokenizer.return_value = streaming_tokenizer
        app = service.create_app()
        async with (
            app.router.lifespan_context(app),
            AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
        ):
            monkeypatch.setattr(logger, "propagate", True)
            response = await client.post(
                "/v1/generate", json={"prompt": "prompt", "max_new_tokens": 1}
            )
            [(event, payload)] = parse_sse(response)
            metrics = await wait_for_capacity(client, active=0, pending=0)
    assert event == "error"
    assert payload["error"] == {"code": "worker_failure", "message": "Generation failed."}
    assert "private-rendering-diagnostic" not in response.text + caplog.text
    assert metrics["completed_requests"] == 1
    assert metrics["failed_requests"] == 0
    assert any(
        event["event"] == "transport_terminal"
        and event["state"] == "failed"
        and event["reason"] == "worker_failure"
        for event in (
            json.loads(record.message) for record in caplog.records if record.name == logger.name
        )
    )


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
    streaming_tokenizer, choices, ignore_eos, output_ids, deltas, finish, flush, capsys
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
    logs = capsys.readouterr().err
    events = [json.loads(line) for line in logs.splitlines()]
    assert all(event["request_id"] == request_id for event in events)
    assert [event["state"] for event in events] == [
        "validated",
        "pending",
        "admitted",
        "prefilling",
        *(["decoding"] if len(choices) > 1 else []),
        "completed",
        events[-1]["state"],
    ]
    assert events[-2]["reason"] == finish
    assert events[-2]["output_tokens"] == len(output_ids)
    assert events[-1]["event"] == "transport_terminal"
    assert events[-1]["state"] in {"closed", "disconnected"}
    for private in ("Hello", "world", "token_id", "text_delta"):
        assert private not in logs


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
            metrics_response = await client.get("/metrics")
    assert response.status_code == 200
    metrics = metrics_response.json()
    assert metrics["accepted_requests"] == 1
    assert metrics["completed_requests"] == metrics["emitted_tokens"] == 0
    assert metrics["failed_requests"] == int(not cancelled)
    assert metrics["cancelled_requests"] == int(cancelled)
    assert "private model failure" not in metrics_response.text
    frames = parse_sse(response)
    if cancelled:
        assert frames == []
    else:
        [(event, payload)] = frames
        assert event == "error"
        assert payload["error"] == {"code": "worker_failure", "message": "Generation failed."}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "capacity, ratios",
    [
        (None, (0.0, 0.0, 0.0, 0.0)),
        (CapacityCounts(8, 8, 0, 4, 1, 0), (0.0, 0.5, 0.0, 0.0)),
        (CapacityCounts(8, 6, 2, 4, 1, 17), (0.25, 0.5, 0.53125, 0.1328125)),
    ],
    ids=["uninitialized", "reserved-before-allocation", "partially-filled"],
)
async def test_metrics_definitions_with_synthetic_capacity(capacity, ratios):
    app = service.create_app()
    if capacity is not None:
        snapshot = WorkerMeasurements().snapshot(0, capacity)
        app.state.runtime = Mock(config=service.load_config())
        app.state.runtime.worker.metrics_snapshot.return_value = snapshot

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/metrics")

    assert response.status_code == 200
    metrics = response.json()
    kv = metrics["kv_cache"]
    assert (
        kv["block_occupancy"],
        kv["reservation_ratio"],
        kv["slot_fill"],
        kv["effective_pool_fill"],
    ) == ratios
    empty_summary = dict(count=0, total_ns=0, mean_ns=None, p50_ns=None, p95_ns=None, p99_ns=None)
    assert metrics["latency"] == {
        name: empty_summary for name in ("ttft", "itl", "tpot", "generation")
    }


@pytest.mark.asyncio
async def test_metrics_reports_generation_totals_and_worker_capacity(streaming_tokenizer):
    decoding = Event()
    resume = Event()
    model = Mock()

    def prefill(request, allocator):
        kv = torch.zeros((22, 1, 4, 64), dtype=torch.float16)
        allocator.append(request.request_id, kv, kv)
        return 3

    def decode(_requests, _tokens, _allocator):
        if model.decode.call_count == 2:
            decoding.set()
            assert resume.wait(5)
        return (7,)

    model.prefill.side_effect = prefill
    model.decode.side_effect = decode
    with fake_runtime(model) as (_, load_tokenizer, *_):
        load_tokenizer.return_value = streaming_tokenizer
        app = service.create_app()
        async with (
            app.router.lifespan_context(app),
            AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
        ):
            rejected = await client.post("/v1/generate", json={"private field": "private value"})
            assert rejected.status_code == 400
            generating = asyncio.create_task(
                client.post("/v1/generate", json={"prompt": "private prompt", "max_new_tokens": 3})
            )
            try:
                assert await asyncio.to_thread(decoding.wait, 5)
                response = await client.get("/metrics")
                assert response.status_code == 200
                assert response.headers["content-type"] == "application/json"
                current = response.json()
                assert current["accepted_requests"] == current["rejected_requests"] == 1
                assert current["emitted_tokens"] == 2
                assert current["completed_requests"] == 0
                assert current["active_sequences"] == 1
                assert current["kv_cache"] == {
                    "total_blocks": 2,
                    "occupied_blocks": 1,
                    "reserved_blocks": 1,
                    "live_cached_token_slots": 1,
                    "block_occupancy": 0.5,
                    "reservation_ratio": 0.5,
                    "slot_fill": 1 / 16,
                    "effective_pool_fill": 1 / 32,
                }
            finally:
                resume.set()
                generated = await asyncio.wait_for(generating, timeout=5)

            async with asyncio.timeout(5):
                while (response := await client.get("/metrics")).json()["active_sequences"]:
                    await asyncio.sleep(0.001)
            final = response.json()
            assert final["completed_requests"] == 1
            assert final["emitted_tokens"] == 3
            assert final["pending_requests"] == final["kv_cache"]["live_cached_token_slots"] == 0
            assert final["kv_cache"]["occupied_blocks"] == final["kv_cache"]["reserved_blocks"] == 0
            assert final["outcomes"] == [{"state": "completed", "reason": "length", "count": 1}]
            assert final["latency"]["ttft"]["count"] == 1
            assert final["latency"]["itl"]["count"] == 2
            for summary in final["latency"].values():
                assert summary["mean_ns"] == summary["total_ns"] / summary["count"]
            frames = parse_sse(generated)
            assert frames[-1][0] == "done"
            for private in ("private", "Hello", "world", "token_id", frames[-1][1]["request_id"]):
                assert private not in response.text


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

    with fake_runtime(model) as (_, load_tokenizer, *_):
        load_tokenizer.return_value = streaming_tokenizer
        app = service.create_app()
        async with (
            app.router.lifespan_context(app),
            AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
        ):
            runtime = app.state.runtime
            response = asyncio.create_task(post_generation(app, incoming.get, send))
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
                    peer = await asyncio.wait_for(
                        client.post("/v1/generate", json={"prompt": "prompt", "max_new_tokens": 1}),
                        timeout=5,
                    )
                    frames = parse_sse(peer)
                    assert [event for event, _ in frames] == ["token", "done"]
                    assert frames[-1][1]["request_id"] != request.request_id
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
            assert runtime.streams_in_use == 0

    assert releases == (
        [generation.request_id, frames[-1][1]["request_id"]]
        if trigger == "success_drain"
        else [generation.request_id]
    )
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
async def test_concurrent_generations_obey_default_pending_and_active_limits(
    streaming_tokenizer, monkeypatch
):
    monkeypatch.delenv("PAGEDCORE_MAX_PENDING_REQUESTS", raising=False)
    monkeypatch.delenv("PAGEDCORE_MAX_ACTIVE_SEQUENCES", raising=False)
    prefill_entered = Event()
    resume_prefill = Event()
    full_batch = Event()
    active_limit_reached = Event()
    resume_decode = Event()
    model = Mock()

    def prefill(_request, _allocator):
        if not prefill_entered.is_set():
            prefill_entered.set()
            assert resume_prefill.wait(10)
        return 2 if resume_decode.is_set() else 3

    def decode(requests, _tokens, _allocator):
        if len(requests) == 32:
            if full_batch.is_set():
                # Let the first full iteration publish its capacity before pausing.
                active_limit_reached.set()
                assert resume_decode.wait(10)
            full_batch.set()
        return (2 if resume_decode.is_set() else 3,) * len(requests)

    model.prefill.side_effect = prefill
    model.decode.side_effect = decode
    payload = {"prompt": "prompt", "max_new_tokens": 40}
    with fake_runtime(model, pool_blocks=100) as (_, load_tokenizer, *_):
        load_tokenizer.return_value = streaming_tokenizer
        app = service.create_app()
        async with (
            app.router.lifespan_context(app),
            AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
            asyncio.timeout(20),
            asyncio.TaskGroup() as group,
        ):
            responses = [group.create_task(client.post("/v1/generate", json=payload))]
            try:
                assert await asyncio.to_thread(prefill_entered.wait, 5)
                for pending in range(1, 65):
                    responses.append(group.create_task(client.post("/v1/generate", json=payload)))
                    await wait_for_capacity(client, active=0, pending=pending)

                overflow = await client.post("/v1/generate", json=payload)
                assert overflow.status_code == 429
                assert overflow.json()["error"]["code"] == "pending_queue_full"
                assert all(not response.done() for response in responses)

                resume_prefill.set()
                assert await asyncio.to_thread(active_limit_reached.wait, 5)
                metrics = await wait_for_capacity(client, active=32, pending=33)
                assert metrics["kv_cache"]["reserved_blocks"] == 96
                assert metrics["kv_cache"]["total_blocks"] == 100
                assert all(not response.done() for response in responses)
            finally:
                resume_prefill.set()
                resume_decode.set()

            await asyncio.gather(*responses)
            metrics = await wait_for_capacity(client, active=0, pending=0)
            assert metrics["completed_requests"] == 65
            assert metrics["kv_cache"]["reserved_blocks"] == 0

        request_ids = set()
        for response in responses:
            result = response.result()
            assert result.status_code == 200
            frames = parse_sse(result)
            assert frames[-1][0] == "done"
            assert frames[-1][1]["finish_reason"] == "eos"
            request_ids.add(frames[-1][1]["request_id"])
        assert len(request_ids) == 65
        assert app.state.runtime is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stage", [RequestState.PENDING, RequestState.PREFILLING, RequestState.DECODING]
)
async def test_disconnect_closes_stream_and_releases_worker_ownership(
    streaming_tokenizer, stage, monkeypatch
):
    entered = Event()
    resume = Event()
    released = Event()
    calls = []
    releases = []
    model = Mock()
    release_all = KVAllocator.release_all

    def release(allocator, request_id):
        release_all(allocator, request_id)
        releases.append(request_id)
        released.set()

    monkeypatch.setattr(KVAllocator, "release_all", release)

    def prefill(request, allocator):
        calls.append(request)
        kv = torch.zeros((22, 1, 4, 64), dtype=torch.float16)
        allocator.append(request.request_id, kv, kv)
        if stage is not RequestState.DECODING:
            entered.set()
            assert resume.wait(10)
        return 3

    def decode(requests, _tokens, _allocator):
        entered.set()
        assert resume.wait(10)
        return (7,) * len(requests)

    model.prefill.side_effect = prefill
    model.decode.side_effect = decode
    incoming = asyncio.Queue()
    incoming.put_nowait({"type": "http.request", "body": b'{"prompt":"prompt","max_new_tokens":2}'})
    response_started = asyncio.Event()
    first_token = asyncio.Event()
    sent = []

    async def send(message):
        sent.append(message)
        if message["type"] == "http.response.start":
            response_started.set()
        elif message["body"].startswith(b"event: token\n"):
            first_token.set()

    with fake_runtime(model) as (_, load_tokenizer, *_):
        load_tokenizer.return_value = streaming_tokenizer
        app = service.create_app()
        async with (
            app.router.lifespan_context(app),
            AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
            asyncio.TaskGroup() as group,
        ):
            try:
                if stage is RequestState.PENDING:
                    peer = group.create_task(
                        client.post("/v1/generate", json={"prompt": "prompt", "max_new_tokens": 1})
                    )
                    assert await asyncio.to_thread(entered.wait, 5)
                response = group.create_task(post_generation(app, incoming.get, send))
                await asyncio.wait_for(response_started.wait(), 5)
                assert await asyncio.to_thread(entered.wait, 5)
                if stage is RequestState.PENDING:
                    request = None
                    await wait_for_capacity(client, active=0, pending=1)
                else:
                    [request] = calls
                    assert request.state is stage
                if stage is RequestState.DECODING:
                    await asyncio.wait_for(first_token.wait(), 5)

                incoming.put_nowait({"type": "http.disconnect"})
                await asyncio.wait_for(response, 5)
                assert sent[0]["status"] == 200
                if request is not None:
                    assert request.transport_terminal.status is TransportStatus.DISCONNECTED
                    assert request.timing.generation_terminal is None
                assert [message["body"].partition(b"\n")[0] for message in sent[1:]] == (
                    [b"event: token"] if stage is RequestState.DECODING else []
                )
            finally:
                resume.set()

            if request is None:
                frames = parse_sse(await asyncio.wait_for(peer, 5))
                assert [event for event, _ in frames] == ["token", "done"]
                owner = frames[-1][1]["request_id"]
                assert [call.request_id for call in calls] == [owner]
            else:
                terminal = await asyncio.wait_for(request.wait_terminal(), 5)
                assert isinstance(terminal, GenerationCancelled)
                assert terminal.reason is ErrorCode.CLIENT_DISCONNECTED
                owner = terminal.request_id
            assert await asyncio.to_thread(released.wait, 5)
            metrics = await wait_for_capacity(client, active=0, pending=0)
            assert {"state": "cancelled", "reason": "client_disconnected", "count": 1} in metrics[
                "outcomes"
            ]
            assert metrics["kv_cache"]["occupied_blocks"] == 0
            assert metrics["kv_cache"]["reserved_blocks"] == 0
            assert metrics["kv_cache"]["live_cached_token_slots"] == 0
        assert releases == [owner]


@pytest.mark.asyncio
async def test_unsafe_worker_failure_closes_admission_and_readiness(streaming_tokenizer):
    model = Mock()
    model.prefill.side_effect = KVStateError("private ownership failure")
    with fake_runtime(model) as (_, load_tokenizer, *_):
        load_tokenizer.return_value = streaming_tokenizer
        app = service.create_app()
        with pytest.raises(WorkerTerminationRequired, match="without safe cleanup"):
            async with (
                app.router.lifespan_context(app),
                AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
            ):
                assert (await client.get("/readyz")).status_code == 200
                failed = await asyncio.wait_for(
                    client.post("/v1/generate", json={"prompt": "prompt", "max_new_tokens": 1}), 5
                )
                assert [event for event, _ in parse_sse(failed)] == ["error"]
                assert "private ownership failure" not in failed.text
                assert (await client.get("/healthz")).status_code == 200
                assert (await client.get("/readyz")).status_code == 503
                rejected = await client.post("/v1/generate", json={"prompt": "prompt"})
                assert rejected.status_code == 503
                assert rejected.json()["error"]["code"] == "model_unavailable"


@pytest.mark.asyncio
async def test_live_http_client_receives_incremental_sse_and_can_disconnect(streaming_tokenizer):
    resume = Event()
    model = Mock()
    model.prefill.return_value = 3

    def decode(requests, _tokens, _allocator):
        assert resume.wait(10)
        return (7,) * len(requests)

    model.decode.side_effect = decode
    with (
        fake_runtime(model) as (_, load_tokenizer, *_),
        socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener,
    ):
        load_tokenizer.return_value = streaming_tokenizer
        listener.bind(("127.0.0.1", 0))
        host, port = listener.getsockname()
        app = service.create_app()
        server = uvicorn.Server(
            uvicorn.Config(app, lifespan="on", http="h11", log_level="critical", access_log=False)
        )
        async with asyncio.TaskGroup() as group:
            serving = group.create_task(server.serve(sockets=[listener]))
            try:
                async with asyncio.timeout(5):
                    while not server.started:
                        assert not serving.done()
                        await asyncio.sleep(0.001)
                async with AsyncClient(base_url=f"http://{host}:{port}", trust_env=False) as client:
                    payload = {"prompt": "prompt", "max_new_tokens": 2}
                    async with client.stream("POST", "/v1/generate", json=payload) as response:
                        assert response.status_code == 200
                        assert response.headers["content-type"].split(";")[0] == "text/event-stream"
                        lines = response.aiter_lines()
                        assert await anext(lines) == "event: token"
                        data = await anext(lines)
                        frame = json.loads(data.removeprefix("data: "))
                        assert frame["index"] == 0 and frame["text_delta"] == "Hello\n"
                        assert await anext(lines) == ""
                        [request, _] = model.prefill.call_args.args
                    async with asyncio.timeout(5):
                        while request.cancellation_reason is None:
                            await asyncio.sleep(0.001)
                    assert request.cancellation_reason is ErrorCode.CLIENT_DISCONNECTED
                    resume.set()
                    terminal = await asyncio.wait_for(request.wait_terminal(), 5)
                    assert isinstance(terminal, GenerationCancelled)
                    assert terminal.output_tokens == 1
                    healthy = await client.post("/v1/generate", json=payload)
                    assert [event for event, _ in parse_sse(healthy)] == ["token", "token", "done"]
                    metrics = await wait_for_capacity(client, active=0, pending=0)
                    assert metrics["cancelled_requests"] == metrics["completed_requests"] == 1
                    assert metrics["kv_cache"]["reserved_blocks"] == 0
            finally:
                resume.set()
                server.should_exit = True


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
            assert (await client.get("/healthz")).status_code == 200
            assert (await client.get("/readyz")).status_code == 503
            assert (await client.post("/v1/generate")).status_code == 503
            metrics = await client.get("/metrics")
            assert metrics.status_code == 200
            assert (
                metrics.json()["accepted_requests"]
                == metrics.json()["kv_cache"]["total_blocks"]
                == 0
            )
            assert metrics.json()["rejected_requests"] == 1
            assert all(summary["mean_ns"] is None for summary in metrics.json()["latency"].values())
            lifespan = app.router.lifespan_context(app)
            await lifespan.__aenter__()
            try:
                runtime = app.state.runtime
                assert runtime.tokenizer is tokenizer
                assert startup_steps == ["tokenizer", "weights", "pool"]
                config = service.load_config()
                load_tokenizer.assert_called_once_with(
                    config.model_id, revision=config.model_revision, trust_remote_code=False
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
                assert (await client.get("/metrics")).json()["pending_requests"] == 1
            finally:
                shutdown = asyncio.create_task(lifespan.__aexit__(None, None, None))
                try:
                    assert await asyncio.to_thread(stopping.wait, 5)
                    assert (await client.get("/readyz")).status_code == 503
                    assert (await client.get("/healthz")).status_code == 200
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
async def test_shutdown_waits_for_preprocessing_before_releasing_runtime(monkeypatch):
    entered = Event()
    resume = Event()
    tokenizer = Mock()
    model = SimpleNamespace(prefill=lambda *_: 3)

    def tokenize(_tokenizer, _prompt):
        entered.set()
        assert resume.wait(10)
        return (1,)

    monkeypatch.setenv("PAGEDCORE_SHUTDOWN_TIMEOUT_SECONDS", "5")
    monkeypatch.setattr(service, "_tokenize_prompt", tokenize)
    with fake_runtime(model) as (_, load_tokenizer, *_):
        load_tokenizer.return_value = tokenizer
        app = service.create_app()
        lifespan = app.router.lifespan_context(app)
        await lifespan.__aenter__()
        runtime = app.state.runtime
        incoming = asyncio.Queue()
        incoming.put_nowait(
            {"type": "http.request", "body": b'{"prompt":"prompt","max_new_tokens":1}'}
        )
        sent = []

        async def send(message):
            sent.append(message)

        request_task = asyncio.create_task(post_generation(app, incoming.get, send))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            assert runtime.preprocessing_in_use == 1
            shutdown = asyncio.create_task(lifespan.__aexit__(None, None, None))
            async with asyncio.timeout(5):
                while runtime.worker.is_ready:
                    await asyncio.sleep(0.001)
            assert not shutdown.done()
            assert runtime.worker.metrics_snapshot().capacity == CapacityCounts(2, 2, 0, 0, 0, 0)
            resume.set()
            await asyncio.wait_for(request_task, 5)
            await asyncio.wait_for(shutdown, 5)
        finally:
            resume.set()
            if not request_task.done():
                request_task.cancel()
            await asyncio.gather(request_task, return_exceptions=True)

        assert app.state.runtime is None
        assert runtime.preprocessing_in_use == 0
        assert not runtime.tokenizer_jobs
        assert runtime.worker.metrics_snapshot().capacity == CapacityCounts(2, 2, 0, 0, 0, 0)
        assert sent[0]["status"] == 503


@pytest.mark.asyncio
async def test_shutdown_cancels_active_request_with_blocked_send(streaming_tokenizer, monkeypatch):
    monkeypatch.setenv("PAGEDCORE_STREAM_WRITE_TIMEOUT_SECONDS", "30")
    entered = Event()
    resume = Event()
    model = Mock()
    model.prefill.return_value = 3
    decode_calls = 0

    def decode(_requests, _tokens, _allocator):
        nonlocal decode_calls
        decode_calls += 1
        if decode_calls == 1:
            return (4,)
        entered.set()
        assert resume.wait(10)
        return (5,)

    model.decode.side_effect = decode
    incoming = asyncio.Queue()
    incoming.put_nowait({"type": "http.request", "body": b'{"prompt":"prompt","max_new_tokens":3}'})
    writing = asyncio.Event()
    write_cancelled = asyncio.Event()

    async def send(message):
        if message.get("body", b"").startswith(b"event: token\n"):
            writing.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                write_cancelled.set()
                raise

    with fake_runtime(model) as (_, load_tokenizer, *_):
        load_tokenizer.return_value = streaming_tokenizer
        app = service.create_app()
        lifespan = app.router.lifespan_context(app)
        await lifespan.__aenter__()
        runtime = app.state.runtime
        response = asyncio.create_task(post_generation(app, incoming.get, send))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            await asyncio.wait_for(writing.wait(), 5)
            shutdown = asyncio.create_task(lifespan.__aexit__(None, None, None))
            async with asyncio.timeout(5):
                while runtime.worker.is_ready:
                    await asyncio.sleep(0.001)
            resume.set()
            await asyncio.wait_for(response, 5)
            await asyncio.wait_for(shutdown, 5)
        finally:
            resume.set()
            if not response.done():
                response.cancel()
            await asyncio.gather(response, return_exceptions=True)

        assert write_cancelled.is_set()
        assert runtime.worker.metrics_snapshot().capacity == CapacityCounts(2, 2, 0, 0, 0, 0)
        assert runtime.streams_in_use == 0
        assert app.state.runtime is None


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
            record_property("shutdown_outcome", "graceful_wait_failed")
            record_property("escalation", "external_process_termination")
            record_property("live_resource_cleanup_claimed", False)
            assert child.exitcode not in (0, None)
        finally:
            if child.is_alive():
                child.kill()
                child.join(timeout=5)
    child.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("device", ["cpu", pytest.param("t4", marks=pytest.mark.gpu)])
async def test_service_soak_and_restart(device, streaming_tokenizer, monkeypatch, tmp_path):
    from contextlib import nullcontext
    from mmap import PAGESIZE
    from pathlib import Path

    from tokenizers.pre_tokenizers import Whitespace

    from pagedcore.oracle import reference_math

    cuda = device == "t4"
    if cuda:
        if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0):
            pytest.skip("Requires an NVIDIA T4")
        assert torch.cuda.device_count() == 1

    config = service.PagedCoreConfig(max_active_sequences=1, max_pending_requests=2)
    model = Mock()
    original_prefill = service.PagedTokenModel.prefill
    original_decode = service.PagedTokenModel.decode
    entered, resume, block, fault = Event(), Event(), Event(), Event()

    def prefill(real_model, request, allocator):
        if block.is_set():
            block.clear()
            entered.set()
            if not resume.wait(30):
                raise TimeoutError("Soak workload failed to release prefill")
        if real_model is None:
            kv = torch.zeros((22, 1, 4, 64), dtype=torch.float16)
            allocator.append(request.request_id, kv, kv)
            token = 3
        else:
            token = original_prefill(real_model, request, allocator)
        return token

    def decode(real_model, requests, tokens, allocator):
        choices = (
            (3,) * len(requests)
            if real_model is None
            else original_decode(real_model, requests, tokens, allocator)
        )
        if fault.is_set():
            fault.clear()
            # An invalid result is handled per request. A CUDA exception stops the worker.
            return ()
        return choices

    if cuda:
        monkeypatch.setattr(service.PagedTokenModel, "prefill", prefill)
        monkeypatch.setattr(service.PagedTokenModel, "decode", decode)
    else:
        model.prefill.side_effect = lambda request, allocator: prefill(None, request, allocator)
        model.decode.side_effect = lambda batch, tokens, pool: decode(None, batch, tokens, pool)

    rss = Path("/proc/self/statm")
    app = service.create_app(config)
    with (tmp_path / "soak.jsonl").open("w", encoding="utf-8") as report:

        def record(phase, cycle, **fields):
            row = {"phase": phase, "cycle": cycle, "monotonic_ns": monotonic_ns(), **fields}
            if rss.exists():
                row["rss_bytes"] = int(rss.read_text().split()[1]) * PAGESIZE
            if cuda:
                stats = torch.cuda.memory_stats(0)
                free, total = torch.cuda.mem_get_info(0)
                row.update(
                    device_free_bytes=free,
                    device_total_bytes=total,
                    allocated_bytes=stats["allocated_bytes.all.current"],
                    reserved_bytes=stats["reserved_bytes.all.current"],
                    peak_allocated_bytes=stats["allocated_bytes.all.peak"],
                    peak_reserved_bytes=stats["reserved_bytes.all.peak"],
                    allocation_retries=stats["num_alloc_retries"],
                    ooms=stats["num_ooms"],
                )
            report.write(json.dumps(row) + "\n")
            report.flush()

        async def sample_load(cycle):
            while True:
                record("load", cycle)
                await asyncio.sleep(0.25)

        print(f"Soak samples: {report.name}")
        runtime_context = nullcontext() if cuda else fake_runtime(model, pool_blocks=8)
        math_context = reference_math() if cuda else nullcontext()
        with runtime_context as fake, math_context:
            if fake is not None:
                fake[1].return_value = streaming_tokenizer
                streaming_tokenizer.backend_tokenizer.pre_tokenizer = Whitespace()
            record("baseline", 0)
            for cycle in range(3):
                async with (
                    app.router.lifespan_context(app),
                    AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
                ):
                    runtime = app.state.runtime
                    assert (await client.get("/readyz")).status_code == 200
                    initial_rejections = (await client.get("/metrics")).json()["rejected_requests"]
                    record("ready", cycle)
                    sampler = asyncio.create_task(sample_load(cycle))
                    try:
                        waves = 20 if cuda else 2
                        for wave in range(waves):
                            short = {"prompt": "prompt", "max_new_tokens": 2, "ignore_eos": True}
                            long = {
                                "prompt": "prompt " * ((128 if wave % 2 else 512) if cuda else 8),
                                "max_new_tokens": (32 if wave % 2 else 64) if cuda else 8,
                                "ignore_eos": True,
                            }
                            entered.clear()
                            resume.clear()
                            block.set()
                            incoming = asyncio.Queue()
                            incoming.put_nowait(
                                {"type": "http.request", "body": json.dumps(short).encode()}
                            )

                            async def discard(_message):
                                pass

                            async with asyncio.timeout(120), asyncio.TaskGroup() as group:
                                active = group.create_task(client.post("/v1/generate", json=long))
                                try:
                                    assert await asyncio.to_thread(entered.wait, 10)
                                    cancelled = group.create_task(
                                        post_generation(app, incoming.get, discard)
                                    )
                                    # Capacity is published at iteration boundaries.
                                    await wait_for_capacity(client, active=0, pending=1)
                                    queued = group.create_task(
                                        client.post("/v1/generate", json=short)
                                    )
                                    await wait_for_capacity(client, active=0, pending=2)
                                    rejected = await client.post("/v1/generate", json=short)
                                    assert rejected.status_code == 429
                                    assert rejected.json()["error"]["code"] == "pending_queue_full"
                                    incoming.put_nowait({"type": "http.disconnect"})
                                    await cancelled
                                finally:
                                    resume.set()

                            for response, payload in (
                                (active.result(), long),
                                (queued.result(), short),
                            ):
                                frames = parse_sse(response)
                                assert [event for event, _ in frames] == (
                                    ["token"] * payload["max_new_tokens"] + ["done"]
                                )
                            fault.set()
                            async with asyncio.timeout(120):
                                failed = await client.post("/v1/generate", json=short)
                            events = [event for event, _ in parse_sse(failed)]
                            assert events in (["error"], ["token", "error"])
                            assert not fault.is_set()

                            metrics = await wait_for_capacity(client, active=0, pending=0)
                            assert metrics["completed_requests"] == 2 * (wave + 1)
                            assert metrics["cancelled_requests"] == wave + 1
                            assert {
                                "state": "cancelled",
                                "reason": "client_disconnected",
                                "count": wave + 1,
                            } in metrics["outcomes"]
                            assert (await client.get("/readyz")).status_code == 200
                            assert metrics["failed_requests"] == wave + 1
                            assert metrics["rejected_requests"] == initial_rejections + wave + 1
                            for name in (
                                "occupied_blocks",
                                "reserved_blocks",
                                "live_cached_token_slots",
                            ):
                                assert metrics["kv_cache"][name] == 0
                            assert runtime.streams_in_use == runtime.preprocessing_in_use == 0
                            record("drained", cycle, wave=wave, metrics=metrics)
                    finally:
                        sampler.cancel()
                        (sample_result,) = await asyncio.gather(sampler, return_exceptions=True)
                        if not isinstance(sample_result, asyncio.CancelledError):
                            raise sample_result
                assert app.state.runtime is None
                assert not runtime.tokenizer_jobs
                del runtime
                if cuda:
                    torch.cuda.synchronize(0)
                    stats = torch.cuda.memory_stats(0)
                    assert stats["num_alloc_retries"] == stats["num_ooms"] == 0
                record("stopped", cycle)
