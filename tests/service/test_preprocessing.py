import asyncio
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from threading import Event, current_thread
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import Request
from httpx import ASGITransport, AsyncClient
from starlette.requests import ClientDisconnect

from pagedcore import service
from pagedcore.config import PagedCoreConfig
from pagedcore.engine_types import ErrorCode
from pagedcore.requests import PendingRequests

pytestmark = [pytest.mark.service, pytest.mark.asyncio]


@pytest.fixture
def runtime():
    config = PagedCoreConfig(max_pending_requests=1)
    tokenizer = Mock()
    tokenizer.encode.return_value = [1, 42]
    pending = PendingRequests(config)
    worker = Mock(spec=service.WorkerIteration)
    worker.is_ready = True
    with ThreadPoolExecutor(max_workers=config.max_preprocessing_requests) as executor:
        yield service._Runtime(tokenizer, pending, worker, config, 128, executor)


def incoming(runtime, *chunks, content_type="application/json", content_length=None):
    headers = [(b"content-type", content_type.encode())]
    if content_length is not None:
        headers.append((b"content-length", str(content_length).encode()))
    receive = AsyncMock(
        side_effect=[
            {"type": "http.request", "body": chunk, "more_body": index < len(chunks) - 1}
            for index, chunk in enumerate(chunks)
        ]
    )
    app = service.create_app()
    app.state.runtime = runtime
    return Request({"type": "http", "app": app, "headers": headers}, receive)


async def rejects(request, code):
    with pytest.raises(service.PreprocessingError) as rejected:
        await service.prepare_generation(request)
    assert rejected.value.code is code


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (400, ErrorCode.INVALID_REQUEST),
        (413, ErrorCode.REQUEST_BODY_TOO_LARGE),
        (413, ErrorCode.CONTEXT_LIMIT_EXCEEDED),
        (422, ErrorCode.KV_CAPACITY_EXCEEDED),
        (429, ErrorCode.PREPROCESSING_CAPACITY_EXCEEDED),
        (429, ErrorCode.PENDING_QUEUE_FULL),
        (503, ErrorCode.MODEL_UNAVAILABLE),
    ],
)
async def test_generate_returns_json_rejections_before_streaming(
    runtime, status, code, caplog, monkeypatch
):
    monkeypatch.setattr(logging.getLogger("pagedcore.lifecycle"), "propagate", True)
    caplog.set_level(logging.INFO, logger="pagedcore.lifecycle")
    app = service.create_app()
    app.state.runtime = runtime
    body = b'{"prompt":"private prompt","max_new_tokens":2}'
    pending_before = 0
    if code is ErrorCode.INVALID_REQUEST:
        body = b'{"prompt":"private prompt",'
    elif code is ErrorCode.REQUEST_BODY_TOO_LARGE:
        body = body.ljust(runtime.config.max_request_body_bytes + 1)
    elif code is ErrorCode.CONTEXT_LIMIT_EXCEEDED:
        runtime.tokenizer.encode.return_value = [1] * 2047
        runtime.total_kv_blocks = 1
    elif code is ErrorCode.KV_CAPACITY_EXCEEDED:
        runtime.tokenizer.encode.return_value = [1] * 16
        runtime.total_kv_blocks = 1
    elif code is ErrorCode.PREPROCESSING_CAPACITY_EXCEEDED:
        runtime.preprocessing_in_use = runtime.config.max_preprocessing_requests
        body = b"private malformed JSON"
    elif code is ErrorCode.PENDING_QUEUE_FULL:
        await service.prepare_generation(incoming(runtime, body))
        pending_before = 1
    elif code is ErrorCode.MODEL_UNAVAILABLE:
        runtime.worker.is_ready = False
        runtime.preprocessing_in_use = runtime.config.max_preprocessing_requests

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/v1/generate",
            content=body,
            headers={"content-type": "application/json", "authorization": "Bearer private-secret"},
        )

    assert response.status_code == status
    assert response.headers["content-type"] == "application/json"
    payload = response.json()
    assert set(payload) == {"error"}
    assert payload["error"] == {"code": code.value, "message": payload["error"]["message"]}
    assert isinstance(payload["error"]["message"], str) and payload["error"]["message"]
    assert "private" not in response.text
    assert len(runtime.pending) == pending_before
    assert runtime.streams_in_use == 0
    events = [
        json.loads(record.getMessage())
        for record in caplog.records
        if record.name == "pagedcore.lifecycle"
    ]
    rejected = events[-1]
    assert rejected["event"] == "request_rejected"
    assert rejected["state"] == "rejected"
    assert rejected["reason"] == code.value
    assert len(rejected["request_id"]) == 32
    assert rejected["duration_ns"] >= 0
    assert rejected["output_tokens"] == 0
    assert rejected["prompt_tokens"] is rejected["requested_output_tokens"] is None
    assert "private" not in json.dumps(events)


@pytest.mark.parametrize(
    "body",
    [
        b"[]",
        b"{",
        b"{}",
        b'{"prompt":""}',
        b'{"prompt":null}',
        b'{"prompt":"x","unknown":1}',
        b'{"prompt":"x","prompt":"y"}',
        b'{"prompt":"x","max_new_tokens":null}',
        b'{"prompt":"x","max_new_tokens":true}',
        b'{"prompt":"x","max_new_tokens":1.0}',
        b'{"prompt":"x","max_new_tokens":"1"}',
        b'{"prompt":"x","max_new_tokens":0}',
        b'{"prompt":"x","max_new_tokens":257}',
        b'{"prompt":"x","ignore_eos":null}',
        b'{"prompt":"x","ignore_eos":1}',
        b'{"prompt":"\\ud800"}',
        b'{"prompt":"\xff"}',
    ],
)
async def test_strict_json_fields(runtime, body):
    app = service.create_app()
    app.state.runtime = runtime
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/v1/generate", content=body, headers={"content-type": "application/json"}
        )
    assert response.status_code == 400
    assert response.headers["content-type"] == "application/json"
    assert response.json() == {
        "error": {"code": "invalid_request", "message": "Request validation failed."}
    }
    runtime.tokenizer.encode.assert_not_called()
    assert runtime.preprocessing_in_use == len(runtime.pending) == 0


async def test_requires_json_media_type(runtime):
    request = incoming(runtime, b'{"prompt":"x"}', content_type="text/plain")
    await rejects(request, ErrorCode.INVALID_REQUEST)
    runtime.tokenizer.encode.assert_not_called()


@pytest.mark.parametrize("content_length", [None, 1])
async def test_body_cap_counts_bytes_and_stops_reading(runtime, content_length):
    cap = runtime.config.max_request_body_bytes
    request = incoming(runtime, b"x" * cap, b"x", b"unread", content_length=content_length)
    await rejects(request, ErrorCode.REQUEST_BODY_TOO_LARGE)
    assert request.receive.await_count == 2
    runtime.tokenizer.encode.assert_not_called()
    assert runtime.preprocessing_in_use == 0


async def test_raw_ids_and_defaults_at_exact_body_and_context_limits(runtime):
    main_thread = current_thread()
    ids = [1] + [42] * 1919

    def encode(prompt, **options):
        assert current_thread() is not main_thread
        assert prompt == " \t "
        assert options == {"add_special_tokens": True, "truncation": False}
        return ids

    runtime.tokenizer.encode.side_effect = encode
    body = json.dumps({"prompt": " \t "}).encode().ljust(runtime.config.max_request_body_bytes)
    result = await service.prepare_generation(
        incoming(runtime, body, content_type="Application/JSON; charset=utf-8")
    )
    assert result.inputs.prompt_ids == tuple(ids)
    assert result.inputs.max_new_tokens == 128
    assert result.inputs.ignore_eos is False
    assert runtime.pending.peek() is result
    assert runtime.preprocessing_in_use == 0


async def test_context_then_idle_pool_then_atomic_pending_capacity(runtime):
    runtime.total_kv_blocks = 1
    body = b'{"prompt":"x","max_new_tokens":2,"ignore_eos":true}'
    accepted = await service.prepare_generation(incoming(runtime, body))
    assert accepted.inputs.ignore_eos is True

    runtime.tokenizer.encode.return_value = [1] * 2047
    await rejects(incoming(runtime, body), ErrorCode.CONTEXT_LIMIT_EXCEEDED)
    runtime.tokenizer.encode.return_value = [1] * 16
    await rejects(incoming(runtime, body), ErrorCode.KV_CAPACITY_EXCEEDED)
    runtime.tokenizer.encode.return_value = [1] * 15
    await rejects(incoming(runtime, body), ErrorCode.PENDING_QUEUE_FULL)
    assert runtime.pending.peek() is accepted


async def test_unready_request_does_not_read_the_body():
    request = incoming(None, b"invalid")
    await rejects(request, ErrorCode.MODEL_UNAVAILABLE)
    request.receive.assert_not_called()


async def test_admission_can_close_during_tokenization(runtime):
    def encode(*_args, **_kwargs):
        runtime.pending.request_stop()
        return [1]

    runtime.tokenizer.encode.side_effect = encode
    await rejects(incoming(runtime, b'{"prompt":"x"}'), ErrorCode.MODEL_UNAVAILABLE)
    assert runtime.preprocessing_in_use == len(runtime.pending) == 0


async def test_tokenizer_failure_returns_safe_rejection(runtime, caplog, monkeypatch):
    logger = logging.getLogger("pagedcore.lifecycle")
    monkeypatch.setattr(logger, "propagate", True)
    caplog.set_level(logging.INFO, logger=logger.name)
    runtime.tokenizer.encode.side_effect = RuntimeError("private-tokenizer-diagnostic")
    app = service.create_app()
    app.state.runtime = runtime
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/v1/generate",
            json={"prompt": "private-tokenizer-prompt"},
            headers={"authorization": "Bearer private-tokenizer-credential"},
        )
    assert response.status_code == 503
    assert response.json()["error"]["code"] == ErrorCode.MODEL_UNAVAILABLE
    assert "private-tokenizer" not in response.text + caplog.text
    assert runtime.preprocessing_in_use == len(runtime.pending) == 0
    assert not runtime.tokenizer_jobs


async def test_full_ingress_rejects_excess_bodies_without_reading(runtime):
    partial_body = b"x" * runtime.config.max_request_body_bytes
    limit = runtime.config.max_preprocessing_requests
    waiting = [asyncio.Event() for _ in range(limit)]
    disconnect = asyncio.Event()

    async def receive(entered):
        if not entered.is_set():
            entered.set()
            return {"type": "http.request", "body": partial_body, "more_body": True}
        await disconnect.wait()
        return {"type": "http.disconnect"}

    scope = incoming(runtime, b"").scope
    reading = [
        asyncio.create_task(
            service.prepare_generation(Request(scope, lambda entered=entered: receive(entered)))
        )
        for entered in waiting
    ]
    try:
        await asyncio.wait_for(asyncio.gather(*(entered.wait() for entered in waiting)), 5)
        assert runtime.preprocessing_in_use == limit
        overflow = [incoming(runtime, b"unread") for _ in range(32)]
        await asyncio.gather(
            *(rejects(attempt, ErrorCode.PREPROCESSING_CAPACITY_EXCEEDED) for attempt in overflow)
        )
        assert all(attempt.receive.await_count == 0 for attempt in overflow)
        assert not runtime.tokenizer_jobs
    finally:
        disconnect.set()
        outcomes = await asyncio.wait_for(asyncio.gather(*reading, return_exceptions=True), 5)
    assert all(isinstance(outcome, ClientDisconnect) for outcome in outcomes)
    assert runtime.preprocessing_in_use == 0
    runtime.tokenizer.encode.assert_not_called()


async def test_cancelled_tokenization_holds_capacity_until_the_job_exits(runtime):
    loop = asyncio.get_running_loop()
    started = [asyncio.Event() for _ in range(4)]
    resume = [Event() for _ in range(4)]

    def encode(prompt, **_options):
        if prompt == "replacement":
            return [1, 42]
        index = int(prompt)
        loop.call_soon_threadsafe(started[index].set)
        assert resume[index].wait(timeout=10)
        return [1, index]

    def request(prompt):
        return incoming(runtime, json.dumps({"prompt": prompt, "max_new_tokens": 1}).encode())

    runtime.tokenizer.encode.side_effect = encode
    tasks = [asyncio.create_task(service.prepare_generation(request(str(i)))) for i in range(4)]
    try:
        await asyncio.wait_for(asyncio.gather(*(event.wait() for event in started)), 5)
        tasks[0].cancel()
        with pytest.raises(asyncio.CancelledError):
            await tasks[0]

        assert runtime.preprocessing_in_use == 4
        overflow = [request("replacement") for _ in range(32)]
        await asyncio.gather(
            *(rejects(attempt, ErrorCode.PREPROCESSING_CAPACITY_EXCEEDED) for attempt in overflow)
        )
        assert all(attempt.receive.await_count == 0 for attempt in overflow)
        assert len(runtime.tokenizer_jobs) == runtime.preprocessing_in_use == 4
        assert runtime.tokenizer.encode.call_count == 4

        resume[0].set()
        done, _ = await asyncio.wait(
            runtime.tokenizer_jobs, timeout=5, return_when=asyncio.FIRST_COMPLETED
        )
        assert done
        assert runtime.preprocessing_in_use == 3
        assert len(runtime.pending) == 0
        accepted = await service.prepare_generation(request("replacement"))
        assert runtime.pending.peek() is accepted
    finally:
        for task in tasks:
            task.cancel()
        for event in resume:
            event.set()
        await asyncio.gather(*tasks, return_exceptions=True)
        if runtime.tokenizer_jobs:
            await asyncio.wait(runtime.tokenizer_jobs, timeout=5)
