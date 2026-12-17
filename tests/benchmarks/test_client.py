import asyncio
import json
from collections.abc import AsyncIterator
from dataclasses import asdict

import httpx
import pytest
from benchmarks.adapters.pagedcore import PagedCoreAdapter
from benchmarks.adapters.vllm import VLLMAdapter
from benchmarks.client import Adapter, RequestResult, ScheduledRequest, run_requests

pytestmark = [pytest.mark.benchmark, pytest.mark.asyncio]

PROMPT = "  raw prompt\n"
DELTA = "private\u2028output"
SSE = {"content-type": "text/event-stream"}


def _paged(event: str, **data: object) -> bytes:
    payload = json.dumps({"request_id": "private-server-id", **data}, ensure_ascii=False)
    return f"event: {event}\r\ndata: {payload}\r\n\r\n".encode()


def _vllm(*choices: dict[str, object], count: int | None = None) -> bytes:
    data: dict[str, object] = {"choices": choices}
    if count is not None:
        data["usage"] = {"prompt_tokens": 4, "completion_tokens": count}
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n".encode()


class _Stream(httpx.AsyncByteStream):
    def __init__(self, content: bytes, *, stall: bool = False) -> None:
        self.content = content
        self.stall = stall
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        # Deliberately split CRLF, SSE boundaries and multibyte text.
        for byte in self.content:
            yield bytes([byte])
        if self.stall:
            await asyncio.Future[None]()

    async def aclose(self) -> None:
        self.closed = True


async def _run(
    adapter: Adapter, handler: httpx.MockTransport, *, timeout_seconds: float = 5
) -> RequestResult:
    [result] = await run_requests(
        "http://localhost",
        adapter,
        [ScheduledRequest(0, asyncio.get_running_loop().time(), PROMPT, 4, 2)],
        timeout_seconds=timeout_seconds,
        transport=handler,
    )
    return result


async def test_pagedcore_uses_token_indices_and_times_the_final_text_flush() -> None:
    stream = _Stream(
        _paged("token", index=0, token_id=314159, text_delta="")
        + _paged("token", index=1, token_id=6, text_delta=DELTA)
        + _paged("done", output_tokens=2, finish_reason="length", text_delta=" last")
    )

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/generate"
        assert json.loads(request.content) == {
            "prompt": PROMPT,
            "ignore_eos": True,
            "max_new_tokens": 2,
        }
        return httpx.Response(200, headers=SSE, stream=stream)

    result = await _run(PagedCoreAdapter(), httpx.MockTransport(handle))

    assert result.outcome == "completed"
    assert result.observed_output_tokens == 2
    assert result.expected_prompt_tokens == 4
    assert result.observed_prompt_tokens is None
    first, last = result.output_event_times
    assert result.scheduled_at <= result.dispatched_at <= first <= last == result.terminal_at
    record = repr(asdict(result))
    assert all(secret not in record for secret in (DELTA, PROMPT, "private-server-id", "314159"))
    assert stream.closed


async def test_vllm_uses_usage_and_times_a_chunk_once() -> None:
    stream = _Stream(
        _vllm({"index": 0, "text": DELTA, "finish_reason": "length"}, count=2)
        + _vllm(count=2)
        + b"data: [DONE]\n\n"
    )

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/completions"
        assert json.loads(request.content) == {
            "model": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            "prompt": PROMPT,
            "add_special_tokens": True,
            "temperature": 0,
            "ignore_eos": True,
            "max_tokens": 2,
            "stream": True,
            "stream_options": {"include_usage": True, "continuous_usage_stats": True},
        }
        return httpx.Response(200, headers=SSE, stream=stream)

    result = await _run(VLLMAdapter(), httpx.MockTransport(handle))

    assert result.outcome == "completed"
    assert result.observed_prompt_tokens == 4
    assert result.observed_output_tokens == 2
    [output] = result.output_event_times
    assert result.dispatched_at <= output <= result.terminal_at
    assert stream.closed


@pytest.mark.parametrize(
    ("adapter", "content", "reason"),
    [
        (
            PagedCoreAdapter(),
            _paged("token", index=1, text_delta=""),
            "invalid_token_index",
        ),
        (
            PagedCoreAdapter(),
            _paged("done", output_tokens=2, finish_reason="length", text_delta=""),
            "output_count_mismatch",
        ),
        (
            VLLMAdapter(),
            _vllm({"index": 0, "text": "", "finish_reason": "length"}, count=2)
            + b"data: [DONE]\n\n",
            "missing_usage",
        ),
        (
            VLLMAdapter(),
            _vllm({"index": 0, "text": "", "finish_reason": "length"}, count=2)
            + _vllm(count=1)
            + b"data: [DONE]\n\n",
            "output_count_mismatch",
        ),
        (
            VLLMAdapter(),
            _vllm({"index": 0, "text": "", "finish_reason": "length"}, count=2) + _vllm(count=2),
            "incomplete_stream",
        ),
        (
            VLLMAdapter(),
            _vllm({"index": 0, "text": "", "finish_reason": "stop"}, count=2)
            + _vllm(count=2)
            + b"data: [DONE]\n\n",
            "unexpected_finish_reason",
        ),
        (
            PagedCoreAdapter(),
            _paged("error", error={"message": DELTA}),
            "server_stream_error",
        ),
    ],
)
async def test_invalid_streams_are_accounted_for(
    adapter: Adapter, content: bytes, reason: str
) -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, headers=SSE, content=content)
    )
    result = await _run(adapter, transport)
    assert (result.outcome, result.reason) == ("failed", reason)
    assert DELTA not in repr(result)


async def test_total_deadline_closes_stream_and_preserves_partial_counts() -> None:
    stream = _Stream(_vllm({"index": 0, "text": ""}, count=1), stall=True)
    result = await _run(
        VLLMAdapter(),
        httpx.MockTransport(lambda request: httpx.Response(200, headers=SSE, stream=stream)),
        timeout_seconds=0.1,
    )

    assert (result.outcome, result.reason) == ("failed", "timeout")
    assert result.observed_output_tokens == 1
    assert result.output_event_times == ()
    assert stream.closed


async def test_later_arrival_dispatches_while_first_request_is_in_flight() -> None:
    second_dispatched = asyncio.Event()

    async def handle(request: httpx.Request) -> httpx.Response:
        if json.loads(request.content)["prompt"] == "first":
            await second_dispatched.wait()
            raise httpx.ReadError(DELTA)
        second_dispatched.set()
        return httpx.Response(429, text=DELTA)

    scheduled_at = asyncio.get_running_loop().time()
    first, second = await run_requests(
        "http://localhost",
        PagedCoreAdapter(),
        [
            ScheduledRequest(0, scheduled_at, "first", 4, 2),
            ScheduledRequest(1, scheduled_at + 0.01, "second", 4, 2),
        ],
        timeout_seconds=5,
        transport=httpx.MockTransport(handle),
    )

    assert first.dispatched_at <= second.dispatched_at <= first.terminal_at
    assert second.scheduled_at <= second.dispatched_at
    assert (first.outcome, first.reason) == ("failed", "transport_error")
    assert (second.outcome, second.reason, second.http_status) == ("rejected", "http_status", 429)
    assert DELTA not in repr((first, second))
