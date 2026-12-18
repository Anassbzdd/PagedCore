"""Shared HTTP dispatch and observation for the benchmark backends."""

import asyncio
import json
import re
from collections.abc import AsyncIterable, AsyncIterator, Callable, Sequence
from dataclasses import dataclass, field
from math import isfinite
from typing import Literal, Protocol

import httpx

_SSE_LINE_END = re.compile(r"\r\n?|\n")


@dataclass(frozen=True, slots=True)
class ScheduledRequest:
    request_id: int
    scheduled_at: float
    prompt: str = field(repr=False)
    prompt_tokens: int
    max_new_tokens: int

    def __post_init__(self) -> None:
        if not isfinite(self.scheduled_at):
            raise ValueError("Scheduled arrival must be finite")
        if (
            not self.prompt
            or not 1 <= self.max_new_tokens <= 256
            or not (1 <= self.prompt_tokens <= 2048 - self.max_new_tokens)
        ):
            raise ValueError("Invalid benchmark prompt or token budget")
        try:
            self.prompt.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError("Prompt must encode as UTF-8") from None


@dataclass(frozen=True, slots=True)
class RequestResult:
    request_id: int
    scheduled_at: float
    dispatched_at: float | None
    deadline_at: float | None
    output_event_times: tuple[float, ...]
    terminal_at: float
    expected_prompt_tokens: int
    observed_prompt_tokens: int | None
    requested_output_tokens: int
    observed_output_tokens: int | None
    outcome: Literal["completed", "rejected", "failed"]
    reason: str | None
    http_status: int | None


class StreamFailure(Exception):
    """A failure with a content-free reason suitable for the result record."""


@dataclass(frozen=True, slots=True)
class Frame:
    event: str
    data: str = field(repr=False)

    def json_object(self) -> dict[str, object]:
        try:
            value = json.loads(self.data)
        except (ValueError, RecursionError):
            raise StreamFailure("invalid_stream") from None
        if not isinstance(value, dict):
            raise StreamFailure("invalid_stream")
        return value


@dataclass(frozen=True, slots=True)
class Observation:
    has_output: bool = False
    output_tokens: int | None = None
    prompt_tokens: int | None = None
    finish_reason: str | None = None


class Adapter(Protocol):
    path: str

    def payload(self, request: ScheduledRequest) -> dict[str, object]: ...

    def observations(self, frames: AsyncIterable[Frame]) -> AsyncIterator[Observation]: ...


async def _frames(response: httpx.Response) -> AsyncIterator[Frame]:
    response.encoding = "utf-8-sig"
    event = "message"
    data: list[str] = []
    tail = ""
    trailing_cr = False
    async for chunk in response.aiter_text():
        if trailing_cr:
            chunk = chunk.removeprefix("\n")
        trailing_cr = chunk.endswith("\r")
        # HTTPX's line iterator also splits Unicode separators inside JSON strings.
        lines = _SSE_LINE_END.split(tail + chunk)
        tail = lines.pop()
        for line in lines:
            if not line:
                if data:
                    yield Frame(event, "\n".join(data))
                event = "message"
                data.clear()
                continue
            name, _, value = line.partition(":")
            value = value.removeprefix(" ")
            if name == "event":
                event = value or "message"
            elif name == "data":
                data.append(value)


async def _dispatch(
    http: httpx.AsyncClient,
    adapter: Adapter,
    request: ScheduledRequest,
    timeout_seconds: float,
    on_result: Callable[[RequestResult], None] | None,
) -> RequestResult:
    clock = asyncio.get_running_loop().time
    dispatched_at = deadline_at = None
    output_times: list[float] = []
    output_tokens: int | None = None
    prompt_tokens: int | None = None
    status: int | None = None
    outcome: Literal["completed", "rejected", "failed"] = "failed"
    reason: str | None = "incomplete_stream"
    try:
        while (delay := request.scheduled_at - clock()) > 0:
            await asyncio.sleep(delay)
        payload = adapter.payload(request)
        dispatched_at = clock()
        deadline_at = dispatched_at + timeout_seconds
        async with (
            asyncio.timeout_at(deadline_at),
            http.stream(
                "POST", adapter.path, json=payload, headers={"Accept": "text/event-stream"}
            ) as response,
        ):
            status = response.status_code
            if not response.is_success:
                terminal_at = clock()
                outcome = "rejected" if response.is_client_error or status == 503 else "failed"
                reason = "http_status"
            else:
                content_type = response.headers.get("content-type", "").partition(";")[0]
                if content_type.strip().lower() != "text/event-stream":
                    raise StreamFailure("invalid_content_type")
                async for observation in adapter.observations(_frames(response)):
                    received_at = clock()
                    if observation.has_output:
                        output_times.append(received_at)
                    if observation.prompt_tokens is not None:
                        prompt_tokens = observation.prompt_tokens
                        if prompt_tokens != request.prompt_tokens:
                            raise StreamFailure("prompt_count_mismatch")
                    count = observation.output_tokens
                    if count is not None:
                        if not (output_tokens or 0) <= count <= request.max_new_tokens:
                            raise StreamFailure("output_count_mismatch")
                        output_tokens = count
                    if observation.finish_reason is not None:
                        if observation.finish_reason != "length":
                            raise StreamFailure("unexpected_finish_reason")
                        if output_tokens != request.max_new_tokens:
                            raise StreamFailure("output_count_mismatch")
                        terminal_at = received_at
                        outcome, reason = "completed", None
                        break
                else:
                    terminal_at = clock()
    except asyncio.CancelledError:
        terminal_at = clock()
        outcome, reason = "failed", "cancelled"
    except TimeoutError:
        terminal_at = clock()
        outcome, reason = "failed", "timeout"
    except StreamFailure as error:
        terminal_at = clock()
        outcome, reason = "failed", str(error)
    except (httpx.RequestError, OSError):
        terminal_at = clock()
        outcome, reason = "failed", "transport_error"

    except Exception:
        terminal_at = clock()
        outcome, reason = "failed", "client_error"

    result = RequestResult(
        request.request_id,
        request.scheduled_at,
        dispatched_at,
        deadline_at,
        tuple(output_times),
        terminal_at,
        request.prompt_tokens,
        prompt_tokens,
        request.max_new_tokens,
        output_tokens,
        outcome,
        reason,
        status,
    )
    if on_result is not None:
        on_result(result)
    return result


async def run_requests(
    base_url: str,
    adapter: Adapter,
    requests: Sequence[ScheduledRequest],
    *,
    timeout_seconds: float,
    transport: httpx.AsyncBaseTransport | None = None,
    on_result: Callable[[RequestResult], None] | None = None,
) -> list[RequestResult]:
    """Dispatch at absolute event-loop times and return results in input order."""
    if not isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("Request deadline must be finite and positive")
    if len({request.request_id for request in requests}) != len(requests):
        raise ValueError("Scheduled request IDs must be unique")
    tasks: list[asyncio.Task[RequestResult]] = []
    try:
        async with (
            httpx.AsyncClient(
                base_url=base_url,
                limits=httpx.Limits(max_connections=None),
                timeout=None,
                trust_env=False,
                transport=transport,
            ) as http,
            asyncio.TaskGroup() as group,
        ):
            for request in requests:
                tasks.append(
                    group.create_task(_dispatch(http, adapter, request, timeout_seconds, on_result))
                )
    finally:
        if on_result is not None:
            stopped_at = asyncio.get_running_loop().time()
            for request, task in zip(requests, tasks, strict=False):
                # A task cancelled before its coroutine starts cannot record itself.
                if task.cancelled():
                    on_result(
                        RequestResult(
                            request.request_id,
                            request.scheduled_at,
                            None,
                            None,
                            (),
                            stopped_at,
                            request.prompt_tokens,
                            None,
                            request.max_new_tokens,
                            None,
                            "failed",
                            "cancelled",
                            None,
                        )
                    )
    return [task.result() for task in tasks]
