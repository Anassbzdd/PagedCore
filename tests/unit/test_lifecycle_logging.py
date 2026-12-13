import json
import logging
from io import StringIO
from unittest.mock import Mock, patch

import pytest

from pagedcore import lifecycle_logging
from pagedcore.config import LogLevel, PagedCoreConfig
from pagedcore.engine_types import (
    EngineError,
    ErrorCode,
    FinishReason,
    MonotonicTimestamp,
    RequestId,
    TransportStatus,
)
from pagedcore.requests import ActiveRequests, GenerationRequest, PendingRequests, RequestInput

pytestmark = pytest.mark.unit


@pytest.fixture
def lifecycle_records(caplog, monkeypatch):
    logger = lifecycle_logging._LOG
    monkeypatch.setattr(logger, "propagate", True)
    caplog.set_level(logging.INFO, logger=logger.name)
    return caplog


def records(caplog):
    return [
        json.loads(record.getMessage())
        for record in caplog.records
        if record.name == "pagedcore.lifecycle"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("result", "state", "reason"),
    [
        (FinishReason.LENGTH, "completed", "length"),
        (FinishReason.EOS, "completed", "eos"),
        (ErrorCode.CLIENT_DISCONNECTED, "cancelled", "client_disconnected"),
        (ErrorCode.SLOW_CONSUMER, "cancelled", "slow_consumer"),
        (ErrorCode.SERVER_SHUTDOWN, "cancelled", "server_shutdown"),
        (
            EngineError(ErrorCode.WORKER_FAILURE, "secret model-cache path"),
            "failed",
            "worker_failure",
        ),
    ],
)
async def test_request_logs_ordered_content_free_transitions(
    lifecycle_records, result, state, reason
):
    config = PagedCoreConfig()
    with (
        patch("pagedcore.requests.monotonic_ns", return_value=100),
        patch("pagedcore.lifecycle_logging.monotonic_ns", return_value=100),
    ):
        request = GenerationRequest(
            RequestInput(RequestId("server-id"), MonotonicTimestamp(10), (987654,), 2, False),
            config,
        )
        assert PendingRequests(config).try_enqueue(request)
        assert ActiveRequests(config).add(request)
        assert request.start_prefill()
        assert request.publish_token(876543)
        request.start_decode()
        terminal = request.finish(result)
        assert request.finish(FinishReason.EOS) is terminal
        request.finish_transport(TransportStatus.CLOSED, None)
        request.finish_transport(TransportStatus.DISCONNECTED, None)

    events = records(lifecycle_records)
    assert [event["state"] for event in events] == [
        "validated",
        "pending",
        "admitted",
        "prefilling",
        "decoding",
        state,
        "closed",
    ]
    assert [event["previous_state"] for event in events[1:-1]] == [
        "validated",
        "pending",
        "admitted",
        "prefilling",
        "decoding",
    ]
    assert all(event["request_id"] == "server-id" for event in events)
    assert all(event["duration_ns"] == 90 for event in events)
    assert all(event["prompt_tokens"] == 1 for event in events)
    assert all(event["requested_output_tokens"] == 2 for event in events)
    assert events[-2]["output_tokens"] == 1
    assert events[-2]["reason"] == reason
    assert events[-1]["event"] == "transport_terminal"
    assert all(event["event"] == "generation_transition" for event in events[:-1])
    assert "987654" not in lifecycle_records.text
    assert "876543" not in lifecycle_records.text
    assert "secret" not in lifecycle_records.text


@pytest.mark.asyncio
async def test_delivery_failure_does_not_rewrite_generation_log(lifecycle_records):
    config = PagedCoreConfig()
    request = GenerationRequest(
        RequestInput(RequestId("delivery"), MonotonicTimestamp(0), (1,), 1, False), config
    )
    assert PendingRequests(config).try_enqueue(request)
    assert ActiveRequests(config).add(request)
    assert request.start_prefill()
    request.finish(FinishReason.EOS)
    request.finish_transport(
        TransportStatus.FAILED,
        EngineError(ErrorCode.SLOW_CONSUMER, "private generated text"),
        cancel_reason=ErrorCode.SLOW_CONSUMER,
    )
    events = records(lifecycle_records)
    assert events[-2]["state"] == "completed"
    assert events[-2]["reason"] == "eos"
    assert events[-2]["output_tokens"] == 0
    assert events[-1]["state"] == "failed"
    assert events[-1]["reason"] == "slow_consumer"
    assert "private" not in lifecycle_records.text


@pytest.mark.asyncio
async def test_broken_logging_sink_cannot_interrupt_terminal_resolution(monkeypatch):
    monkeypatch.setattr(lifecycle_logging._LOG, "info", Mock(side_effect=OSError("sink failed")))
    config = PagedCoreConfig()
    request = GenerationRequest(
        RequestInput(RequestId("broken-sink"), MonotonicTimestamp(0), (1,), 1, False), config
    )
    assert PendingRequests(config).try_enqueue(request)
    request.finish(ErrorCode.SERVER_SHUTDOWN)
    assert (await request.wait_terminal()).reason is ErrorCode.SERVER_SHUTDOWN


def test_logging_configuration_emits_json_once_and_honors_level(monkeypatch):
    logger = logging.getLogger("test-isolated-lifecycle")
    monkeypatch.setattr(lifecycle_logging, "_LOG", logger)
    monkeypatch.setattr(lifecycle_logging, "_handler", None)
    stream = StringIO()
    with patch("sys.stderr", stream):
        lifecycle_logging.configure_lifecycle_logging(LogLevel.INFO)
        lifecycle_logging.configure_lifecycle_logging(LogLevel.INFO)
        fields = dict(
            event="request_rejected",
            previous_state="received",
            state="rejected",
            started_at=MonotonicTimestamp(0),
            finished_at=MonotonicTimestamp(20),
            prompt_tokens=None,
            requested_output_tokens=None,
            output_tokens=0,
            reason=ErrorCode.INVALID_REQUEST,
        )
        lifecycle_logging.log_lifecycle(RequestId("server-id"), **fields)
        lifecycle_logging.configure_lifecycle_logging(LogLevel.WARNING)
        lifecycle_logging.log_lifecycle(RequestId("filtered-id"), **fields)
    lines = stream.getvalue().splitlines()
    assert len(lines) == 1
    expected = {
        key: value for key, value in fields.items() if key not in {"started_at", "finished_at"}
    }
    assert json.loads(lines[0]) == {
        "request_id": "server-id",
        **expected,
        "duration_ns": 20,
        "reason": "invalid_request",
    }
    assert len(logger.handlers) == 1
    assert not logger.propagate
