"""Content-free JSON records for generation and delivery state changes."""

from __future__ import annotations

import json
import logging
from contextlib import suppress
from time import monotonic_ns
from typing import Literal

from pagedcore.config import LogLevel
from pagedcore.engine_types import ErrorCode, FinishReason, MonotonicTimestamp, RequestId

_LOG = logging.getLogger("pagedcore.lifecycle")
_handler: logging.Handler | None = None


def configure_lifecycle_logging(level: LogLevel) -> None:
    global _handler
    if _handler is not None:
        _LOG.removeHandler(_handler)
        _handler.close()
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    _LOG.addHandler(_handler)
    _LOG.setLevel(level.value)
    _LOG.propagate = False


def log_lifecycle(
    request_id: RequestId,
    *,
    event: Literal["generation_transition", "transport_terminal", "request_rejected"],
    previous_state: str | None,
    state: str,
    started_at: MonotonicTimestamp,
    prompt_tokens: int | None,
    requested_output_tokens: int | None,
    output_tokens: int,
    reason: ErrorCode | FinishReason | None = None,
    finished_at: MonotonicTimestamp | None = None,
) -> None:
    # Only explicitly selected scalar fields reach the sink. Never format request
    # objects, exception messages or tracebacks, which can contain private data.
    with suppress(Exception):
        _LOG.info(
            json.dumps(
                {
                    "event": event,
                    "request_id": request_id,
                    "previous_state": previous_state,
                    "state": state,
                    "duration_ns": (monotonic_ns() if finished_at is None else finished_at)
                    - started_at,
                    "prompt_tokens": prompt_tokens,
                    "requested_output_tokens": requested_output_tokens,
                    "output_tokens": output_tokens,
                    "reason": None if reason is None else reason.value,
                },
                separators=(",", ":"),
            )
        )
