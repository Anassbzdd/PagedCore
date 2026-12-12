from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from ipaddress import IPv6Address
from math import isfinite

MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
MODEL_REVISION = "af8e934848d8dd00074cc2cd8a40a9b05c3b011e"


class ConfigurationError(ValueError):
    pass


class LogLevel(StrEnum):
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


@dataclass(frozen=True, slots=True)
class PagedCoreConfig:
    model_id: str = MODEL_ID
    model_revision: str = MODEL_REVISION
    context_limit: int = 2048
    min_new_tokens: int = 1
    default_max_new_tokens: int = 128
    max_new_tokens: int = 256
    block_tokens: int = 16
    kv_pool_mib: int = 8192
    workspace_margin_mib: int = 1536
    max_pending_requests: int = 64
    max_active_sequences: int = 32
    token_queue_size: int = 32
    bind_address: str = "localhost"
    log_level: LogLevel = LogLevel.INFO
    max_request_body_bytes: int = 262144
    max_preprocessing_requests: int = 4
    stream_write_timeout_seconds: float = 10.0
    shutdown_timeout_seconds: float = 10.0

    def __post_init__(self) -> None:
        integer_values = (
            ("context_limit", self.context_limit),
            ("min_new_tokens", self.min_new_tokens),
            ("default_max_new_tokens", self.default_max_new_tokens),
            ("max_new_tokens", self.max_new_tokens),
            ("block_tokens", self.block_tokens),
            ("kv_pool_mib", self.kv_pool_mib),
            ("workspace_margin_mib", self.workspace_margin_mib),
            ("max_pending_requests", self.max_pending_requests),
            ("max_active_sequences", self.max_active_sequences),
            ("token_queue_size", self.token_queue_size),
            ("max_request_body_bytes", self.max_request_body_bytes),
            ("max_preprocessing_requests", self.max_preprocessing_requests),
        )
        for name, integer_value in integer_values:
            if not isinstance(integer_value, int) or isinstance(integer_value, bool):
                raise ConfigurationError(f"{name} must be an integer")

        fixed_values = (
            ("model_id", self.model_id, MODEL_ID),
            ("model_revision", self.model_revision, MODEL_REVISION),
            ("context_limit", self.context_limit, 2048),
            ("min_new_tokens", self.min_new_tokens, 1),
            ("default_max_new_tokens", self.default_max_new_tokens, 128),
            ("max_new_tokens", self.max_new_tokens, 256),
            ("block_tokens", self.block_tokens, 16),
            ("max_request_body_bytes", self.max_request_body_bytes, 262144),
        )
        for name, fixed_value, expected in fixed_values:
            if fixed_value != expected:
                raise ConfigurationError(f"{name} is fixed at {expected!r}")

        positive_values = (
            ("kv_pool_mib", self.kv_pool_mib),
            ("workspace_margin_mib", self.workspace_margin_mib),
            ("max_pending_requests", self.max_pending_requests),
            ("max_active_sequences", self.max_active_sequences),
            ("token_queue_size", self.token_queue_size),
            ("max_preprocessing_requests", self.max_preprocessing_requests),
        )
        for name, positive_value in positive_values:
            if positive_value <= 0:
                raise ConfigurationError(f"{name} must be greater than zero")

        for name, timeout in (
            ("stream_write_timeout_seconds", self.stream_write_timeout_seconds),
            ("shutdown_timeout_seconds", self.shutdown_timeout_seconds),
        ):
            if isinstance(timeout, bool) or not isinstance(timeout, int | float):
                raise ConfigurationError(f"{name} must be a finite positive number")
            try:
                valid_timeout = timeout > 0 and isfinite(timeout)
            except OverflowError:
                valid_timeout = False
            if not valid_timeout:
                raise ConfigurationError(f"{name} must be a finite positive number")

        if not isinstance(self.bind_address, str):
            raise ConfigurationError("bind_address must be a string")
        if ":" in self.bind_address:
            try:
                IPv6Address(self.bind_address)
            except ValueError as error:
                raise ConfigurationError("bind_address must be a hostname or IP address") from error
            if "%" in self.bind_address:
                raise ConfigurationError("bind_address must be an unscoped IPv6 address")
        elif len(self.bind_address.rstrip(".")) > 253 or not re.fullmatch(
            r"[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?"
            r"(?:\.[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?)*\.?",
            self.bind_address,
        ):
            raise ConfigurationError("bind_address must be a hostname or IP address")
        if not isinstance(self.log_level, LogLevel):
            raise ConfigurationError("log_level must be a supported LogLevel")


def _read_int(environment: Mapping[str, str], name: str, default: int) -> int:
    raw_value = environment.get(name)
    if raw_value is None:
        return default
    try:
        return int(raw_value)
    except ValueError as error:
        raise ConfigurationError(f"{name} must be an integer") from error


def _read_log_level(environment: Mapping[str, str]) -> LogLevel:
    raw_value = environment.get("PAGEDCORE_LOG_LEVEL", LogLevel.INFO.value)
    try:
        return LogLevel(raw_value.upper())
    except ValueError as error:
        choices = ", ".join(level.value for level in LogLevel)
        raise ConfigurationError(f"PAGEDCORE_LOG_LEVEL must be one of: {choices}") from error


def _read_float(environment: Mapping[str, str], name: str, default: float) -> float:
    raw_value = environment.get(name)
    if raw_value is None:
        return default
    try:
        return float(raw_value)
    except ValueError as error:
        raise ConfigurationError(f"{name} must be a number") from error


def load_config(environment: Mapping[str, str] | None = None) -> PagedCoreConfig:
    source = os.environ if environment is None else environment
    return PagedCoreConfig(
        model_id=source.get("PAGEDCORE_MODEL_ID", MODEL_ID),
        model_revision=source.get("PAGEDCORE_MODEL_REVISION", MODEL_REVISION),
        context_limit=_read_int(source, "PAGEDCORE_CONTEXT_LIMIT", 2048),
        min_new_tokens=_read_int(source, "PAGEDCORE_MIN_NEW_TOKENS", 1),
        default_max_new_tokens=_read_int(source, "PAGEDCORE_DEFAULT_MAX_NEW_TOKENS", 128),
        max_new_tokens=_read_int(source, "PAGEDCORE_MAX_NEW_TOKENS", 256),
        block_tokens=_read_int(source, "PAGEDCORE_BLOCK_TOKENS", 16),
        kv_pool_mib=_read_int(source, "PAGEDCORE_KV_POOL_MIB", 8192),
        workspace_margin_mib=_read_int(source, "PAGEDCORE_WORKSPACE_MARGIN_MIB", 1536),
        max_pending_requests=_read_int(source, "PAGEDCORE_MAX_PENDING_REQUESTS", 64),
        max_active_sequences=_read_int(source, "PAGEDCORE_MAX_ACTIVE_SEQUENCES", 32),
        token_queue_size=_read_int(source, "PAGEDCORE_TOKEN_QUEUE_SIZE", 32),
        bind_address=source.get("PAGEDCORE_BIND_ADDRESS", "localhost"),
        log_level=_read_log_level(source),
        max_request_body_bytes=_read_int(source, "PAGEDCORE_MAX_REQUEST_BODY_BYTES", 262144),
        max_preprocessing_requests=_read_int(source, "PAGEDCORE_MAX_PREPROCESSING_REQUESTS", 4),
        stream_write_timeout_seconds=_read_float(
            source, "PAGEDCORE_STREAM_WRITE_TIMEOUT_SECONDS", 10.0
        ),
        shutdown_timeout_seconds=_read_float(source, "PAGEDCORE_SHUTDOWN_TIMEOUT_SECONDS", 10.0),
    )
