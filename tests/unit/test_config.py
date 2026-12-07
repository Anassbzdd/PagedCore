from dataclasses import FrozenInstanceError
from math import nan

import pytest

from pagedcore.config import (
    MODEL_ID,
    MODEL_REVISION,
    ConfigurationError,
    LogLevel,
    PagedCoreConfig,
    load_config,
)

pytestmark = pytest.mark.unit


def test_load_config_uses_documented_defaults() -> None:
    config = load_config({})

    assert config == PagedCoreConfig(
        model_id=MODEL_ID,
        model_revision=MODEL_REVISION,
        context_limit=2048,
        min_new_tokens=1,
        default_max_new_tokens=128,
        max_new_tokens=256,
        block_tokens=16,
        kv_pool_mib=8192,
        workspace_margin_mib=1536,
        max_pending_requests=64,
        max_active_sequences=32,
        token_queue_size=32,
        bind_address="localhost",
        log_level=LogLevel.INFO,
        max_request_body_bytes=262144,
        max_preprocessing_requests=4,
        stream_write_timeout_seconds=10.0,
        shutdown_timeout_seconds=10.0,
    )


def test_load_config_applies_operational_overrides() -> None:
    config = load_config(
        {
            "PAGEDCORE_KV_POOL_MIB": "7168",
            "PAGEDCORE_WORKSPACE_MARGIN_MIB": "2048",
            "PAGEDCORE_MAX_PENDING_REQUESTS": "12",
            "PAGEDCORE_MAX_ACTIVE_SEQUENCES": "6",
            "PAGEDCORE_TOKEN_QUEUE_SIZE": "8",
            "PAGEDCORE_BIND_ADDRESS": "127.0.0.1",
            "PAGEDCORE_LOG_LEVEL": "debug",
            "PAGEDCORE_MAX_REQUEST_BODY_BYTES": "262144",
            "PAGEDCORE_MAX_PREPROCESSING_REQUESTS": "2",
            "PAGEDCORE_STREAM_WRITE_TIMEOUT_SECONDS": "1.5",
            "PAGEDCORE_SHUTDOWN_TIMEOUT_SECONDS": "2.5",
        }
    )

    assert config.kv_pool_mib == 7168
    assert config.workspace_margin_mib == 2048
    assert config.max_pending_requests == 12
    assert config.max_active_sequences == 6
    assert config.token_queue_size == 8
    assert config.bind_address == "127.0.0.1"
    assert config.log_level is LogLevel.DEBUG
    assert config.max_request_body_bytes == 262144
    assert config.max_preprocessing_requests == 2
    assert config.stream_write_timeout_seconds == 1.5
    assert config.shutdown_timeout_seconds == 2.5


def test_config_is_immutable() -> None:
    config = PagedCoreConfig()

    with pytest.raises(FrozenInstanceError):
        config.kv_pool_mib = 4096


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("PAGEDCORE_KV_POOL_MIB", "0"),
        ("PAGEDCORE_WORKSPACE_MARGIN_MIB", "-1"),
        ("PAGEDCORE_MAX_PENDING_REQUESTS", "0"),
        ("PAGEDCORE_MAX_ACTIVE_SEQUENCES", "0"),
        ("PAGEDCORE_TOKEN_QUEUE_SIZE", "0"),
        ("PAGEDCORE_MAX_PREPROCESSING_REQUESTS", "0"),
    ],
)
def test_load_config_rejects_non_positive_operational_limits(name: str, value: str) -> None:
    with pytest.raises(ConfigurationError):
        load_config({name: value})


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("kv_pool_mib", True),
        ("workspace_margin_mib", 1.5),
        ("max_pending_requests", nan),
        ("max_active_sequences", 2.0),
        ("token_queue_size", False),
        ("context_limit", 2048.0),
        ("max_request_body_bytes", 262144.0),
        ("max_preprocessing_requests", True),
    ],
)
def test_config_rejects_non_integer_numeric_values(name: str, value: object) -> None:
    with pytest.raises(ConfigurationError, match=name):
        PagedCoreConfig(**{name: value})


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("PAGEDCORE_MODEL_ID", "another/model"),
        ("PAGEDCORE_MODEL_REVISION", "main"),
        ("PAGEDCORE_CONTEXT_LIMIT", "4096"),
        ("PAGEDCORE_MIN_NEW_TOKENS", "0"),
        ("PAGEDCORE_DEFAULT_MAX_NEW_TOKENS", "64"),
        ("PAGEDCORE_MAX_NEW_TOKENS", "512"),
        ("PAGEDCORE_BLOCK_TOKENS", "32"),
        ("PAGEDCORE_MAX_REQUEST_BODY_BYTES", "262145"),
    ],
)
def test_load_config_rejects_changes_to_fixed_contract(name: str, value: str) -> None:
    with pytest.raises(ConfigurationError):
        load_config({name: value})


def test_load_config_rejects_non_integer_values() -> None:
    with pytest.raises(ConfigurationError, match="PAGEDCORE_KV_POOL_MIB must be an integer"):
        load_config({"PAGEDCORE_KV_POOL_MIB": "eight-gib"})


@pytest.mark.parametrize(
    "name", ["PAGEDCORE_STREAM_WRITE_TIMEOUT_SECONDS", "PAGEDCORE_SHUTDOWN_TIMEOUT_SECONDS"]
)
@pytest.mark.parametrize("value", ["0", "-1", "NaN", "inf", "ten"])
def test_load_config_rejects_invalid_timeouts(name: str, value: str) -> None:
    with pytest.raises(ConfigurationError):
        load_config({name: value})


@pytest.mark.parametrize("name", ["stream_write_timeout_seconds", "shutdown_timeout_seconds"])
def test_config_rejects_boolean_timeouts(name: str) -> None:
    with pytest.raises(ConfigurationError, match=name):
        PagedCoreConfig(**{name: True})


def test_load_config_rejects_invalid_bind_address() -> None:
    with pytest.raises(ConfigurationError, match="bind_address"):
        load_config({"PAGEDCORE_BIND_ADDRESS": " localhost "})


@pytest.mark.parametrize("bind_address", [None, 127])
def test_config_rejects_non_string_bind_address(bind_address: object) -> None:
    with pytest.raises(ConfigurationError, match="bind_address"):
        PagedCoreConfig(bind_address=bind_address)


def test_load_config_rejects_unknown_log_level() -> None:
    with pytest.raises(ConfigurationError, match="PAGEDCORE_LOG_LEVEL"):
        load_config({"PAGEDCORE_LOG_LEVEL": "verbose"})
