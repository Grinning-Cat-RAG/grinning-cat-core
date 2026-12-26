"""Ingestion batch size settings and shared batching getters."""
import inspect

import pytest

from cat.env import get_supported_env_variables
from cat.env_check import validate_env
from cat.rabbit_hole.batching import (
    DEFAULT_EMBED_BATCH_SIZE,
    DEFAULT_POINT_BATCH_SIZE,
    embed_batch_size,
    point_batch_size,
)


def test_existing_ingestion_env_defaults_are_unchanged():
    supported = get_supported_env_variables()
    assert supported["CAT_INGESTION_MAX_CONCURRENCY"] == "2"
    assert supported["CAT_INGESTION_WORKERS"] == "2"
    assert supported["CAT_INGESTION_NICENESS"] == "5"
    assert supported["CAT_INGESTION_HEARTBEAT_SECONDS"] == "30"
    assert supported["CAT_INGESTION_DELETE_QUIESCE_SECONDS"] == "180"
    assert supported["CAT_INGESTION_DELETE_POLL_SECONDS"] == "5"
    assert supported["CAT_INGESTION_LOCK_TIMEOUT_SECONDS"] == "300"
    assert supported["CAT_INGESTION_NOT_READY_MAX_SECONDS"] == "3600"
    assert supported["CAT_INGESTION_RESUME_INTERVAL_SECONDS"] == "60"
    assert supported["CAT_INGESTION_SPLIT_OVERSIZED"] == "false"
    assert supported["CAT_INGESTION_SPLIT_MAX_TOKENS"] == "512"


def test_new_batch_env_defaults_are_registered():
    supported = get_supported_env_variables()
    assert supported["CAT_INGESTION_EMBED_BATCH_SIZE"] == "64"
    assert supported["CAT_INGESTION_POINT_BATCH_SIZE"] == "256"


def test_batch_default_constants():
    assert DEFAULT_EMBED_BATCH_SIZE == 64
    assert DEFAULT_POINT_BATCH_SIZE == 256


def test_getters_take_no_arguments():
    assert list(inspect.signature(embed_batch_size).parameters) == []
    assert list(inspect.signature(point_batch_size).parameters) == []


def _set_env(monkeypatch, name, value):
    if value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, str(value))


GETTERS = [
    (embed_batch_size, "CAT_INGESTION_EMBED_BATCH_SIZE", DEFAULT_EMBED_BATCH_SIZE),
    (point_batch_size, "CAT_INGESTION_POINT_BATCH_SIZE", DEFAULT_POINT_BATCH_SIZE),
]


@pytest.mark.parametrize("getter, env_name, default", GETTERS)
def test_getter_returns_default_when_env_unset(monkeypatch, getter, env_name, default):
    _set_env(monkeypatch, env_name, None)
    assert getter() == default


@pytest.mark.parametrize("getter, env_name, default", GETTERS)
def test_getter_uses_positive_override(monkeypatch, getter, env_name, default):
    _set_env(monkeypatch, env_name, 7)
    assert getter() == 7


@pytest.mark.parametrize("getter, env_name, default", GETTERS)
@pytest.mark.parametrize("value", [0, -1])
def test_getter_falls_back_to_default_for_non_positive(monkeypatch, getter, env_name, default, value):
    _set_env(monkeypatch, env_name, value)
    assert getter() == default


def test_getters_read_env_at_call_time(monkeypatch):
    _set_env(monkeypatch, "CAT_INGESTION_EMBED_BATCH_SIZE", 7)
    _set_env(monkeypatch, "CAT_INGESTION_POINT_BATCH_SIZE", 9)
    assert embed_batch_size() == 7
    assert point_batch_size() == 9

    _set_env(monkeypatch, "CAT_INGESTION_EMBED_BATCH_SIZE", 11)
    _set_env(monkeypatch, "CAT_INGESTION_POINT_BATCH_SIZE", 13)
    assert embed_batch_size() == 11
    assert point_batch_size() == 13


@pytest.mark.parametrize("getter, env_name, default", GETTERS)
def test_getter_raises_on_non_numeric(monkeypatch, getter, env_name, default):
    _set_env(monkeypatch, env_name, "ab")
    with pytest.raises(ValueError):
        getter()


def test_env_check_accepts_positive_batch_sizes(monkeypatch):
    _set_env(monkeypatch, "CAT_INGESTION_EMBED_BATCH_SIZE", 7)
    _set_env(monkeypatch, "CAT_INGESTION_POINT_BATCH_SIZE", 9)
    errors = validate_env().errors
    assert not any("CAT_INGESTION_EMBED_BATCH_SIZE" in error for error in errors)
    assert not any("CAT_INGESTION_POINT_BATCH_SIZE" in error for error in errors)


@pytest.mark.parametrize("bad", ["0", "-1", "ab"])
def test_env_check_rejects_invalid_batch_sizes(monkeypatch, bad):
    _set_env(monkeypatch, "CAT_INGESTION_EMBED_BATCH_SIZE", bad)
    _set_env(monkeypatch, "CAT_INGESTION_POINT_BATCH_SIZE", bad)
    errors = validate_env().errors
    assert any("CAT_INGESTION_EMBED_BATCH_SIZE" in error for error in errors)
    assert any("CAT_INGESTION_POINT_BATCH_SIZE" in error for error in errors)
