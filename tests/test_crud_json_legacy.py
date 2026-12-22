"""Tests for the RedisJSON / legacy STRING compatibility helpers in ``cat.db.crud``."""
import json
from uuid import uuid4

import pytest
from redis.exceptions import ResponseError

from cat.db import crud
from cat.db.database import get_async_db


@pytest.fixture
def key():
    return f"test:crud-json-legacy:{uuid4().hex}"


def test_is_wrongtype_error_recognizes_redis_7_and_redis_8_messages():
    assert crud.is_wrongtype_error(
        ResponseError("WRONGTYPE Operation against a key holding the wrong kind of value")
    )
    assert crud.is_wrongtype_error(ResponseError("Existing key has wrong Redis type"))
    assert crud.is_wrongtype_error(ResponseError("ERR wrong kind of value"))
    assert not crud.is_wrongtype_error(ResponseError("ERR no such key"))
    assert not crud.is_wrongtype_error(ValueError("unrelated"))


async def test_read_json_or_legacy_string_reads_json_and_unwraps_dollar(key):
    db = get_async_db()
    try:
        await crud.store(key, {"agent": "a", "source": "s"})
        value, legacy = await crud.read_json_or_legacy_string(key)
        assert value == {"agent": "a", "source": "s"}
        assert legacy is False
    finally:
        await db.delete(key)


async def test_read_json_or_legacy_string_reads_legacy_string(key):
    db = get_async_db()
    try:
        await db.set(key, json.dumps({"agent": "a", "source": "s"}))
        value, legacy = await crud.read_json_or_legacy_string(key)
        assert value == {"agent": "a", "source": "s"}
        assert legacy is True
    finally:
        await db.delete(key)


async def test_read_json_or_legacy_string_missing_and_malformed(key):
    db = get_async_db()
    try:
        assert await crud.read_json_or_legacy_string(key) == (None, False)
        await db.set(key, "{not json")
        assert await crud.read_json_or_legacy_string(key) == (None, True)
    finally:
        await db.delete(key)


async def test_migrate_legacy_string_to_json_preserves_ttl(key):
    db = get_async_db()
    try:
        await db.set(key, json.dumps({"agent": "a"}), ex=3600)
        assert await crud.migrate_legacy_string_to_json(key, {"agent": "a"}) is True
        assert await db.type(key) == "ReJSON-RL"
        value, legacy = await crud.read_json_or_legacy_string(key)
        assert value == {"agent": "a"}
        assert legacy is False
        ttl = await db.ttl(key)
        assert 3500 <= ttl <= 3600
    finally:
        await db.delete(key)


async def test_migrate_legacy_string_to_json_without_ttl(key):
    db = get_async_db()
    try:
        await db.set(key, json.dumps({"agent": "a"}))
        assert await crud.migrate_legacy_string_to_json(key, {"agent": "a"}) is True
        assert await db.type(key) == "ReJSON-RL"
        assert await db.ttl(key) == -1
    finally:
        await db.delete(key)


async def test_consume_json_or_legacy_string_consumes_json(key):
    db = get_async_db()
    try:
        await crud.store(key, {"agent": "a"})
        assert await crud.consume_json_or_legacy_string(key) == {"agent": "a"}
        assert await db.exists(key) == 0
    finally:
        await db.delete(key)


async def test_consume_json_or_legacy_string_consumes_legacy_string(key):
    db = get_async_db()
    try:
        await db.set(key, json.dumps({"agent": "a"}))
        assert await crud.consume_json_or_legacy_string(key) == {"agent": "a"}
        assert await db.exists(key) == 0
    finally:
        await db.delete(key)


async def test_consume_json_or_legacy_string_missing_and_malformed(key):
    db = get_async_db()
    try:
        assert await crud.consume_json_or_legacy_string(key) is None
        await db.set(key, "{not json")
        assert await crud.consume_json_or_legacy_string(key) is None
        assert await db.exists(key) == 0
    finally:
        await db.delete(key)


async def test_store_json_replaces_legacy_string(key):
    db = get_async_db()
    try:
        await db.set(key, json.dumps({"old": True}), ex=3600)
        assert await crud.store_json(key, {"new": True}, expire=120) == {"new": True}
        assert await db.type(key) == "ReJSON-RL"
        value, legacy = await crud.read_json_or_legacy_string(key)
        assert value == {"new": True}
        assert legacy is False
        ttl = await db.ttl(key)
        assert 0 < ttl <= 120
    finally:
        await db.delete(key)
