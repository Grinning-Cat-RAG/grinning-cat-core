import json
from contextlib import asynccontextmanager
from enum import Enum
from typing import Collection, List, Dict, Any
from redis.exceptions import LockError, RedisError
from redis.lock import Lock

from cat.db.database import get_async_db
from cat.log import log


@asynccontextmanager
async def distributed_lock(key_pattern: str, timeout: float = 10.0, blocking_timeout: float = 15.0):
    """
    Acquire a distributed lock on a pattern-based operation.

    Args:
        key_pattern: The pattern being operated on (used to derive the lock key).
        timeout: How long the lock is held before auto-release (seconds).
                 Should be longer than the expected operation duration.
        blocking_timeout: How long to wait to acquire the lock before raising.

    Raises:
        LockError: If the lock cannot be acquired within blocking_timeout.
        RedisError: If Redis connection fails.
    """
    # Derive a stable lock key from the pattern, avoiding wildcard chars
    lock_key = "lock:" + key_pattern.replace("*", "_").replace(":", "_")
    lock: Lock = get_async_db().lock(
        lock_key,
        timeout=timeout,
        blocking_timeout=blocking_timeout,
        thread_local=False,  # Safe for async/multi-process contexts
    )

    acquired = False
    try:
        acquired = await lock.acquire()
        if not acquired:
            raise LockError(f"Could not acquire lock for pattern '{key_pattern}'")
        yield lock
    finally:
        if acquired:
            try:
                await lock.release()
            except LockError:
                # Lock expired before we released it (timeout too short)
                log.warning(f"Lock for '{key_pattern}' expired before explicit release")


def serialize_to_redis_json(data_dict: List | Dict) -> List | Dict:
    """
    Save a dictionary or list in a Redis JSON, correctly handling enums.

    Args:
        data_dict: Dictionary or list to serialize.

    Returns:
        Serialized dictionary or list for Redis JSON.

    Raises:
        ValueError: If serialization fails due to invalid data.
    """
    try:
        if isinstance(data_dict, list):
            return [serialize_to_redis_json(d) for d in data_dict]

        return {k: v.value if isinstance(v, Enum) else v for k, v in data_dict.items()}
    except Exception as e:
        log.error(f"Serialization error: {e}")
        raise ValueError(f"Failed to serialize data: {e}")


async def read(key: str, path: str | None = "$") -> List | Dict | None:
    """
    Read a JSON value from Redis.

    Args:
        key: Redis key to read.
        path: JSON path (default: "$").

    Returns:
        List or dict if found, None otherwise.

    Raises:
        RedisError: If Redis connection fails.
    """
    try:
        value = await get_async_db().json().get(key, path)
        if not value:
            return None

        if isinstance(value, list) and isinstance(value[0], list):
            return value[0]

        return value  # type: ignore
    except RedisError as e:
        log.error(f"Redis read error for key {key}: {e}")
        raise


async def store(
    key: str, value: Any, path: str | None = "$", nx: bool = False, xx: bool = False, expire: int | None = None
) -> List[Dict] | Dict | None:
    """
    Store a value in Redis as JSON, with optional TTL.

    Args:
        key: Redis key to store.
        value: Value to store.
        path: JSON path (default: "$").
        nx: Set only if key does not exist.
        xx: Set only if key exists.
        expire: TTL in seconds (optional).

    Returns:
        Stored value if successful, None if not stored.

    Raises:
        RedisError: If Redis connection fails.
        ValueError: If TTL is invalid.
    """
    if expire and expire <= 0:
        log.warning(f"Invalid TTL {expire} for key {key}, ignoring")
        expire = None

    try:
        formatted = serialize_to_redis_json(value) if isinstance(value, (dict, list)) else value
        pipeline = get_async_db().pipeline()
        pipeline.json().set(key, path, formatted, nx=nx, xx=xx)  # type: ignore[arg-type]
        if expire:
            await pipeline.expire(key, expire)

        if not await pipeline.execute():
            return None

        log.debug(f"Stored key {key}, value {value}, TTL: {expire}")
        return value
    except (RedisError, ValueError) as e:
        log.error(f"Serialization error for key {key}: {e}")
        raise


async def delete(key: str, path: str | None = "$"):
    """
    Delete a JSON value or path from Redis.

    Args:
        key: Redis key to delete.
        path: JSON path (default: "$").

    Returns:
        True if deleted, False otherwise.

    Raises:
        RedisError: If Redis connection fails.
    """
    try:
        await get_async_db().json().delete(key, path)
        log.debug(f"Deleted path {path} for key {key}")
    except RedisError as e:
        log.error(f"Redis delete error for key {key}: {e}")
        raise


def is_wrongtype_error(exc: BaseException) -> bool:
    """
    Whether a Redis error is a WRONGTYPE error, across Redis versions.

    Redis 7 reports ``WRONGTYPE Operation against a key holding the wrong kind of value``; Redis 8 with RedisJSON
    reports ``Existing key has wrong Redis type`` (and some commands ``wrong kind of value``).

    Args:
        exc: The exception raised by Redis.

    Returns:
        True when the error means the key holds a different Redis type.
    """
    message = str(exc).lower()
    return (
        "wrongtype" in message
        or "existing key has wrong redis type" in message
        or "wrong kind of value" in message
    )


async def read_json_or_legacy_string(key: str, path: str | None = "$") -> tuple[Any, bool]:
    """
    Read a RedisJSON value, falling back to a legacy JSON-encoded STRING.

    A legacy STRING key raises WRONGTYPE on JSON.GET: it is read with GET and decoded. The JSONPath ``$`` result is
    unwrapped from its one-element list.

    Args:
        key: Redis key to read.
        path: JSON path (default: "$").

    Returns:
        ``(value, is_legacy_string)``: ``(None, False)`` when the key is missing, ``(None, True)`` when a legacy
        STRING is malformed JSON.

    Raises:
        RedisError: If Redis connection fails (or the key holds an unsupported type).
    """
    db = get_async_db()
    try:
        raw = await db.json().get(key, path)  # pyright: ignore[reportGeneralTypeIssues]
    except RedisError as e:
        if not is_wrongtype_error(e):
            log.error(f"Redis read error for key {key}: {e}")
            raise
        raw = await db.get(key)
        if raw is None:
            return None, False
        try:
            return json.loads(raw), True
        except (TypeError, ValueError):
            return None, True
    if raw is None:
        return None, False
    if (path is None or path.startswith("$")) and isinstance(raw, list):
        if not raw:
            return None, False
        if len(raw) == 1:
            return raw[0], False
    return raw, False


async def migrate_legacy_string_to_json(key: str, value: Any) -> bool:
    """
    Rewrite a legacy STRING key as RedisJSON, preserving its TTL.

    The rewrite is atomic (DEL + JSON.SET + EXPIRE in a transaction pipeline). Best effort: a failure is logged and
    returns False, never raised.

    Args:
        key: Redis key to migrate.
        value: The already-decoded value to store as RedisJSON.

    Returns:
        True when the key was rewritten, False otherwise.
    """
    db = get_async_db()
    try:
        ttl = await db.ttl(key)
        if ttl == -2:
            return False
        formatted = serialize_to_redis_json(value) if isinstance(value, (dict, list)) else value
        async with db.pipeline(transaction=True) as pipe:
            pipe.delete(key)
            pipe.json().set(key, "$", formatted)
            if ttl and ttl > 0:
                pipe.expire(key, ttl)
            await pipe.execute()
        return True
    except Exception as e:  # noqa: BLE001 - migration is best effort
        log.warning(f"Cannot migrate legacy string key {key} to RedisJSON: {e}")
        return False


_CONSUME_JSON_OR_LEGACY_SCRIPT = """
local key_type = redis.call('TYPE', KEYS[1])['ok']
if key_type == 'ReJSON-RL' then
    local raw = redis.call('JSON.GET', KEYS[1])
    redis.call('DEL', KEYS[1])
    return raw
elseif key_type == 'string' then
    local raw = redis.call('GET', KEYS[1])
    redis.call('DEL', KEYS[1])
    return raw
end
return nil
"""


async def consume_json_or_legacy_string(key: str) -> Any:
    """
    Atomically read and delete a RedisJSON or legacy JSON-encoded STRING key.

    A Lua script checks the key type, reads the raw JSON (JSON.GET without path for ReJSON-RL, GET for string) and
    deletes the key in one atomic step.

    Args:
        key: Redis key to consume.

    Returns:
        The decoded value, or None when the key is missing, holds another type, or is malformed JSON.

    Raises:
        RedisError: If Redis connection fails.
    """
    try:
        raw = await get_async_db().eval(_CONSUME_JSON_OR_LEGACY_SCRIPT, 1, key)  # pyright: ignore[reportGeneralTypeIssues]
    except RedisError as e:
        log.error(f"Redis consume error for key {key}: {e}")
        raise
    if raw is None:
        return None
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return None


async def store_json(key: str, value: Any, expire: int | None = None) -> Any:
    """
    Store a value as RedisJSON, replacing a legacy STRING key if present.

    RedisJSON refuses to overwrite a non-JSON key, so a legacy STRING at the same key is deleted first.

    Args:
        key: Redis key to store.
        value: Value to store.
        expire: TTL in seconds (optional).

    Returns:
        Stored value if successful, None if not stored.

    Raises:
        RedisError: If Redis connection fails.
        ValueError: If TTL is invalid.
    """
    db = get_async_db()
    try:
        key_type = await db.type(key)
    except RedisError as e:
        log.error(f"Redis type check error for key {key}: {e}")
        raise
    if key_type in ("string", b"string"):
        await db.delete(key)
    return await store(key, value, expire=expire)


def escape_glob(value: str) -> str:
    """
    Escape Redis glob metacharacters so a user-controlled value matches literally.

    Agent ids come straight from the API and are untrusted: an id like ``a*`` must not turn a key pattern into a
    wildcard that reaches unrelated agents. Backslash is escaped first so it cannot neutralize the escapes added
    afterwards.

    Args:
        value: Raw value (e.g., an agent id) to embed in a glob pattern.

    Returns:
        The value with ``\\ * ? [ ]`` escaped.
    """
    escaped = value
    for char in ("\\", "*", "?", "[", "]"):
        escaped = escaped.replace(char, "\\" + char)
    return escaped


async def scan_keys(pattern: str) -> List[str]:
    """
    List all keys matching a glob pattern, sorted for deterministic output.

    CORE-INTERNAL HELPER. This is the ONLY sanctioned use of the raw client for key enumeration: no module outside
    `cat/db/` may touch the raw Redis client. It must NOT be exposed to plugins as a generic key/wipe API (a plugin
    could enumerate unrelated agents' data); plugins get the specific CRUD functions they need instead.

    Args:
        pattern: Glob pattern to match keys (e.g., "agents:<agent_id>:*").

    Returns:
        Sorted list of matching keys (empty when nothing matches).

    Raises:
        RedisError: If Redis connection fails.
    """
    try:
        keys = [key async for key in get_async_db().scan_iter(pattern)]
        return sorted(keys)
    except RedisError as e:
        log.error(f"Redis scan error for pattern '{pattern}': {e}")
        raise


async def destroy(key_pattern: str, exclude: Collection[str] | None = None) -> int:
    """
    Delete all keys matching a pattern, serialized via a distributed lock.

    Concurrent destroy calls on the same pattern are queued rather than interleaved, so no replica can insert new
    matching keys between another replica's SCAN and DEL steps unnoticed.

    CORE-INTERNAL HELPER. The raw client use here (SCAN + DEL) is sanctioned only inside `cat/db/`: no other module may
    touch the raw Redis client, and this must NOT be exposed to plugins as a general wipe API. Callers outside the DB
    layer use the specific CRUD functions they need.

    Note: this does NOT guarantee that zero keys survive if other writers keep inserting after the lock is released.

    Args:
        key_pattern: Pattern to match keys (e.g., "agents:<agent_id>:*").
        exclude: Optional collection of exact keys to preserve even when they match the pattern (e.g., a delete
                 marker that must survive the wipe). `None` keeps the original destroy-everything behaviour.

    Returns:
        Number of keys actually deleted.

    Raises:
        LockError: If the lock cannot be acquired.
        RedisError: If Redis connection fails.
    """
    try:
        async with distributed_lock(key_pattern):
            db = get_async_db()
            keys = [k async for k in db.scan_iter(key_pattern)]
            if exclude:
                excluded = set(exclude)
                keys = [k for k in keys if k not in excluded]
            if keys:
                await db.delete(*keys)
            log.debug(f"Destroyed {len(keys)} keys matching {key_pattern}")
            return len(keys)
    except (RedisError, LockError) as e:
        log.error(f"Error destroying keys for pattern '{key_pattern}': {e}")
        raise
