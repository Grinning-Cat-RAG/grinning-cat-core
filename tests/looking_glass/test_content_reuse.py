"""Content reuse of the ingestion phases: content-based keys, the in-flight claim, retries and copies.

The reuse key of a phase is the identity of its content and settings, never the source name: two sources with the same
bytes and settings share the key, so one processes and the other copies its artifacts. While the first worker processes,
the claim on the key makes a concurrent worker stop as ``busy`` without processing; once the donor is registered, the
retry copies it. These tests use a fake phase and the real ``engine.run_phase`` with the dedicated test Redis DB (the
suite's ``tests/conftest.py`` forces ``CAT_REDIS_DB=1``); every test cleans the keys it touches.
"""
import asyncio
import contextlib
import json
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest
from redis.exceptions import LockNotOwnedError

from cat.db.cruds import ingestions as crud_ingestions
from cat.db.database import get_async_db
from cat.rabbit_hole import engine
from cat.rabbit_hole import phases as phases_module
from cat.rabbit_hole.phases import (
    EmbeddingPhase,
    IngestionPhase,
    IngestionSource,
    ParsingChunkingPhase,
    PhaseResult,
    ReuseStale,
)


class FakePhase(IngestionPhase):
    """A phase with a fixed reuse key and scripted process/copy bodies."""

    id = "fake_phase"

    def __init__(self, key, process=None, copy=None):
        self._key = key
        self._process = process
        self._copy = copy
        self.processed: list[str] = []
        self.copied: list[tuple[str, str]] = []

    async def reuse_key(self, source, cat):
        return self._key

    async def process(self, source, cat):
        self.processed.append(source.name)
        if self._process is not None:
            return await self._process(source, cat)
        return PhaseResult(status="done", processed=1)

    async def copy(self, donor, source, cat):
        self.copied.append((donor.name, source.name))
        if self._copy is not None:
            return await self._copy(donor, source, cat)
        return PhaseResult(status="done", processed=1)

    async def delete(self, source, cat):
        pass


class FakeRabbitHole:
    """The only RabbitHole method the parsing reuse key reads: the kept bytes of a source."""

    def __init__(self, contents):
        self.contents = contents

    async def _read_kept_bytes(self, source):
        return self.contents.get(source.name)


def _lock_key(phase, key):
    """The Redis key of the distributed lock ``crud.distributed_lock`` derives from the reuse lock key."""
    return "lock:" + engine.reuse_lock_key(phase, key).replace("*", "_").replace(":", "_")


async def _json_value(db, key) -> dict[str, Any] | None:
    """Read a RedisJSON object unwrapped from the JSONPath ``$`` one-element list (None when missing)."""
    raw = await db.json().get(key, "$")
    if raw is None:
        return None
    value = raw[0] if isinstance(raw, list) and len(raw) == 1 else raw
    return value if isinstance(value, dict) else None


@pytest.fixture
async def reuse():
    """A unique reuse key, the test DB and the cleanup of the donor/lock keys a test touches."""
    db = get_async_db()
    keys: list[str] = []

    def track(phase, key):
        keys.append(engine.donor_key(phase, key))
        keys.append(_lock_key(phase, key))

    try:
        yield SimpleNamespace(
            db=db, track=track, key=f"test-{uuid4().hex}", cat=SimpleNamespace(agent_key="agent"),
        )
    finally:
        if keys:
            await db.delete(*keys)


# --- content identity: the reuse key excludes the source name -----------------------------------------------------


async def test_the_parsing_reuse_key_is_content_based_and_excludes_the_source_name(monkeypatch):
    settings: dict[str, Any] = {"name": "chunker-1", "value": {"chunk_size": 512}}

    async def fake_settings(key_id, category):
        return settings

    async def fake_status(agent_id, chat_id, name):
        return {"content_type": "application/pdf"}

    monkeypatch.setattr(phases_module, "service_settings", fake_settings)
    monkeypatch.setattr(crud_ingestions, "get_status", fake_status)
    phase = ParsingChunkingPhase(FakeRabbitHole({
        "first.pdf": b"the same bytes",
        "second.pdf": b"the same bytes",
        "other.pdf": b"other bytes",
    }))
    cat = SimpleNamespace(agent_key="agent")

    key_first = await phase.reuse_key(IngestionSource("agent", None, "first.pdf"), cat)
    key_second = await phase.reuse_key(IngestionSource("agent", None, "second.pdf"), cat)
    key_other = await phase.reuse_key(IngestionSource("agent", None, "other.pdf"), cat)

    assert key_first is not None and key_first == key_second, "identical content with different names shares the reuse key"
    assert key_first != key_other, "different content has a different reuse key"
    assert "first.pdf" not in key_first and "second.pdf" not in key_first, "the source name is not in the key"

    settings["value"]["chunk_size"] = 256
    assert await phase.reuse_key(IngestionSource("agent", None, "first.pdf"), cat) != key_first, (
        "different chunker settings have a different reuse key"
    )


async def test_the_embedding_reuse_key_folds_upstream_and_settings_not_the_source_name(monkeypatch):
    settings = {"name": "embedder-1", "value": {}}

    async def fake_settings(key_id, category):
        return settings

    monkeypatch.setattr(phases_module, "service_settings", fake_settings)
    phase = EmbeddingPhase(SimpleNamespace())
    phase.upstream_reuse_keys = {"parsing_chunking": "parse-key"}
    cat = SimpleNamespace(agent_key="agent")

    key_a = await phase.reuse_key(IngestionSource("agent", None, "a.txt"), cat)
    key_b = await phase.reuse_key(IngestionSource("agent", None, "b.txt"), cat)

    assert key_a is not None and key_a == key_b, "identical content with different names shares the reuse key"
    assert "a.txt" not in key_a and "b.txt" not in key_a, "the source name is not in the key"

    settings["name"] = "embedder-2"
    assert await phase.reuse_key(IngestionSource("agent", None, "a.txt"), cat) != key_a, (
        "different embedder settings have a different reuse key"
    )

    settings["name"] = "embedder-1"
    phase.upstream_reuse_keys = {"parsing_chunking": "other-parse-key"}
    assert await phase.reuse_key(IngestionSource("agent", None, "a.txt"), cat) != key_a, (
        "a different upstream parsing key has a different reuse key"
    )


# --- concurrency: one processes, the other stops busy and retries with a copy -------------------------------------


async def test_concurrent_identical_content_processes_once_and_the_loser_is_busy(reuse):
    phase = FakePhase(reuse.key)
    reuse.track(phase, reuse.key)
    started, release = asyncio.Event(), asyncio.Event()

    async def process(source, cat):
        if len(phase.processed) == 1:
            started.set()
            await release.wait()
        return PhaseResult(status="done", processed=1)

    phase._process = process
    cat = reuse.cat
    source_a = IngestionSource("agent", None, "a.txt")
    source_b = IngestionSource("agent", None, "b.txt")

    first = asyncio.create_task(engine.run_phase(phase, source_a, cat))
    await asyncio.wait_for(started.wait(), timeout=2)
    try:
        busy = await engine.run_phase(phase, source_b, cat)
    finally:
        release.set()
        done = await first

    assert phase.processed == ["a.txt"], f"process must run once, got {phase.processed}"
    assert busy.status == "busy"
    assert busy.reason == "another worker is processing identical content"
    assert phase.copied == [], "the busy worker never copies or processes"
    assert done.status == "done"

    donor_key = engine.donor_key(phase, reuse.key)
    donor = await _json_value(reuse.db, donor_key)
    assert donor is not None and donor["source"] == "a.txt", "the first worker registers the donor"
    assert await reuse.db.type(donor_key) == "ReJSON-RL"

    retry = await engine.run_phase(phase, source_b, cat)

    assert retry.status == "done"
    assert phase.processed == ["a.txt"], "the retry copies instead of processing"
    assert phase.copied == [("a.txt", "b.txt")]


async def test_sequential_identical_content_copies_the_donor(reuse):
    phase = FakePhase(reuse.key)
    reuse.track(phase, reuse.key)
    cat = reuse.cat

    first = await engine.run_phase(phase, IngestionSource("agent", None, "a.txt"), cat)
    second = await engine.run_phase(phase, IngestionSource("agent", None, "b.txt"), cat)

    assert first.status == "done" and second.status == "done"
    assert phase.processed == ["a.txt"]
    assert phase.copied == [("a.txt", "b.txt")]
    donor_key = engine.donor_key(phase, reuse.key)
    donor = await _json_value(reuse.db, donor_key)
    assert donor is not None and donor["source"] == "a.txt"
    assert await reuse.db.type(donor_key) == "ReJSON-RL"


async def test_different_content_keys_do_not_share_a_donor(reuse):
    contents = {"a.txt": "x", "b.txt": "y"}

    class ContentPhase(FakePhase):
        async def reuse_key(self, source, cat):
            return f"{self._key}-{contents[source.name]}"

    phase = ContentPhase(reuse.key)
    reuse.track(phase, f"{reuse.key}-x")
    reuse.track(phase, f"{reuse.key}-y")
    cat = reuse.cat

    first = await engine.run_phase(phase, IngestionSource("agent", None, "a.txt"), cat)
    second = await engine.run_phase(phase, IngestionSource("agent", None, "b.txt"), cat)

    assert first.status == "done" and second.status == "done"
    assert phase.processed == ["a.txt", "b.txt"], "different content keys both process"
    assert phase.copied == []


# --- donor failures, stale donors, lost claims and failure cleanup -------------------------------------------------


async def test_a_stale_donor_is_deleted_and_the_phase_processes(reuse):
    phase = FakePhase(reuse.key)
    reuse.track(phase, reuse.key)
    donor_key = engine.donor_key(phase, reuse.key)
    await reuse.db.set(donor_key, json.dumps({"agent": "agent", "chat_id": None, "source": "old.txt"}))
    seen_donor_during_process = []

    async def process(source, cat):
        seen_donor_during_process.append(await _json_value(reuse.db, donor_key))
        return PhaseResult(status="done", processed=1)

    async def copy(donor, source, cat):
        raise ReuseStale("the donor no longer matches")

    phase._process = process
    phase._copy = copy

    result = await engine.run_phase(phase, IngestionSource("agent", None, "new.txt"), reuse.cat)

    assert result.status == "done"
    assert phase.copied == [("old.txt", "new.txt")]
    assert phase.processed == ["new.txt"]
    assert seen_donor_during_process == [None], "the stale donor is deleted before processing"
    donor = await _json_value(reuse.db, donor_key)
    assert donor is not None and donor["source"] == "new.txt"
    assert await reuse.db.type(donor_key) == "ReJSON-RL"


async def test_a_donor_copy_failure_falls_through_to_process(reuse):
    phase = FakePhase(reuse.key)
    reuse.track(phase, reuse.key)
    donor_key = engine.donor_key(phase, reuse.key)
    await reuse.db.set(donor_key, json.dumps({"agent": "agent", "chat_id": None, "source": "old.txt"}))

    async def copy(donor, source, cat):
        raise RuntimeError("copy broke")

    phase._copy = copy

    result = await engine.run_phase(phase, IngestionSource("agent", None, "new.txt"), reuse.cat)

    assert result.status == "done"
    assert phase.copied and set(phase.copied) == {("old.txt", "new.txt")}
    assert phase.processed == ["new.txt"], "a copy failure falls through to process"
    donor = await _json_value(reuse.db, donor_key)
    assert donor is not None and donor["source"] == "new.txt"
    assert await reuse.db.type(donor_key) == "ReJSON-RL"


async def test_a_lost_claim_stops_without_registering_a_donor(reuse, monkeypatch):
    phase = FakePhase(reuse.key)
    reuse.track(phase, reuse.key)
    donor_key = engine.donor_key(phase, reuse.key)

    class LostLock:
        async def extend(self, timeout, replace_ttl=False):
            raise LockNotOwnedError("the claim is lost")

    @contextlib.asynccontextmanager
    async def fake_distributed_lock(key_pattern, timeout=10.0, blocking_timeout=15.0):
        yield LostLock()

    monkeypatch.setattr(engine.crud, "distributed_lock", fake_distributed_lock)
    monkeypatch.setattr(engine, "heartbeat_seconds", lambda: 0.01)

    async def process(source, cat):
        lost = engine._lock_lost.get()
        for _ in range(100):
            if lost is not None and lost.is_set():
                break
            await asyncio.sleep(0.01)
        return PhaseResult(status="done", processed=1)

    phase._process = process

    with pytest.raises(engine.LockLost):
        await engine.run_phase(phase, IngestionSource("agent", None, "a.txt"), reuse.cat)

    assert phase.processed == ["a.txt"]
    assert await _json_value(reuse.db, donor_key) is None, "a lost claim never registers a donor"


@pytest.mark.parametrize("failure", ["error_result", "exception"])
async def test_a_failed_phase_releases_the_claim_without_registering_a_donor(reuse, failure):
    phase = FakePhase(reuse.key)
    reuse.track(phase, reuse.key)
    donor_key = engine.donor_key(phase, reuse.key)

    async def process(source, cat):
        if failure == "exception":
            raise RuntimeError("boom")
        return PhaseResult(status="error", reason="boom")

    phase._process = process
    cat = reuse.cat

    result = await engine.run_phase(phase, IngestionSource("agent", None, "a.txt"), cat)

    assert result.status == "error"
    assert await _json_value(reuse.db, donor_key) is None, "a failed phase never registers a donor"

    phase._process = None
    second = await engine.run_phase(phase, IngestionSource("agent", None, "b.txt"), cat)

    assert second.status == "done", "the claim is released after a failure"
    assert phase.processed == ["a.txt", "b.txt"]
    donor = await _json_value(reuse.db, donor_key)
    assert donor is not None and donor["source"] == "b.txt"
    assert await reuse.db.type(donor_key) == "ReJSON-RL"


async def test_the_donor_is_registered_before_the_claim_is_released(reuse, monkeypatch):
    phase = FakePhase(reuse.key)
    reuse.track(phase, reuse.key)
    held = {"value": False}

    @contextlib.asynccontextmanager
    async def fake_reuse_lock(phase_arg, key, source):
        held["value"] = True
        try:
            yield None
        finally:
            held["value"] = False

    monkeypatch.setattr(engine, "reuse_lock", fake_reuse_lock)
    held_at_register = []
    original_register = engine._register_donor

    async def recording_register(key, source):
        held_at_register.append(held["value"])
        await original_register(key, source)

    monkeypatch.setattr(engine, "_register_donor", recording_register)

    result = await engine.run_phase(phase, IngestionSource("agent", None, "a.txt"), reuse.cat)

    assert result.status == "done"
    assert held_at_register == [True], "the donor is registered while the claim is still held"
    assert held["value"] is False, "the claim is released after the registration"


# --- legacy STRING donors: migration on read and malformed cleanup ------------------------------------------------


async def test_a_legacy_string_donor_is_migrated_to_json_on_read_with_ttl_preserved(reuse):
    phase = FakePhase(reuse.key)
    reuse.track(phase, reuse.key)
    donor_key = engine.donor_key(phase, reuse.key)
    await reuse.db.set(
        donor_key,
        json.dumps({"agent": "agent", "chat_id": None, "source": "old.txt"}),
        ex=3600,
    )
    assert await reuse.db.type(donor_key) == "string"

    result = await engine.run_phase(phase, IngestionSource("agent", None, "new.txt"), reuse.cat)

    assert result.status == "done"
    assert phase.copied == [("old.txt", "new.txt")]
    assert phase.processed == []
    assert await reuse.db.type(donor_key) == "ReJSON-RL"
    donor = await _json_value(reuse.db, donor_key)
    assert donor == {"agent": "agent", "chat_id": None, "source": "old.txt"}
    ttl = await reuse.db.ttl(donor_key)
    assert 3500 <= ttl <= 3600, f"the legacy TTL is preserved, got {ttl}"


async def test_a_malformed_legacy_donor_is_deleted_and_the_phase_processes(reuse):
    phase = FakePhase(reuse.key)
    reuse.track(phase, reuse.key)
    donor_key = engine.donor_key(phase, reuse.key)
    await reuse.db.set(donor_key, "{not json")
    seen_donor_during_process = []

    async def process(source, cat):
        seen_donor_during_process.append(await _json_value(reuse.db, donor_key))
        return PhaseResult(status="done", processed=1)

    phase._process = process

    result = await engine.run_phase(phase, IngestionSource("agent", None, "new.txt"), reuse.cat)

    assert result.status == "done"
    assert phase.copied == []
    assert phase.processed == ["new.txt"]
    assert seen_donor_during_process == [None], "the malformed legacy donor is deleted before processing"
    assert await reuse.db.type(donor_key) == "ReJSON-RL"
    donor = await _json_value(reuse.db, donor_key)
    assert donor is not None and donor["source"] == "new.txt"


async def test_forget_phase_donors_removes_matching_json_and_legacy_donors(reuse):
    phase = FakePhase(reuse.key)
    matching_json = engine.donor_key(phase, f"{reuse.key}-json")
    matching_legacy = engine.donor_key(phase, f"{reuse.key}-legacy")
    other_json = engine.donor_key(phase, f"{reuse.key}-other-json")
    other_legacy = engine.donor_key(phase, f"{reuse.key}-other-legacy")
    for key in (matching_json, matching_legacy, other_json, other_legacy):
        reuse.track(phase, key.removeprefix(f"{engine.REUSE_DONOR_PREFIX}{phase.id}:"))
    await reuse.db.json().set(matching_json, "$", {"agent": "agent", "chat_id": None, "source": "a.txt"})
    await reuse.db.set(matching_legacy, json.dumps({"agent": "agent", "chat_id": None, "source": "a.txt"}))
    await reuse.db.json().set(other_json, "$", {"agent": "agent", "chat_id": None, "source": "b.txt"})
    await reuse.db.set(other_legacy, json.dumps({"agent": "agent", "chat_id": None, "source": "b.txt"}))

    await engine.forget_phase_donors(phase, IngestionSource("agent", None, "a.txt"))

    assert await reuse.db.exists(matching_json) == 0
    assert await reuse.db.exists(matching_legacy) == 0
    assert await reuse.db.exists(other_json) == 1
    assert await reuse.db.exists(other_legacy) == 1
    assert await reuse.db.type(other_legacy) == "ReJSON-RL", "a non-matching legacy donor is migrated"


# --- donor invalidation, parser fingerprint and timestamps --------------------------------------------------------


async def test_forget_source_reuse_donors_deletes_the_key_and_keeps_others(reuse):
    phase = FakePhase(reuse.key)
    reuse.track(phase, reuse.key)
    donor_key = engine.donor_key(phase, reuse.key)
    other_key = engine.donor_key(phase, f"{reuse.key}-other")
    reuse.track(phase, f"{reuse.key}-other")
    await reuse.db.json().set(donor_key, "$", {"agent": "agent", "chat_id": None, "source": "a.txt", "created_at": 1.0})
    await reuse.db.json().set(other_key, "$", {"agent": "agent", "chat_id": None, "source": "b.txt", "created_at": 1.0})

    forgotten = await engine.forget_source_reuse_donors([phase], IngestionSource("agent", None, "a.txt"), reuse.cat)

    assert forgotten == [phase.id]
    assert await _json_value(reuse.db, donor_key) is None
    assert await _json_value(reuse.db, other_key) is not None


async def test_parser_settings_are_part_of_the_parsing_reuse_key(monkeypatch):
    class PluginManager:
        def __init__(self):
            self.parser = {"unstructured": {"languages": ["eng", "ita"]}}

        async def execute_hook(self, name, *args, caller=None):
            assert name == "rabbithole_parsing_settings"
            return self.parser

    settings = {"name": "chunker-1", "value": {"chunk_size": 512}}

    async def fake_settings(key_id, category):
        return settings

    async def fake_status(agent_id, chat_id, name):
        return {"content_type": "application/pdf"}

    monkeypatch.setattr(phases_module, "service_settings", fake_settings)
    monkeypatch.setattr(crud_ingestions, "get_status", fake_status)
    phase = ParsingChunkingPhase(FakeRabbitHole({"first.pdf": b"same bytes"}))
    cat = SimpleNamespace(agent_key="agent", plugin_manager=PluginManager())
    source = IngestionSource("agent", None, "first.pdf")

    first = await phase.reuse_key(source, cat)
    cat.plugin_manager.parser = {"unstructured": {"languages": ["eng"]}}
    changed = await phase.reuse_key(source, cat)

    assert first is not None and first != changed, "a parser settings change must change the parsing reuse key"


async def test_a_copy_newer_than_the_donor_is_kept(reuse):
    phase = FakePhase(reuse.key)
    reuse.track(phase, reuse.key)
    donor_key = engine.donor_key(phase, reuse.key)
    await reuse.db.json().set(
        donor_key, "$",
        {"agent": "agent", "chat_id": None, "source": "old.txt", "created_at": 100.0},
    )

    async def copy_origin(source, cat):
        return reuse.key, 200.0

    phase.copy_origin = copy_origin

    result = await engine.run_phase(phase, IngestionSource("agent", None, "new.txt"), reuse.cat)

    assert result.status == "done"
    assert phase.copied == [] and phase.processed == [], "an existing newer copy is not replaced by an older donor"


async def test_a_copy_older_than_the_donor_is_recopied(reuse):
    phase = FakePhase(reuse.key)
    reuse.track(phase, reuse.key)
    donor_key = engine.donor_key(phase, reuse.key)
    await reuse.db.json().set(
        donor_key, "$",
        {"agent": "agent", "chat_id": None, "source": "old.txt", "created_at": 200.0},
    )

    async def copy_origin(source, cat):
        return reuse.key, 100.0

    phase.copy_origin = copy_origin

    result = await engine.run_phase(phase, IngestionSource("agent", None, "new.txt"), reuse.cat)

    assert result.status == "done"
    assert phase.copied == [("old.txt", "new.txt")], "an older copy is replaced by the newer donor"
