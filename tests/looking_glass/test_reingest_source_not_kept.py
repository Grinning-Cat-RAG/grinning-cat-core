"""Unit tests: ``reingest_source`` keeps a lost file visible as an ingestion error.

A file whose kept bytes are gone (an upload without ``store_file``, a rotated file manager, etc.) must not disappear
from the ingestion list: ``SourceNotKept`` is still raised, but the row is left ``error`` with a message the API/UI
shows, so the user knows to upload the file again.

These tests use only mocks and in-memory seams (no Redis, no Qdrant, no Neo4j). They are meant to run with
``pytest --noconftest`` so the integration conftest (which needs a live test Redis) is not loaded.
"""
import contextlib
import os

# The app refuses to start/import without strong secrets: provide dummy ones BEFORE importing cat. These tests use
# only mocks (no Redis/Qdrant/Neo4j), so the values never reach a live service.
os.environ.setdefault("CAT_CRYPTO_KEY", "test_only_crypto_key_0123456789_abcdefghij")
os.environ.setdefault("CAT_CRYPTO_SALT", "test_only_crypto_salt_0123456789_abcdefghij")
os.environ.setdefault("CAT_JWT_SECRET", "test_only_jwt_secret_0123456789_abcdefghij")

from types import SimpleNamespace

import pytest

from cat.db.cruds import ingestions as crud_ingestions
from cat.rabbit_hole import RabbitHole, SourceNotKept, chunks, engine

ERROR = "File lost, please upload it again"


class RowStore:
    """In-memory stand-in for the ingestion CRUD: one dict row per (agent, chat, source)."""

    def __init__(self):
        self.rows = {}

    async def get_status(self, agent_id, chat_id, source):
        row = self.rows.get((agent_id, chat_id, source))
        return dict(row) if row is not None else None

    async def create_status(self, agent_id, chat_id, source, *, type_, content_type=None, metadata=None, **kwargs):
        row = {
            "source": source,
            "chat_id": chat_id,
            "type": type_,
            "content_type": content_type,
            "metadata": metadata or {},
            "status": "uploaded",
            "phase": None,
            "error": None,
            "owner": None,
            "deleted_phases": [],
            "completed_phases": {},
        }
        self.rows[(agent_id, chat_id, source)] = row
        return dict(row)

    async def update_status(self, agent_id, chat_id, source, **fields):
        row = self.rows.get((agent_id, chat_id, source))
        if row is None:
            return False
        if "status" in fields:
            status = fields["status"]
            fields["status"] = getattr(status, "value", status)
        row.update(fields)
        return True

    async def reset_phase_entries(self, *args, **kwargs):
        return True


@pytest.fixture
def env(monkeypatch):
    store = RowStore()

    async def fake_setup(self, _cat):
        self.cat, self.stray = _cat, None

    monkeypatch.setattr(RabbitHole, "setup", fake_setup)

    @contextlib.asynccontextmanager
    async def fake_lock(source, *args, **kwargs):
        yield

    monkeypatch.setattr(engine, "source_lock", fake_lock)

    monkeypatch.setattr(crud_ingestions, "get_status", store.get_status)
    monkeypatch.setattr(crud_ingestions, "create_status", store.create_status)
    monkeypatch.setattr(crud_ingestions, "update_status", store.update_status)
    monkeypatch.setattr(crud_ingestions, "reset_phase_entries", store.reset_phase_entries)

    async def no_phases(rabbit_hole, _cat):
        return []

    monkeypatch.setattr(engine, "collect_phases", no_phases)

    async def fake_adopt(self, source, require_points):
        return True

    monkeypatch.setattr(RabbitHole, "_adopt", fake_adopt)

    async def fake_purge(*args, **kwargs):
        return None

    monkeypatch.setattr(engine, "purge_source_artifacts", fake_purge)

    async def fake_run(rabbit_hole, _cat, source, *, reindexing=False):
        return {"status": "completed"}

    monkeypatch.setattr(engine, "run_phases", fake_run)

    cat = SimpleNamespace(agent_key="agent", file_manager=None)
    return SimpleNamespace(store=store, cat=cat, monkeypatch=monkeypatch)


def kept_bytes(monkeypatch, value):
    monkeypatch.setattr(chunks, "source_bytes_kept", lambda *args, **kwargs: value is not None)


async def test_lost_file_without_row_creates_a_visible_error_row(env):
    kept_bytes(env.monkeypatch, None)

    with pytest.raises(SourceNotKept):
        await RabbitHole().reingest_source(env.cat, "lost.txt")

    row = await env.store.get_status("agent", None, "lost.txt")
    assert row is not None, "a lost file must leave a row so the user sees it"
    assert row["status"] == "error"
    assert row["phase"] is None
    assert row["error"] == ERROR
    assert row["type"] == "file"
    assert len(env.store.rows) == 1


async def test_lost_file_with_existing_row_updates_it_without_duplicating(env):
    kept_bytes(env.monkeypatch, None)
    await env.store.create_status(
        "agent", None, "lost.txt", type_="file", metadata={"tag": "t"}, content_type="text/plain",
    )
    await env.store.update_status("agent", None, "lost.txt", status="completed")

    with pytest.raises(SourceNotKept):
        await RabbitHole().reingest_source(env.cat, "lost.txt")

    rows = [row for (agent, chat, source), row in env.store.rows.items() if source == "lost.txt"]
    assert len(rows) == 1, "the existing row must be updated, never duplicated"
    row = rows[0]
    assert row["status"] == "error"
    assert row["phase"] is None
    assert row["error"] == ERROR
    assert row["type"] == "file"


async def test_lost_url_keeps_its_previous_behavior(env):
    kept_bytes(env.monkeypatch, None)

    result = await RabbitHole().reingest_source(env.cat, "https://x.org/page")

    assert result == {"status": "completed"}
    assert env.store.rows == {}, "a URL without kept bytes must not get an error row from this path"


async def test_kept_file_does_not_create_an_error_row(env):
    kept_bytes(env.monkeypatch, b"kept")

    result = await RabbitHole().reingest_source(env.cat, "story.txt")

    assert result == {"status": "completed"}
    assert env.store.rows == {}, "the lost-file precheck must not fire when the bytes are kept"
