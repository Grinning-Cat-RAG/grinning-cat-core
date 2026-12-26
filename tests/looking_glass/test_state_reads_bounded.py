"""Bounded per-source state/reingest reads: characterization and bounded-call proofs.

Covers ``engine._stored_points``, ``crud_ingestions._has_points``/``_canonical_urls``, ``chunks.source_bytes_kept``
and ``RabbitHole.reingest_source``/``_adopt``. Pure fakes: no Redis, no Qdrant, no Neo4j.
"""
from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest

from cat.db.cruds import ingestions as crud_ingestions
from cat.rabbit_hole import RabbitHole, SourceNotKept, chunks, engine
from cat.rabbit_hole.phases import IngestionSource
from cat.services.memory.models import PointStruct, VectorMemoryType

COLLECTION = str(VectorMemoryType.DECLARATIVE)
EPISODIC = str(VectorMemoryType.EPISODIC)
ERROR = "File lost, please upload it again"


def point(source: str, index: int, **metadata) -> PointStruct:
    """A stored point of ``source`` with the given extra metadata."""
    return PointStruct(
        id=f"{index:032x}",
        vector=[],
        payload={"metadata": {"source": source, **metadata}},
    )


def web_point(source: str, chat_id: str | None = None) -> PointStruct:
    metadata = {"source": source}
    if chat_id is not None:
        metadata["chat_id"] = chat_id
    return PointStruct(id=f"{abs(hash((source, chat_id))) % (1 << 128):032x}", vector=[], payload={"metadata": metadata})


class PagingHandler:
    """Vector handler honoring ``limit``/``offset`` with a numeric skip, recording every read."""

    def __init__(self, points=None, web_points=None, fail: str | None = None):
        self.points = list(points or [])
        self.web_points = list(web_points or [])
        self.fail = fail
        self.reads: list[dict] = []
        self.web_reads: list[dict] = []

    async def get_all_tenant_points(self, collection_name, limit=None, offset=None, metadata=None, with_vectors=True):
        self.reads.append({
            "collection": collection_name, "limit": limit, "offset": offset,
            "metadata": metadata, "with_vectors": with_vectors,
        })
        if self.fail == "points":
            raise ConnectionError("store down")
        points = self.points
        if metadata:
            points = [
                p for p in points
                if all(((p.payload or {}).get("metadata") or {}).get(k) == v for k, v in metadata.items())
            ]
        if limit is None:
            return list(points), None
        skip = int(offset) if offset and str(offset).isdigit() else 0
        page = points[skip:skip + limit]
        next_offset = str(skip + len(page)) if skip + len(page) < len(points) else None
        return page, next_offset

    async def get_all_tenant_points_from_web(self, collection_name, limit=None, offset=None):
        self.web_reads.append({"collection": collection_name, "limit": limit, "offset": offset})
        if self.fail == "web":
            raise ConnectionError("store down")
        points = self.web_points
        if limit is None:
            return list(points), None
        skip = int(offset) if offset and str(offset).isdigit() else 0
        page = points[skip:skip + limit]
        next_offset = str(skip + len(page)) if skip + len(page) < len(points) else None
        return page, next_offset


class LegacyWebHandler:
    """A custom handler whose ``get_all_tenant_points_from_web`` does not accept ``limit``/``offset``."""

    def __init__(self, points):
        self.points = list(points)
        self.calls = 0

    async def get_all_tenant_points_from_web(self, collection_name):
        self.calls += 1
        return list(self.points), None


class FakeFileManager:
    """In-memory file manager recording byte reads and existence checks."""

    def __init__(self, files=None):
        self.files = dict(files or {})
        self.read_calls: list[tuple] = []
        self.exists_calls: list[tuple] = []

    def read_file(self, path, folder=None):
        self.read_calls.append((path, folder))
        return self.files.get((folder, path))

    def file_exists(self, path, folder=None):
        self.exists_calls.append((path, folder))
        return (folder, path) in self.files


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


# --- baseline characterization (passes on the unchanged code) -----------------------------------------------------

async def test_stored_points_zero_when_empty_and_nonzero_when_present():
    empty = PagingHandler(points=[])
    cat = SimpleNamespace(agent_key="agent", vector_memory_handler=empty)
    source = IngestionSource("agent", None, "story.txt")
    assert await engine._stored_points(cat, source) == 0
    assert empty.reads[0]["metadata"] == {"source": "story.txt"}
    assert empty.reads[0]["with_vectors"] is False

    present = PagingHandler(points=[point("story.txt", 0), point("story.txt", 1)])
    cat = SimpleNamespace(agent_key="agent", vector_memory_handler=present)
    stored = await engine._stored_points(cat, source)
    assert stored is not None and stored > 0


async def test_stored_points_chat_source_reads_episodic_with_chat_filter():
    handler = PagingHandler(points=[point("story.txt", 0, chat_id="chat-1")])
    cat = SimpleNamespace(agent_key="agent", vector_memory_handler=handler)
    source = IngestionSource("agent", "chat-1", "story.txt")

    stored = await engine._stored_points(cat, source)
    assert stored is not None and stored > 0
    assert handler.reads[0]["collection"] == EPISODIC
    assert handler.reads[0]["metadata"] == {"source": "story.txt", "chat_id": "chat-1"}


async def test_stored_points_store_failure_returns_none_and_does_not_force_reprocessing():
    handler = PagingHandler(fail="points")
    cat = SimpleNamespace(agent_key="agent", vector_memory_handler=handler)
    source = IngestionSource("agent", None, "story.txt")
    assert await engine._stored_points(cat, source) is None

    diary = {"embedding": {"state": engine.STATE_COMPLETE, "tag": "e", "finished_at": 1.0}}
    forced = await engine.store_grounded_freshness([], {}, diary, cat, source)
    assert forced is False
    assert diary == {"embedding": {"state": engine.STATE_COMPLETE, "tag": "e", "finished_at": 1.0}}


async def test_stored_points_empty_forces_producing_phases():
    handler = PagingHandler(points=[])
    cat = SimpleNamespace(agent_key="agent", vector_memory_handler=handler)
    source = IngestionSource("agent", None, "story.txt")
    diary = {
        "parsing_chunking": {"state": engine.STATE_COMPLETE, "tag": "p", "finished_at": 1.0},
        "embedding": {"state": engine.STATE_COMPLETE, "tag": "e", "finished_at": 2.0},
    }

    assert await engine.store_grounded_freshness([], {}, diary, cat, source) is True
    assert "parsing_chunking" not in diary and "embedding" not in diary


async def test_has_points_true_and_false():
    present = PagingHandler(points=[point("story.txt", 0)])
    ccat = SimpleNamespace(vector_memory_handler=present)
    assert await crud_ingestions._has_points(ccat, "agent", None, "story.txt") is True
    assert present.reads[0]["metadata"] == {"source": "story.txt"}
    assert present.reads[0]["with_vectors"] is False

    empty = PagingHandler(points=[])
    ccat = SimpleNamespace(vector_memory_handler=empty)
    assert await crud_ingestions._has_points(ccat, "agent", None, "story.txt") is False


async def test_canonical_urls_returns_sources_of_the_scope():
    handler = PagingHandler(web_points=[
        web_point("https://a.org/one"),
        web_point("https://b.org/two"),
        web_point("https://c.org/chat", chat_id="chat-1"),
        PointStruct(id="f" * 32, vector=[], payload={"metadata": {"chat_id": None}}),
    ])
    ccat = SimpleNamespace(vector_memory_handler=handler)

    assert await crud_ingestions._canonical_urls(ccat, COLLECTION, None) == {
        "https://a.org/one", "https://b.org/two",
    }
    assert await crud_ingestions._canonical_urls(ccat, COLLECTION, "chat-1") == {"https://c.org/chat"}


async def test_canonical_urls_store_failure_returns_none_and_purges_nothing(monkeypatch):
    handler = PagingHandler(fail="web")
    ccat = SimpleNamespace(vector_memory_handler=handler)
    assert await crud_ingestions._canonical_urls(ccat, COLLECTION, None) is None

    row = {"source": "https://a.org/one", "chat_id": None, "type": "url", "status": "completed"}
    deleted = []

    async def list_statuses(agent_id, chat_id=crud_ingestions.ALL_SCOPES):
        return [row]

    async def delete_status(agent_id, chat_id, source):
        deleted.append((agent_id, chat_id, source))

    monkeypatch.setattr(crud_ingestions, "list_statuses", list_statuses)
    monkeypatch.setattr(crud_ingestions, "delete_status", delete_status)

    assert await crud_ingestions.reconcile_statuses("agent", ccat) == []
    assert deleted == []


async def test_canonical_urls_falls_back_for_a_handler_without_paging():
    handler = LegacyWebHandler([web_point("https://a.org/one"), web_point("https://b.org/two")])
    ccat = SimpleNamespace(vector_memory_handler=handler)

    assert await crud_ingestions._canonical_urls(ccat, COLLECTION, None) == {
        "https://a.org/one", "https://b.org/two",
    }
    assert handler.calls == 1


@pytest.fixture
def reingest_env(monkeypatch):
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

    file_manager = FakeFileManager()
    cat = SimpleNamespace(agent_key="agent", file_manager=file_manager)
    return SimpleNamespace(store=store, cat=cat, file_manager=file_manager, monkeypatch=monkeypatch)


async def test_reingest_lost_file_raises_source_not_kept_and_writes_error_row(reingest_env):
    with pytest.raises(SourceNotKept):
        await RabbitHole().reingest_source(reingest_env.cat, "lost.txt")

    row = await reingest_env.store.get_status("agent", None, "lost.txt")
    assert row is not None
    assert row["status"] == "error" and row["phase"] is None and row["error"] == ERROR
    assert row["type"] == "file" and len(reingest_env.store.rows) == 1


async def test_reingest_kept_uploaded_file_completes(reingest_env):
    reingest_env.file_manager.files[("agent", "story.txt")] = b"kept"

    result = await RabbitHole().reingest_source(reingest_env.cat, "story.txt")

    assert result == {"status": "completed"}
    assert reingest_env.store.rows == {}


async def test_reingest_kept_rabbithole_source_completes(reingest_env):
    reingest_env.file_manager.files[("agent", chunks._name("story.txt", ".source"))] = b"kept"

    result = await RabbitHole().reingest_source(reingest_env.cat, "story.txt")

    assert result == {"status": "completed"}
    assert reingest_env.store.rows == {}


async def test_reingest_url_without_kept_bytes_completes(reingest_env):
    result = await RabbitHole().reingest_source(reingest_env.cat, "https://x.org/page")

    assert result == {"status": "completed"}
    assert reingest_env.store.rows == {}


@pytest.fixture
def adopt_env(monkeypatch):
    store = RowStore()
    monkeypatch.setattr(crud_ingestions, "get_status", store.get_status)
    monkeypatch.setattr(crud_ingestions, "create_status", store.create_status)
    return store


def adopt_rabbit_hole(handler, file_manager):
    rabbit_hole = RabbitHole()
    rabbit_hole.cat = SimpleNamespace(
        agent_key="agent", vector_memory_handler=handler, file_manager=file_manager,
    )
    rabbit_hole.stray = None
    return rabbit_hole


async def test_adopt_shared_metadata_and_content_type_on_a_multi_page_fixture(adopt_env, monkeypatch):
    monkeypatch.setenv("CAT_INGESTION_POINT_BATCH_SIZE", "2")
    points = [
        point("legacy.md", 0, author="alice", page=1, chunk_index=0, when=123.0),
        point("legacy.md", 1, author="alice", page=2, chunk_index=1, when=123.0),
        point("legacy.md", 2, author="alice", page=3, chunk_index=2, when=123.0),
        point("legacy.md", 3, author="alice", page=4, chunk_index=3, when=123.0),
    ]
    handler = PagingHandler(points=points)
    file_manager = FakeFileManager({("agent", "legacy.md"): b"plain text bytes"})
    rabbit_hole = adopt_rabbit_hole(handler, file_manager)
    source = IngestionSource("agent", None, "legacy.md")

    assert await rabbit_hole._adopt(source, require_points=True) is True

    row = await adopt_env.get_status("agent", None, "legacy.md")
    assert row["metadata"] == {"author": "alice"}
    assert row["content_type"] == "text/markdown"
    assert row["status"] == "uploaded"


async def test_adopt_require_points_false_adopts_without_points(adopt_env):
    handler = PagingHandler(points=[])
    file_manager = FakeFileManager({("agent", "legacy.txt"): b"plain text"})
    rabbit_hole = adopt_rabbit_hole(handler, file_manager)
    source = IngestionSource("agent", None, "legacy.txt")

    assert await rabbit_hole._adopt(source, require_points=False) is True
    row = await adopt_env.get_status("agent", None, "legacy.txt")
    assert row["metadata"] == {} and row["content_type"] == "text/plain"


async def test_adopt_require_points_true_rejects_an_empty_store(adopt_env):
    handler = PagingHandler(points=[])
    file_manager = FakeFileManager({("agent", "legacy.txt"): b"plain text"})
    rabbit_hole = adopt_rabbit_hole(handler, file_manager)
    source = IngestionSource("agent", None, "legacy.txt")

    assert await rabbit_hole._adopt(source, require_points=True) is False
    assert await adopt_env.get_status("agent", None, "legacy.txt") is None


async def test_adopt_file_not_kept_is_not_adopted(adopt_env):
    handler = PagingHandler(points=[point("legacy.txt", 0)])
    file_manager = FakeFileManager()
    rabbit_hole = adopt_rabbit_hole(handler, file_manager)
    source = IngestionSource("agent", None, "legacy.txt")

    assert await rabbit_hole._adopt(source, require_points=True) is False
    assert handler.reads == []


# --- new behavior proofs (fail on the unchanged code) -------------------------------------------------------------

async def test_stored_points_reads_with_limit_one():
    handler = PagingHandler(points=[point("story.txt", 0), point("story.txt", 1), point("story.txt", 2)])
    cat = SimpleNamespace(agent_key="agent", vector_memory_handler=handler)
    source = IngestionSource("agent", None, "story.txt")

    assert await engine._stored_points(cat, source) == 1
    assert handler.reads[0]["limit"] == 1


async def test_has_points_reads_with_limit_one():
    handler = PagingHandler(points=[point("story.txt", 0), point("story.txt", 1)])
    ccat = SimpleNamespace(vector_memory_handler=handler)

    assert await crud_ingestions._has_points(ccat, "agent", None, "story.txt") is True
    assert handler.reads[0]["limit"] == 1


async def test_canonical_urls_pages_with_a_finite_limit(monkeypatch):
    monkeypatch.setenv("CAT_INGESTION_POINT_BATCH_SIZE", "2")
    handler = PagingHandler(web_points=[
        web_point("https://a.org/one"),
        web_point("https://b.org/two"),
        web_point("https://c.org/three"),
        web_point("https://d.org/four"),
        web_point("https://e.org/five"),
    ])
    ccat = SimpleNamespace(vector_memory_handler=handler)

    assert await crud_ingestions._canonical_urls(ccat, COLLECTION, None) == {
        "https://a.org/one", "https://b.org/two", "https://c.org/three",
        "https://d.org/four", "https://e.org/five",
    }
    assert [read["limit"] for read in handler.web_reads] == [2, 2, 2]
    assert [read["offset"] for read in handler.web_reads] == [None, "2", "4"]


async def test_source_bytes_kept_checks_existence_without_reading_bytes():
    uploaded = FakeFileManager({("agent", "story.txt"): b"x" * 1024})
    assert chunks.source_bytes_kept(uploaded, "agent", None, "story.txt") is True
    assert uploaded.read_calls == []

    kept = FakeFileManager({("agent", chunks._name("story.txt", ".source")): b"x" * 1024})
    assert chunks.source_bytes_kept(kept, "agent", None, "story.txt") is True
    assert kept.read_calls == []

    missing = FakeFileManager()
    assert chunks.source_bytes_kept(missing, "agent", None, "story.txt") is False
    assert missing.read_calls == []

    url_kept = FakeFileManager({("agent", chunks._name("https://x.org/page", ".source")): b"x"})
    assert chunks.source_bytes_kept(url_kept, "agent", None, "https://x.org/page") is True
    assert url_kept.read_calls == []

    url_missing = FakeFileManager()
    assert chunks.source_bytes_kept(url_missing, "agent", None, "https://x.org/page") is False
    assert url_missing.read_calls == []


async def test_reingest_large_kept_file_never_reads_source_bytes(reingest_env):
    reingest_env.file_manager.files[("agent", "large.bin")] = b"x" * (1024 * 1024)

    result = await RabbitHole().reingest_source(reingest_env.cat, "large.bin")

    assert result == {"status": "completed"}
    assert reingest_env.file_manager.read_calls == []
    assert reingest_env.file_manager.exists_calls == [("large.bin", "agent")]


async def test_reingest_lost_file_never_reads_source_bytes(reingest_env):
    with pytest.raises(SourceNotKept):
        await RabbitHole().reingest_source(reingest_env.cat, "lost.txt")

    assert reingest_env.file_manager.read_calls == []
    assert reingest_env.file_manager.exists_calls == [
        ("lost.txt", "agent"), (chunks._name("lost.txt", ".source"), "agent"),
    ]


async def test_adopt_pages_points_with_a_finite_limit(adopt_env, monkeypatch):
    monkeypatch.setenv("CAT_INGESTION_POINT_BATCH_SIZE", "2")
    points = [
        point("legacy.md", 0, author="alice", page=1, chunk_index=0, when=123.0),
        point("legacy.md", 1, author="alice", page=2, chunk_index=1, when=123.0),
        point("legacy.md", 2, author="alice", page=3, chunk_index=2, when=123.0),
        point("legacy.md", 3, author="alice", page=4, chunk_index=3, when=123.0),
    ]
    handler = PagingHandler(points=points)
    file_manager = FakeFileManager({("agent", "legacy.md"): b"plain text bytes"})
    rabbit_hole = adopt_rabbit_hole(handler, file_manager)
    source = IngestionSource("agent", None, "legacy.md")

    assert await rabbit_hole._adopt(source, require_points=True) is True

    assert [read["limit"] for read in handler.reads] == [2, 2]
    assert [read["offset"] for read in handler.reads] == [None, "2"]
    row = await adopt_env.get_status("agent", None, "legacy.md")
    assert row["metadata"] == {"author": "alice"}
    assert row["content_type"] == "text/markdown"
