"""Content-hash dedup of the ingestion phases, per phase.

When a source's bytes are identical to a source already processed with the same phase inputs, the phase copies the
donor's artifacts instead of running its (expensive) body: ``parsing_chunking`` copies the chunks and images, ``embedding``
copies the vector points. The reuse key of a phase folds in the keys of the phases it depends on, so a change of the
chunker invalidates parsing (and embedding), and a change of the embedder invalidates only embedding.

These are unit tests of ``engine.run_phase`` with a real ``LocalFileManager`` (the test one, under ``tests/data/storage``),
a parser spy and a pass-through plugin manager, plus integration tests of the two built-in phases through a real
``CheshireCat``. The donor index lives in Redis: the suite's dedicated test DB (``tests/conftest.py`` forces
``CAT_REDIS_DB=1``), and every test cleans the keys it could touch.
"""
from io import BytesIO
from types import SimpleNamespace
from uuid import uuid4

import hashlib
import os
import pytest
from langchain_core.documents import Document

from cat.core_plugins.base_plugin.file_managers.custom import LocalFileManager
from cat.db.cruds import ingestions as crud_ingestions
from cat.db.database import get_async_db
from cat.looking_glass import CheshireCat
from cat.rabbit_hole import RabbitHole, chunks, engine
from cat.rabbit_hole import phases as phases_module
from cat.rabbit_hole.phases import EmbeddingPhase, IngestionSource, ParsingChunkingPhase, ReuseDonor
from cat.services.memory.models import PointStruct, VectorMemoryType

BYTES = b"the same bytes, parsed once " * 60
FILE_HASH = hashlib.sha256(BYTES).hexdigest()
TEXT = b"the same bytes, embedded once " * 60


class PassThroughPluginManager:
    """The only hooks the built-in phases call: they return their value untouched."""

    async def execute_hook(self, name, value, *args, caller=None):
        if name == "rabbithole_converts_source_to_pdf":
            return None
        return value


class FakeCat:
    def __init__(self, agent_key, file_manager):
        self.agent_key = agent_key
        self.file_manager = file_manager
        self.plugin_manager = PassThroughPluginManager()

    async def file_handlers(self):
        return {}


async def _clean_donors():
    db = get_async_db()
    keys = [key async for key in db.scan_iter(f"{engine.REUSE_DONOR_PREFIX}*")]
    if keys:
        await db.delete(*keys)


@pytest.fixture
async def env(monkeypatch):
    await _clean_donors()
    agent = f"agent-{uuid4().hex}"
    file_manager = LocalFileManager()
    cat = FakeCat(agent, file_manager)
    rabbit_hole = RabbitHole()
    rabbit_hole.cat = cat
    rabbit_hole.stray = None
    calls = {"parse": 0}

    async def fake_parse(self, source, file_bytes, content_type, transaction=None):
        calls["parse"] += 1
        return (
            [Document(page_content=f"{source}-0", metadata={"page": 0}),
             Document(page_content=f"{source}-1", metadata={"page": 1})],
            [{"image_bytes": b"\x89PNG"}],
        )

    monkeypatch.setattr(RabbitHole, "_parse_to_docs", fake_parse)

    # The chunker settings come from RedisJSON in production: on a plain Redis (as the local test one) that command is
    # missing. A constant settings value keeps the reuse key deterministic and lets the formula itself stay untouched.
    async def fake_service_settings(key_id, category):
        return {"name": "test-chunker", "value": {}}

    monkeypatch.setattr(phases_module, "service_settings", fake_service_settings)

    async def get_status(agent_id, chat_id, source):
        return {"metadata": {}}

    monkeypatch.setattr(crud_ingestions, "get_status", get_status)

    phase = ParsingChunkingPhase(rabbit_hole)

    async def run(name, data=BYTES, chat_id=None):
        file_manager.write_file(data, name, chunks.owner_folder(agent, chat_id))
        source = IngestionSource(agent, chat_id, name)
        return await engine.run_phase(phase, source, cat)

    async def key_for(name, data=BYTES, chat_id=None):
        """The donor key the phase computes for ``name`` with ``data`` (the key does not include the name)."""
        file_manager.write_file(data, name, chunks.owner_folder(agent, chat_id))
        reuse_key = await phase.reuse_key(IngestionSource(agent, chat_id, name), cat)
        return engine.donor_key(phase, reuse_key)

    # the default sources are ``.pdf``: their content type is the one ``mimetypes`` guesses
    key = await key_for("probe.pdf")

    try:
        yield SimpleNamespace(
            rabbit_hole=rabbit_hole, cat=cat, file_manager=file_manager, agent=agent, calls=calls,
            run=run, key=key, key_for=key_for, phase=phase, db=get_async_db(),
        )
    finally:
        await _clean_donors()


async def _json_value(db, key):
    """Read a RedisJSON object unwrapped from the JSONPath ``$`` one-element list (None when missing)."""
    raw = await db.json().get(key, "$")
    if raw is None:
        return None
    value = raw[0] if isinstance(raw, list) and len(raw) == 1 else raw
    return value if isinstance(value, dict) else None


async def test_a_cache_hit_copies_the_donor_without_parsing(env):
    # prime the cache: the donor is parsed, its index written (the copy keeps reference image entries, no bytes)
    key = await env.key_for("probe.txt")
    assert (await env.run("donor.txt")).status == "done"
    assert env.calls["parse"] == 1
    donor_docs, _ = chunks.read_chunks(env.file_manager, env.agent, None, "donor.txt")

    env.calls["parse"] = 0
    result = await env.run("copy.txt")

    assert result.status == "done"
    assert env.calls["parse"] == 0, "a cache hit must not call the parser"
    assert result.processed == len(donor_docs)

    docs, images = chunks.read_chunks(env.file_manager, env.agent, None, "copy.txt")
    assert [d.page_content for d in docs] == [d.page_content for d in donor_docs]
    assert all(d.metadata["source"] == "copy.txt" for d in docs)
    assert all(d.metadata["hash"] == FILE_HASH for d in docs)
    assert images[0]["image_bytes"] == b"\x89PNG", "the donor's images are rewritten for the new source"
    donor = await _json_value(env.db, key)
    assert donor is not None and isinstance(donor.get("created_at"), float)
    assert all(d.metadata.get("_reuse_origin_at") == donor["created_at"] for d in docs)
    assert all(d.metadata.get("_reuse_origin_key") for d in docs)

    pending = env.rabbit_hole._pending_chunks
    assert pending is not None and pending[0] == "copy.txt"
    assert pending[2] == [{}]
    assert all("image_bytes" not in entry and "image_base64" not in entry for entry in pending[2])
    assert pending[3] is None


async def test_a_cache_miss_parses_and_registers_the_donor(env):
    result = await env.run("solo.pdf")

    assert result.status == "done"
    assert env.calls["parse"] == 1
    donor = await _json_value(env.db, env.key)
    assert donor is not None, "a parsed source is registered as a donor for identical bytes"
    assert donor["source"] == "solo.pdf"
    assert donor["agent"] == env.agent
    assert isinstance(donor.get("created_at"), float)


async def test_a_stale_donor_is_treated_as_a_miss(env):
    # an index entry pointing at a source whose .rabbithole is gone (the artifact is what is missing)
    await env.db.set(env.key, '{"agent": "someone", "chat_id": null, "source": "ghost.pdf"}')

    result = await env.run("fresh.pdf")

    assert result.status == "done"
    assert env.calls["parse"] == 1, "a stale donor must fall through to the parser"
    docs, _ = chunks.read_chunks(env.file_manager, env.agent, None, "fresh.pdf")
    assert docs and all(d.metadata["source"] == "fresh.pdf" for d in docs)
    donor = await _json_value(env.db, env.key)
    assert donor is not None and donor["source"] == "fresh.pdf", "the miss re-registers the current source"


async def test_a_stale_hash_is_a_miss_not_a_wrong_copy(env):
    # a donor parsed from bytes X records (reuse key of X) -> donorX
    assert (await env.run("donorX.pdf")).status == "done"

    # donorX is re-ingested with different bytes Y: its chunks are overwritten, the key of Y is registered, but the
    # key of X is left behind pointing at donorX
    env.calls["parse"] = 0
    other = b"different content for the donor " * 30
    assert (await env.run("donorX.pdf", data=other)).status == "done"
    assert env.calls["parse"] == 1

    # a source with the ORIGINAL bytes X must not copy donorX's Y chunks: the hash check turns it into a miss
    env.calls["parse"] = 0
    result = await env.run("later.pdf")

    assert result.status == "done"
    assert env.calls["parse"] == 1, "the stale X entry is a miss, never a wrong copy"
    docs, _ = chunks.read_chunks(env.file_manager, env.agent, None, "later.pdf")
    assert docs[0].page_content == "later.pdf-0", "parsed fresh, not the donor's overwritten chunks"


async def test_a_different_content_type_does_not_share_the_donor(env):
    assert (await env.run("same.pdf")).status == "done"

    env.calls["parse"] = 0
    assert (await env.run("same.txt")).status == "done"
    assert env.calls["parse"] == 1, "a different content type has its own key: no reuse"

    assert await _json_value(env.db, await env.key_for("probe.pdf")) is not None
    assert await _json_value(env.db, await env.key_for("probe.txt")) is not None


async def test_deleting_a_source_drops_the_index_entry_pointing_at_it(env):
    assert (await env.run("gone.pdf")).status == "done"
    assert await _json_value(env.db, env.key) is not None

    await engine.forget_phase_donors(env.phase, IngestionSource(env.agent, None, "gone.pdf"))

    assert await _json_value(env.db, env.key) is None, "the index entry of the deleted source is removed"


# --- the embedding phase, through a real CheshireCat -------------------------------------------------------------


@pytest.fixture
def files(monkeypatch):
    """Every CheshireCat of the test keeps its files (the default file manager of the tests keeps none)."""
    local = LocalFileManager()
    monkeypatch.setattr(CheshireCat, "file_manager", property(lambda self: local, lambda self, value: None))
    return local


@pytest.fixture
def embeds(monkeypatch):
    """The sources whose chunks were actually embedded (a copy bypasses the embedder)."""
    calls = []
    real = RabbitHole._iter_embed_document_batches

    async def counting(self, docs, source, *args, **kwargs):
        calls.append(source)
        async for batch in real(self, docs, source, *args, **kwargs):
            yield batch

    monkeypatch.setattr(RabbitHole, "_iter_embed_document_batches", counting)
    return calls


@pytest.fixture
def embedder_name(monkeypatch):
    """The name of the embedder in the material settings: changing it is a change of the embedder."""
    current = {"name": "embedder-1"}
    real = phases_module.service_settings

    async def service_settings(key_id, category):
        return {"name": current["name"]} if category == "embedder" else await real(key_id, category)

    monkeypatch.setattr(phases_module, "service_settings", service_settings)
    return current


async def ingest(cat, name, data=TEXT):
    return await cat.rabbit_hole.ingest_file(
        cat=cat, file=BytesIO(data), metadata={}, filename=name, content_type="text/plain",
    )


async def points_of(cat, name):
    points, _ = await cat.vector_memory_handler.get_all_tenant_points(
        str(VectorMemoryType.DECLARATIVE), metadata={"source": name}, with_vectors=False,
    )
    return points


async def test_the_embedding_of_the_same_bytes_is_copied(cheshire_cat, files, embeds):
    assert (await ingest(cheshire_cat, "a.txt"))["status"] == "completed"
    assert embeds == ["a.txt"]
    embeds.clear()

    row = await ingest(cheshire_cat, "b.txt")

    assert row["status"] == "completed"
    assert embeds == [], "the vectors of an identical source are copied, not computed again"
    a_points, b_points = await points_of(cheshire_cat, "a.txt"), await points_of(cheshire_cat, "b.txt")
    assert b_points and len(b_points) == len(a_points)
    assert all(point.payload["metadata"]["source"] == "b.txt" for point in b_points)
    assert {point.id for point in a_points}.isdisjoint({point.id for point in b_points}), "the copies get fresh ids"


async def test_a_different_embedder_embeds_again(cheshire_cat, files, embeds, embedder_name):
    assert (await ingest(cheshire_cat, "a.txt"))["status"] == "completed"
    embeds.clear()

    embedder_name["name"] = "embedder-2"
    row = await ingest(cheshire_cat, "b.txt")

    assert row["status"] == "completed"
    assert embeds == ["b.txt"], "a different embedder cannot reuse the vectors"
    assert await points_of(cheshire_cat, "b.txt")


async def test_the_embedding_copy_saves_the_copies_own_image_files(monkeypatch):
    agent = f"agent-{uuid4().hex}"
    file_manager = LocalFileManager()
    image_bytes = b"\xff\xd8\xff\xe0content-reuse-image"
    digest = hashlib.sha256(image_bytes).hexdigest()[:8]
    donor_name, copy_name = "donor.pdf", "copy.pdf"
    donor_image_file = f"donor_img_0_{digest}.jpg"
    copy_image_file = f"copy_img_0_{digest}.jpg"
    saved = []

    class FakeVectorHandler:
        def __init__(self):
            self.collections = {}

        async def get_all_tenant_points(self, collection_name, metadata=None, with_vectors=True, **kwargs):
            points = self.collections.get(collection_name, [])
            if metadata:
                points = [
                    point for point in points
                    if all(
                        ((point.payload or {}).get("metadata") or {}).get(key) == value
                        for key, value in metadata.items()
                    )
                ]
            return list(points), None

        async def add_points_to_tenant(self, collection_name, points):
            self.collections.setdefault(collection_name, []).extend(points)

        async def delete_tenant_points_by_ids(self, collection_name, ids):
            ids = set(ids)
            self.collections[collection_name] = [
                point for point in self.collections.get(collection_name, [])
                if point.id not in ids
            ]

    class FakeCat:
        def __init__(self):
            self.agent_key = agent
            self.file_manager = file_manager
            self.vector_memory_handler = FakeVectorHandler()
            self.plugin_manager = PassThroughPluginManager()

        async def save_file(self, file_bytes, content_type, source, chat_id=None):
            saved.append((source, chat_id))
            folder = agent if chat_id is None else os.path.join(agent, chat_id)
            file_manager.write_file(file_bytes, source, folder)

    cat = FakeCat()
    rabbit_hole = RabbitHole()
    rabbit_hole.cat = cat
    rabbit_hole.stray = None
    phase = EmbeddingPhase(rabbit_hole)
    collection = str(VectorMemoryType.DECLARATIVE)
    folder = chunks.owner_folder(agent, None)

    # The donor's saved image file and the copy's stored chunks (with the extracted image).
    file_manager.write_file(image_bytes, donor_image_file, folder)
    chunks.write_chunks(
        file_manager, agent, None, copy_name,
        [Document(page_content="chunk", metadata={"hash": FILE_HASH, "source": copy_name})],
        [{"image_bytes": image_bytes, "image_mime_type": "image/jpeg"}],
    )

    def fail_read_chunks(*args, **kwargs):
        raise AssertionError("embedding copy must not load all images via read_chunks")

    monkeypatch.setattr(chunks, "read_chunks", fail_read_chunks)
    reads = []
    real_read_image_bytes = getattr(chunks, "read_image_bytes", None)
    if real_read_image_bytes is not None:
        def tracked_read_image_bytes(*args, **kwargs):
            reads.append(args[-1])
            return real_read_image_bytes(*args, **kwargs)

        monkeypatch.setattr(chunks, "read_image_bytes", tracked_read_image_bytes)

    donor_points = [
        PointStruct(
            id=uuid4().hex, vector=[0.1] * 4,
            payload={
                "page_content": f"[Image] {donor_name}",
                "metadata": {
                    "source": donor_name, "hash": FILE_HASH, "image": True, "image_file": donor_image_file,
                },
            },
        ),
        PointStruct(
            id=uuid4().hex, vector=[0.2] * 4,
            payload={
                "page_content": f"[Image] {donor_name}",
                "metadata": {
                    "source": donor_name, "hash": FILE_HASH, "image": True, "image_file": donor_name,
                },
            },
        ),
    ]
    cat.vector_memory_handler.collections[collection] = list(donor_points)

    result = await phase.copy(
        ReuseDonor(agent, None, donor_name), IngestionSource(agent, None, copy_name), cat,
    )

    assert result is not None and result.status == "done"
    assert saved == [(copy_image_file, None)], "only the derived image is saved, under the copy's own name"
    assert reads == [0], "the copy reads the referenced image one at a time from .rabbithole"
    assert file_manager.read_file(copy_image_file, folder) == image_bytes
    assert file_manager.read_file(donor_image_file, folder) == image_bytes, "the donor's file stays"
    copy_points, _ = await cat.vector_memory_handler.get_all_tenant_points(
        collection, metadata={"source": copy_name}, with_vectors=True,
    )
    by_file = {point.payload["metadata"]["image_file"]: point for point in copy_points}
    assert set(by_file) == {copy_image_file, copy_name}
    assert by_file[copy_image_file].payload["page_content"] == f"[Image] {copy_name}"
    assert by_file[copy_name].payload["page_content"] == f"[Image] {copy_name}"
    assert all(point.payload["metadata"]["source"] == copy_name for point in copy_points)


async def test_embedding_copy_crosses_agents_when_the_reuse_key_matches():
    donor_agent, source_agent = f"donor-{uuid4().hex}", f"source-{uuid4().hex}"
    donor_name, copy_name = "donor.pdf", "copy.pdf"

    class FakeHandler:
        def __init__(self):
            self.points = {}

        async def get_all_tenant_points(self, collection_name, metadata=None, with_vectors=True, **kwargs):
            points = self.points.get(collection_name, [])
            if metadata:
                points = [
                    point for point in points
                    if all(
                        ((point.payload or {}).get("metadata") or {}).get(key) == value
                        for key, value in metadata.items()
                    )
                ]
            return list(points), None

        async def add_points_to_tenant(self, collection_name, points):
            self.points.setdefault(collection_name, []).extend(points)

        async def delete_tenant_points_by_ids(self, collection_name, ids):
            ids = set(ids)
            self.points[collection_name] = [
                point for point in self.points.get(collection_name, []) if point.id not in ids
            ]

    class Lizard:
        async def get_cheshire_cat(self, agent_id):
            assert agent_id == donor_agent
            return donor_cat

    collection = str(VectorMemoryType.DECLARATIVE)
    donor_handler, source_handler = FakeHandler(), FakeHandler()
    vector = [0.1, 0.2, 0.3, 0.4]
    donor_point = PointStruct(
        id=uuid4().hex, vector=vector,
        payload={"page_content": "chunk", "metadata": {"source": donor_name, "hash": FILE_HASH}},
    )
    donor_handler.points[collection] = [donor_point]
    donor_cat = SimpleNamespace(agent_key=donor_agent, vector_memory_handler=donor_handler)
    source_cat = SimpleNamespace(
        agent_key=source_agent, vector_memory_handler=source_handler, lizard=Lizard(),
        plugin_manager=PassThroughPluginManager(),
    )
    rabbit_hole = RabbitHole()
    rabbit_hole.cat = source_cat
    rabbit_hole._pending_chunks = (
        copy_name,
        [Document(page_content="chunk", metadata={"source": copy_name, "hash": FILE_HASH})],
        [],
        None,
    )
    phase = EmbeddingPhase(rabbit_hole)

    result = await phase.copy(
        ReuseDonor(donor_agent, None, donor_name), IngestionSource(source_agent, None, copy_name), source_cat,
    )

    assert result is not None and result.status == "done"
    copied = source_handler.points[collection]
    assert len(copied) == 1 and copied[0].id != donor_point.id
    assert copied[0].vector == vector
    assert copied[0].payload["metadata"]["source"] == copy_name
    assert donor_handler.points[collection] == [donor_point], "the donor's points stay untouched"


async def test_embedding_copy_keeps_the_donor_cat_alive_while_reading_its_points():
    donor_agent, source_agent = f"donor-{uuid4().hex}", f"source-{uuid4().hex}"
    donor_name, copy_name = "donor.pdf", "copy.pdf"

    class ClosingHandler:
        """A handler that fails once closed, like GraphRAGHandler after close()."""

        def __init__(self):
            self.closed = False
            self.points = {}

        async def get_all_tenant_points(self, collection_name, metadata=None, with_vectors=True, **kwargs):
            if self.closed:
                raise RuntimeError("Neo4j driver not initialized")
            points = self.points.get(collection_name, [])
            if metadata:
                points = [
                    point for point in points
                    if all(
                        ((point.payload or {}).get("metadata") or {}).get(key) == value
                        for key, value in metadata.items()
                    )
                ]
            return list(points), None

        async def add_points_to_tenant(self, collection_name, points):
            self.points.setdefault(collection_name, []).extend(points)

        async def delete_tenant_points_by_ids(self, collection_name, ids):
            ids = set(ids)
            self.points[collection_name] = [
                point for point in self.points.get(collection_name, []) if point.id not in ids
            ]

    class DonorCat:
        """A donor cat whose finalizer closes its handler, like CheshireCat.__del__ -> shutdown()."""

        def __init__(self, handler):
            self.agent_key = donor_agent
            self.vector_memory_handler = handler

        def __del__(self):
            self.vector_memory_handler.closed = True

    class Lizard:
        async def get_cheshire_cat(self, agent_id):
            assert agent_id == donor_agent
            # The only reference to the donor cat: dropping it here triggers __del__ immediately.
            return DonorCat(donor_handler)

    collection = str(VectorMemoryType.DECLARATIVE)
    donor_handler, source_handler = ClosingHandler(), ClosingHandler()
    vector = [0.1, 0.2, 0.3, 0.4]
    donor_point = PointStruct(
        id=uuid4().hex, vector=vector,
        payload={"page_content": "chunk", "metadata": {"source": donor_name, "hash": FILE_HASH}},
    )
    donor_handler.points[collection] = [donor_point]
    source_cat = SimpleNamespace(
        agent_key=source_agent, vector_memory_handler=source_handler, lizard=Lizard(),
        plugin_manager=PassThroughPluginManager(),
    )
    rabbit_hole = RabbitHole()
    rabbit_hole.cat = source_cat
    rabbit_hole._pending_chunks = (
        copy_name,
        [Document(page_content="chunk", metadata={"source": copy_name, "hash": FILE_HASH})],
        [],
        None,
    )
    phase = EmbeddingPhase(rabbit_hole)

    result = await phase.copy(
        ReuseDonor(donor_agent, None, donor_name), IngestionSource(source_agent, None, copy_name), source_cat,
    )

    assert result is not None and result.status == "done"
    copied = source_handler.points[collection]
    assert len(copied) == 1 and copied[0].id != donor_point.id
    assert copied[0].vector == vector
    assert copied[0].payload["metadata"]["source"] == copy_name
    assert donor_handler.points[collection] == [donor_point], "the donor's points stay untouched"


async def test_embedding_copy_returns_none_when_the_same_agent_handler_is_missing():
    agent = f"agent-{uuid4().hex}"
    source_name = "copy.pdf"
    cat = SimpleNamespace(agent_key=agent, vector_memory_handler=None)
    rabbit_hole = RabbitHole()
    rabbit_hole.cat = cat
    rabbit_hole._pending_chunks = (
        source_name,
        [Document(page_content="chunk", metadata={"source": source_name, "hash": FILE_HASH})],
        [],
        None,
    )
    phase = EmbeddingPhase(rabbit_hole)

    result = await phase.copy(
        ReuseDonor(agent, None, "donor.pdf"), IngestionSource(agent, None, source_name), cat,
    )

    assert result is None
