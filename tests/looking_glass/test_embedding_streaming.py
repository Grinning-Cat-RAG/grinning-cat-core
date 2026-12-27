"""Streaming of the embedding phase: batched embed calls, incremental point writes and offset-safe old-point cleanup."""
from __future__ import annotations

import pytest
from langchain_core.documents import Document

from cat.db.cruds import ingestions as crud_ingestions
from cat.rabbit_hole import RabbitHole
from cat.rabbit_hole.phases import IngestionSource
from cat.services.memory.models import PointStruct, VectorMemoryType

COLLECTION = str(VectorMemoryType.DECLARATIVE)


def vector_for(text: str, size: int = 4) -> list[float]:
    """Deterministic vector of a text, shared by the spy embedder and the expected outputs."""
    return [float(len(text)), float(sum(ord(c) for c in text) % 1000), 0.5, 0.25]


class SpyEmbedder:
    """Deterministic embedder recording every call's texts; optionally fails on a given call number."""

    size = 4
    max_input_tokens = 1000
    name = "spy-embedder"

    def __init__(self, fail_on_call: int | None = None):
        self.calls: list[list[str]] = []
        self.fail_on_call = fail_on_call

    def embed_documents(self, texts):
        self.calls.append(list(texts))
        if self.fail_on_call is not None and len(self.calls) == self.fail_on_call:
            raise ConnectionError("embedder down")
        return [vector_for(text) for text in texts]


class FakeLizard:
    def __init__(self, embedder):
        self._embedder = embedder

    async def embedder(self):
        return self._embedder


class NumericSkipHandler:
    """Vector handler mimicking the GraphRAG one: points ordered by id, ``offset`` is a numeric skip and deleting
    points shifts the rows (so deleting while paging would skip points)."""

    def __init__(self, points=None):
        self.collections: dict[str, list[PointStruct]] = {}
        for collection, entries in (points or {}).items():
            self.collections[collection] = list(entries)
        self.reads: list[dict] = []
        self.upserts: list[list[PointStruct]] = []
        self.deletes: list[list] = []
        self.calls: list[tuple] = []

    def _matching(self, collection_name, metadata):
        points = sorted(self.collections.get(collection_name, []), key=lambda p: str(p.id))
        if metadata:
            points = [
                p for p in points
                if all(((p.payload or {}).get("metadata") or {}).get(k) == v for k, v in metadata.items())
            ]
        return points

    async def get_all_tenant_points(self, collection_name, limit=None, offset=None, metadata=None, with_vectors=True):
        self.reads.append({
            "collection": collection_name, "limit": limit, "offset": offset,
            "metadata": metadata, "with_vectors": with_vectors,
        })
        self.calls.append(("read", limit, offset))
        points = self._matching(collection_name, metadata)
        if limit is None:
            return list(points), None
        skip = int(offset) if offset and str(offset).isdigit() else 0
        page = points[skip:skip + limit]
        next_offset = str(skip + len(page)) if len(page) == limit else None
        return page, next_offset

    async def add_points_to_tenant(self, collection_name, points):
        self.upserts.append(list(points))
        self.calls.append(("upsert", len(points)))
        self.collections.setdefault(collection_name, []).extend(points)

    async def delete_tenant_points_by_ids(self, collection_name, points_ids):
        self.deletes.append(list(points_ids))
        self.calls.append(("delete", len(points_ids)))
        ids = set(points_ids)
        self.collections[collection_name] = [
            p for p in self.collections.get(collection_name, []) if p.id not in ids
        ]


class FakePluginManager:
    """Records hook calls; returns the configured image points for ``rabbithole_stores_image_points``."""

    def __init__(self, image_points=None):
        self.calls: list[tuple] = []
        self.image_points = list(image_points or [])

    async def execute_hook(self, name, *args, caller=None):
        self.calls.append((name, args, caller))
        if name == "rabbithole_stores_image_points":
            return list(self.image_points)
        return args[0]

    def calls_named(self, name):
        return [call for call in self.calls if call[0] == name]


class FakeCat:
    def __init__(self, embedder=None, handler=None, plugin_manager=None):
        self.agent_key = "agent"
        self.file_manager = None
        self.vector_memory_handler = handler or NumericSkipHandler()
        self.plugin_manager = plugin_manager or FakePluginManager()
        self.lizard = FakeLizard(embedder or SpyEmbedder())


def rabbit_hole(cat):
    rh = RabbitHole()
    rh.cat = cat
    rh.stray = None
    return rh


def docs_for(count: int, source: str = "doc.txt") -> list[Document]:
    return [
        Document(page_content=f"chunk {i} " + "x" * i, metadata={"source": source, "hash": "filehash"})
        for i in range(count)
    ]


def image_points_for(count: int) -> list[PointStruct]:
    return [
        PointStruct(
            id=f"image-{i}",
            vector=[0.5, 0.5, 0.5, 0.5],
            payload={
                "page_content": f"[Image] {i}",
                "metadata": {"source": "doc.txt", "hash": "filehash", "image": True, "image_file": f"image_{i}"},
            },
        )
        for i in range(count)
    ]


def old_points_for(count: int, source: str = "doc.txt") -> list[PointStruct]:
    return [
        PointStruct(
            id=f"old-{i:03d}",
            vector=[0.1, 0.1, 0.1, 0.1],
            payload={"page_content": f"old {i}", "metadata": {"source": source, "hash": "oldhash"}},
        )
        for i in range(count)
    ]


@pytest.fixture
def status(monkeypatch):
    async def get_status(agent_id, chat_id, source):
        return {"metadata": {}}

    monkeypatch.setattr(crud_ingestions, "get_status", get_status)


def pending(rh, docs, images=None, source="doc.txt"):
    rh._pending_chunks = (source, docs, list(images or []), None)


# --- baseline characterization (passes on the pre-streaming implementation) ---------------------------------------


async def test_baseline_embedding_characterization(monkeypatch, status):
    """Pins the observable output of the embedding phase before streaming: final points, vectors, payloads, the
    stored-points hook called once with all ids, and the ``store_documents`` return."""
    monkeypatch.setenv("CAT_INGESTION_EMBED_BATCH_SIZE", "2")
    monkeypatch.setenv("CAT_INGESTION_POINT_BATCH_SIZE", "2")
    embedder = SpyEmbedder()
    handler = NumericSkipHandler()
    plugin_manager = FakePluginManager(image_points=image_points_for(3))
    cat = FakeCat(embedder=embedder, handler=handler, plugin_manager=plugin_manager)
    rh = rabbit_hole(cat)
    docs = docs_for(5)
    pending(rh, docs, images=[{"image_mime_type": "image/png"}])

    result = await rh._embedding(IngestionSource("agent", None, "doc.txt"))

    assert result.status == "done" and result.processed == 8
    stored = handler.collections[COLLECTION]
    assert len(stored) == 8
    text_points = [p for p in stored if not (p.payload["metadata"] or {}).get("image")]
    image_points = [p for p in stored if (p.payload["metadata"] or {}).get("image")]
    assert [p.payload["page_content"] for p in text_points] == [d.page_content for d in docs]
    assert [p.vector for p in text_points] == [vector_for(d.page_content) for d in docs]
    assert [p.payload["metadata"] for p in text_points] == [d.metadata for d in docs]
    assert [p.id for p in image_points] == ["image-0", "image-1", "image-2"]
    assert [p.vector for p in image_points] == [[0.5, 0.5, 0.5, 0.5]] * 3

    stored_hook = plugin_manager.calls_named("after_rabbithole_stored_documents")
    assert len(stored_hook) == 1
    hook_source, hook_points = stored_hook[0][1]
    assert hook_source == "doc.txt"
    assert {p.id for p in hook_points} == {p.id for p in stored}
    assert len(hook_points) == 8

    # store_documents still returns every point and writes them in one call
    store_embedder = SpyEmbedder()
    store_handler = NumericSkipHandler()
    store_cat = FakeCat(embedder=store_embedder, handler=store_handler)
    store_rh = rabbit_hole(store_cat)
    store_docs = docs_for(5, source="stored.txt")
    returned = await store_rh.store_documents(
        docs=store_docs, source="stored.txt", file_hash="filehash", metadata={"tag": "t"},
    )
    assert len(returned) == 5
    assert [p.payload["page_content"] for p in returned] == [d.page_content for d in store_docs]
    assert [p.vector for p in returned] == [vector_for(d.page_content) for d in store_docs]
    assert len(store_handler.upserts) == 1 and len(store_handler.upserts[0]) == 5
    assert store_handler.collections[COLLECTION] == returned


# --- streaming behavior (failing-first before the implementation) -------------------------------------------------


async def test_embed_calls_are_bounded_by_embed_batch_size(monkeypatch, status):
    monkeypatch.setenv("CAT_INGESTION_EMBED_BATCH_SIZE", "2")
    monkeypatch.setenv("CAT_INGESTION_POINT_BATCH_SIZE", "2")
    embedder = SpyEmbedder()
    cat = FakeCat(embedder=embedder)
    rh = rabbit_hole(cat)
    pending(rh, docs_for(5))

    result = await rh._embedding(IngestionSource("agent", None, "doc.txt"))

    assert result.status == "done" and result.processed == 5
    assert [len(call) for call in embedder.calls] == [2, 2, 1]
    assert all(len(call) <= 2 for call in embedder.calls)


async def test_upsert_and_delete_calls_are_bounded_by_point_batch_size(monkeypatch, status):
    monkeypatch.setenv("CAT_INGESTION_EMBED_BATCH_SIZE", "2")
    monkeypatch.setenv("CAT_INGESTION_POINT_BATCH_SIZE", "2")
    handler = NumericSkipHandler({COLLECTION: old_points_for(5)})
    cat = FakeCat(handler=handler)
    rh = rabbit_hole(cat)
    pending(rh, docs_for(5))

    result = await rh._embedding(IngestionSource("agent", None, "doc.txt"))

    assert result.status == "done" and result.processed == 5
    assert [len(batch) for batch in handler.upserts] == [2, 2, 1]
    assert all(len(batch) <= 2 for batch in handler.upserts)
    assert [len(ids) for ids in handler.deletes] == [2, 2, 1]
    assert all(len(ids) <= 2 for ids in handler.deletes)
    remaining = handler.collections[COLLECTION]
    assert len(remaining) == 5 and all(not str(p.id).startswith("old-") for p in remaining)


async def test_old_point_reads_use_a_finite_limit_and_delete_after_scan(monkeypatch, status):
    monkeypatch.setenv("CAT_INGESTION_EMBED_BATCH_SIZE", "2")
    monkeypatch.setenv("CAT_INGESTION_POINT_BATCH_SIZE", "2")
    handler = NumericSkipHandler({COLLECTION: old_points_for(5)})
    cat = FakeCat(handler=handler)
    rh = rabbit_hole(cat)
    pending(rh, docs_for(3))

    result = await rh._embedding(IngestionSource("agent", None, "doc.txt"))

    assert result.status == "done"
    assert handler.reads, "the old points of the source must be read"
    assert all(read["limit"] == 2 for read in handler.reads)
    assert all(read["with_vectors"] is False for read in handler.reads)
    assert all(read["metadata"] == {"source": "doc.txt"} for read in handler.reads)
    kinds = [call[0] for call in handler.calls]
    assert kinds.index("delete") > max(i for i, kind in enumerate(kinds) if kind == "read")
    assert all(not str(p.id).startswith("old-") for p in handler.collections[COLLECTION])


async def test_numeric_skip_handler_would_skip_if_deleted_while_paging():
    """Sanity check of the fake: deleting a page while paging with a numeric skip skips the next rows."""
    handler = NumericSkipHandler({COLLECTION: old_points_for(5)})
    page, next_offset = await handler.get_all_tenant_points(COLLECTION, limit=2, offset=None)
    await handler.delete_tenant_points_by_ids(COLLECTION, [p.id for p in page])
    page2, _ = await handler.get_all_tenant_points(COLLECTION, limit=2, offset=next_offset)
    # old-002 and old-003 were skipped: after deleting old-000/old-001 the rows shifted and offset 2 lands on old-004
    assert [p.id for p in page2] == ["old-004"]


async def test_graphrag_numeric_skip_offset_does_not_skip_old_points(monkeypatch, status):
    monkeypatch.setenv("CAT_INGESTION_EMBED_BATCH_SIZE", "2")
    monkeypatch.setenv("CAT_INGESTION_POINT_BATCH_SIZE", "2")
    handler = NumericSkipHandler({COLLECTION: old_points_for(5)})
    cat = FakeCat(handler=handler)
    rh = rabbit_hole(cat)
    pending(rh, docs_for(3))

    result = await rh._embedding(IngestionSource("agent", None, "doc.txt"))

    assert result.status == "done"
    assert all(read["limit"] is not None for read in handler.reads)
    remaining_ids = {p.id for p in handler.collections[COLLECTION]}
    assert remaining_ids.isdisjoint({f"old-{i:03d}" for i in range(5)})
    assert len(remaining_ids) == 3


async def test_stored_points_hook_receives_lightweight_points_once_with_all_ids(monkeypatch, status):
    monkeypatch.setenv("CAT_INGESTION_EMBED_BATCH_SIZE", "2")
    monkeypatch.setenv("CAT_INGESTION_POINT_BATCH_SIZE", "2")
    plugin_manager = FakePluginManager(image_points=image_points_for(3))
    handler = NumericSkipHandler()
    cat = FakeCat(handler=handler, plugin_manager=plugin_manager)
    rh = rabbit_hole(cat)
    pending(rh, docs_for(5), images=[{"image_mime_type": "image/png"}])

    result = await rh._embedding(IngestionSource("agent", None, "doc.txt"))

    assert result.status == "done" and result.processed == 8
    stored = handler.collections[COLLECTION]
    stored_hook = plugin_manager.calls_named("after_rabbithole_stored_documents")
    assert len(stored_hook) == 1
    hook_source, hook_points = stored_hook[0][1]
    assert hook_source == "doc.txt"
    assert len(hook_points) == 8
    assert {p.id for p in hook_points} == {p.id for p in stored}
    assert all(p.vector == [] for p in hook_points)
    stored_by_id = {p.id: p for p in stored}
    for point in hook_points:
        assert point.payload == stored_by_id[point.id].payload


async def test_mid_batch_embedder_failure_leaves_old_points_and_retry_replaces_everything(monkeypatch, status):
    monkeypatch.setenv("CAT_INGESTION_EMBED_BATCH_SIZE", "2")
    monkeypatch.setenv("CAT_INGESTION_POINT_BATCH_SIZE", "2")
    old = old_points_for(4)
    handler = NumericSkipHandler({COLLECTION: old})
    embedder = SpyEmbedder(fail_on_call=2)
    plugin_manager = FakePluginManager()
    cat = FakeCat(embedder=embedder, handler=handler, plugin_manager=plugin_manager)
    rh = rabbit_hole(cat)
    docs = docs_for(5)
    pending(rh, docs)

    with pytest.raises(ConnectionError, match="embedder down"):
        await rh._embedding(IngestionSource("agent", None, "doc.txt"))

    # batch 1 was written, batch 2 failed: the old points are untouched and no delete ran
    assert handler.deletes == []
    ids_after_failure = {p.id for p in handler.collections[COLLECTION]}
    assert {p.id for p in old} <= ids_after_failure
    partial = ids_after_failure - {p.id for p in old}
    assert len(partial) == 2
    assert plugin_manager.calls_named("after_rabbithole_stored_documents") == []

    # retry with a working embedder: every point of the source is replaced (old and partial are stale)
    retry_embedder = SpyEmbedder()
    cat.lizard = FakeLizard(retry_embedder)
    result = await rh._embedding(IngestionSource("agent", None, "doc.txt"))

    assert result.status == "done" and result.processed == 5
    final_ids = {p.id for p in handler.collections[COLLECTION]}
    assert len(final_ids) == 5
    assert final_ids.isdisjoint(ids_after_failure)
    stored_hook = plugin_manager.calls_named("after_rabbithole_stored_documents")
    assert len(stored_hook) == 1
    assert {p.id for p in stored_hook[0][1][1]} == final_ids


async def test_image_hook_called_once_and_image_points_stored_in_bounded_slices(monkeypatch, status):
    monkeypatch.setenv("CAT_INGESTION_EMBED_BATCH_SIZE", "2")
    monkeypatch.setenv("CAT_INGESTION_POINT_BATCH_SIZE", "2")
    plugin_manager = FakePluginManager(image_points=image_points_for(3))
    handler = NumericSkipHandler()
    cat = FakeCat(handler=handler, plugin_manager=plugin_manager)
    rh = rabbit_hole(cat)
    images = [{"image_mime_type": "image/png"}, {"image_mime_type": "image/jpeg"}]
    pending(rh, docs_for(3), images=images)

    result = await rh._embedding(IngestionSource("agent", None, "doc.txt"))

    assert result.status == "done" and result.processed == 6
    image_hooks = plugin_manager.calls_named("rabbithole_stores_image_points")
    assert len(image_hooks) == 1
    seed, hook_images, hook_source, hook_source_bytes, hook_metadata, hook_hash, hook_chat_id = image_hooks[0][1]
    assert seed == []
    assert hook_images == images
    assert hook_source == "doc.txt"
    assert hook_source_bytes is None
    assert hook_metadata == {}
    assert hook_hash == "filehash"
    assert hook_chat_id is None
    assert [len(batch) for batch in handler.upserts] == [2, 1, 2, 1]
    assert all(len(batch) <= 2 for batch in handler.upserts)
    stored = handler.collections[COLLECTION]
    assert len(stored) == 6
    assert {p.id for p in stored if str(p.id).startswith("image-")} == {"image-0", "image-1", "image-2"}


async def test_empty_docs_and_images_returns_nothing_to_embed_error(monkeypatch, status):
    monkeypatch.setenv("CAT_INGESTION_EMBED_BATCH_SIZE", "2")
    monkeypatch.setenv("CAT_INGESTION_POINT_BATCH_SIZE", "2")
    embedder = SpyEmbedder()
    handler = NumericSkipHandler({COLLECTION: old_points_for(2)})
    plugin_manager = FakePluginManager()
    cat = FakeCat(embedder=embedder, handler=handler, plugin_manager=plugin_manager)
    rh = rabbit_hole(cat)
    pending(rh, [Document(page_content="  \n ")], images=[])

    result = await rh._embedding(IngestionSource("agent", None, "doc.txt"))

    assert result.status == "error"
    assert result.reason == "Nothing to embed in the source 'doc.txt'."
    assert embedder.calls == []
    assert handler.upserts == [] and handler.deletes == [] and handler.reads == []
    assert plugin_manager.calls_named("after_rabbithole_stored_documents") == []


async def test_embed_batch_size_zero_falls_back_to_64(monkeypatch, status):
    monkeypatch.setenv("CAT_INGESTION_EMBED_BATCH_SIZE", "0")
    monkeypatch.setenv("CAT_INGESTION_POINT_BATCH_SIZE", "256")
    embedder = SpyEmbedder()
    cat = FakeCat(embedder=embedder)
    rh = rabbit_hole(cat)
    pending(rh, docs_for(70))

    result = await rh._embedding(IngestionSource("agent", None, "doc.txt"))

    assert result.status == "done" and result.processed == 70
    assert [len(call) for call in embedder.calls] == [64, 6]


async def test_store_documents_returns_all_points_in_bounded_embed_calls(monkeypatch):
    monkeypatch.setenv("CAT_INGESTION_EMBED_BATCH_SIZE", "2")
    monkeypatch.setenv("CAT_INGESTION_POINT_BATCH_SIZE", "2")
    embedder = SpyEmbedder()
    handler = NumericSkipHandler()
    cat = FakeCat(embedder=embedder, handler=handler)
    rh = rabbit_hole(cat)
    docs = docs_for(5, source="stored.txt")

    returned = await rh.store_documents(docs=docs, source="stored.txt", file_hash="filehash", metadata={})

    assert len(returned) == 5
    assert [p.payload["page_content"] for p in returned] == [d.page_content for d in docs]
    assert [p.vector for p in returned] == [vector_for(d.page_content) for d in docs]
    assert [len(call) for call in embedder.calls] == [2, 2, 1]
    # store_documents keeps its contract: one write with every point
    assert len(handler.upserts) == 1 and len(handler.upserts[0]) == 5


async def test_streamed_output_equals_all_at_once_output(monkeypatch, status):
    docs = docs_for(5)
    images = [{"image_mime_type": "image/png"}]

    async def run(embed_batch, point_batch):
        monkeypatch.setenv("CAT_INGESTION_EMBED_BATCH_SIZE", str(embed_batch))
        monkeypatch.setenv("CAT_INGESTION_POINT_BATCH_SIZE", str(point_batch))
        handler = NumericSkipHandler({COLLECTION: old_points_for(3)})
        plugin_manager = FakePluginManager(image_points=image_points_for(3))
        cat = FakeCat(handler=handler, plugin_manager=plugin_manager)
        rh = rabbit_hole(cat)
        pending(rh, docs, images=images)
        result = await rh._embedding(IngestionSource("agent", None, "doc.txt"))
        assert result.status == "done" and result.processed == 8
        stored = handler.collections[COLLECTION]
        return [
            (p.payload["page_content"], p.payload["metadata"], p.vector)
            for p in stored
        ]

    streamed = await run(2, 2)
    all_at_once = await run(1000, 1000)

    assert streamed == all_at_once
    assert len(streamed) == 8


async def test_finalize_and_split_run_once_on_the_full_docs_list(monkeypatch, status):
    import cat.rabbit_hole.core as core_module

    monkeypatch.setenv("CAT_INGESTION_EMBED_BATCH_SIZE", "2")
    monkeypatch.setenv("CAT_INGESTION_POINT_BATCH_SIZE", "2")
    monkeypatch.setenv("CAT_INGESTION_SPLIT_OVERSIZED", "true")
    split_calls = []

    def fake_split(documents, max_tokens, tokenizer=None):
        split_calls.append((list(documents), max_tokens))
        return list(documents)

    monkeypatch.setattr(core_module, "split_oversized", fake_split)
    embedder = SpyEmbedder()
    plugin_manager = FakePluginManager()
    cat = FakeCat(embedder=embedder, plugin_manager=plugin_manager)
    rh = rabbit_hole(cat)
    docs = docs_for(5)
    pending(rh, docs)

    result = await rh._embedding(IngestionSource("agent", None, "doc.txt"))

    assert result.status == "done" and result.processed == 5
    finalize_calls = plugin_manager.calls_named("finalize_oversized_chunks")
    assert len(finalize_calls) == 1
    assert len(finalize_calls[0][1][0]) == 5
    assert len(split_calls) == 1 and len(split_calls[0][0]) == 5
    assert [len(call) for call in embedder.calls] == [2, 2, 1]


# --- optional finalizer hook (GraphRAG derived graph built once after the embedding) ------------------------------


class FinalizingHandler(NumericSkipHandler):
    """A handler exposing the optional ``finalize_source_graph`` finalizer: records its calls in the same call log
    as the writes, so the order (after every upsert and stale delete) is observable."""

    def __init__(self, points=None, fail=False):
        super().__init__(points)
        self.finalize_calls = []
        self.fail = fail

    async def finalize_source_graph(self, collection_name, source, chat_id=None):
        self.calls.append(("finalize", collection_name, source, chat_id))
        self.finalize_calls.append((collection_name, source, chat_id))
        if self.fail:
            raise RuntimeError("finalize failed")


async def test_finalizer_called_once_after_all_batches_and_stale_deletion(monkeypatch, status):
    monkeypatch.setenv("CAT_INGESTION_EMBED_BATCH_SIZE", "2")
    monkeypatch.setenv("CAT_INGESTION_POINT_BATCH_SIZE", "2")
    handler = FinalizingHandler({COLLECTION: old_points_for(5)})
    cat = FakeCat(handler=handler)
    rh = rabbit_hole(cat)
    pending(rh, docs_for(5))

    result = await rh._embedding(IngestionSource("agent", None, "doc.txt"))

    assert result.status == "done" and result.processed == 5
    assert handler.finalize_calls == [(COLLECTION, "doc.txt", None)]
    kinds = [call[0] for call in handler.calls]
    assert kinds.count("finalize") == 1
    finalize_at = kinds.index("finalize")
    assert finalize_at > max(i for i, kind in enumerate(kinds) if kind == "upsert")
    assert finalize_at > max(i for i, kind in enumerate(kinds) if kind == "delete")
    assert finalize_at == len(kinds) - 1


async def test_finalizer_receives_the_chat_id_of_the_source(monkeypatch, status):
    monkeypatch.setenv("CAT_INGESTION_EMBED_BATCH_SIZE", "2")
    monkeypatch.setenv("CAT_INGESTION_POINT_BATCH_SIZE", "2")
    handler = FinalizingHandler()
    cat = FakeCat(handler=handler)
    rh = rabbit_hole(cat)
    pending(rh, docs_for(3, source="chat.txt"), source="chat.txt")

    result = await rh._embedding(IngestionSource("agent", "chat-1", "chat.txt"))

    assert result.status == "done"
    assert handler.finalize_calls == [(str(VectorMemoryType.EPISODIC), "chat.txt", "chat-1")]


async def test_handler_without_finalizer_still_works(monkeypatch, status):
    monkeypatch.setenv("CAT_INGESTION_EMBED_BATCH_SIZE", "2")
    monkeypatch.setenv("CAT_INGESTION_POINT_BATCH_SIZE", "2")
    handler = NumericSkipHandler()
    assert not hasattr(handler, "finalize_source_graph")
    cat = FakeCat(handler=handler)
    rh = rabbit_hole(cat)
    pending(rh, docs_for(3))

    result = await rh._embedding(IngestionSource("agent", None, "doc.txt"))

    assert result.status == "done" and result.processed == 3


async def test_finalizer_failure_propagates_like_a_phase_error(monkeypatch, status):
    monkeypatch.setenv("CAT_INGESTION_EMBED_BATCH_SIZE", "2")
    monkeypatch.setenv("CAT_INGESTION_POINT_BATCH_SIZE", "2")
    handler = FinalizingHandler({COLLECTION: old_points_for(3)}, fail=True)
    plugin_manager = FakePluginManager()
    cat = FakeCat(handler=handler, plugin_manager=plugin_manager)
    rh = rabbit_hole(cat)
    pending(rh, docs_for(3))

    with pytest.raises(RuntimeError, match="finalize failed"):
        await rh._embedding(IngestionSource("agent", None, "doc.txt"))

    assert handler.finalize_calls == [(COLLECTION, "doc.txt", None)]
    # the points were written and the stale ones deleted before the finalizer failed
    assert len(handler.collections[COLLECTION]) == 3
    assert all(not str(p.id).startswith("old-") for p in handler.collections[COLLECTION])
    assert plugin_manager.calls_named("after_rabbithole_stored_documents") == []


async def test_finalizer_not_called_when_nothing_stored_or_a_batch_fails(monkeypatch, status):
    monkeypatch.setenv("CAT_INGESTION_EMBED_BATCH_SIZE", "2")
    monkeypatch.setenv("CAT_INGESTION_POINT_BATCH_SIZE", "2")
    # nothing to embed: the same error, before the finalizer
    handler = FinalizingHandler()
    cat = FakeCat(handler=handler)
    rh = rabbit_hole(cat)
    pending(rh, [Document(page_content="  \n ")])
    result = await rh._embedding(IngestionSource("agent", None, "doc.txt"))
    assert result.status == "error" and result.reason == "Nothing to embed in the source 'doc.txt'."
    assert handler.finalize_calls == []

    # a batch fails: the exception propagates, the finalizer never runs
    handler = FinalizingHandler()
    cat = FakeCat(embedder=SpyEmbedder(fail_on_call=2), handler=handler)
    rh = rabbit_hole(cat)
    pending(rh, docs_for(5))
    with pytest.raises(ConnectionError, match="embedder down"):
        await rh._embedding(IngestionSource("agent", None, "doc.txt"))
    assert handler.finalize_calls == []
