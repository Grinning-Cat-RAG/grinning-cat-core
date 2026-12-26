"""Reference-based image streaming through chunks, embedding and store_documents (todo 5)."""
from __future__ import annotations

from langchain_core.documents import Document

from cat.core_plugins.base_plugin.file_managers.custom import LocalFileManager
from cat.db.cruds import ingestions as crud_ingestions
from cat.rabbit_hole import RabbitHole, chunks
from cat.rabbit_hole.phases import EmbeddingPhase, IngestionSource
from cat.services.memory.models import PointStruct

LONG_TEXT = (
    "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike "
    "november oscar papa quebec romeo sierra tango uniform victor whiskey xray yankee zulu "
) * 3


class _Files(LocalFileManager):
    def __init__(self, root):
        super().__init__()
        self._root_dir = str(root)


class _Embedder:
    size = 4
    max_input_tokens = 1000
    name = "fake-embedder"

    def embed_documents(self, texts):
        return [[0.1] * 4 for _ in texts]


class _Lizard:
    def __init__(self):
        self._embedder = _Embedder()

    async def embedder(self):
        return self._embedder


class _Handler:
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
            point for point in self.collections.get(collection_name, []) if point.id not in ids
        ]


class _PluginManager:
    """Simulates the multimodal plugin: reads missing image bytes one at a time from `.rabbithole`."""

    def __init__(self):
        self.cat: "_Cat | None" = None
        self.calls = []
        self.images_seen = []
        self.reads = []

    async def execute_hook(self, name, value, *args, caller=None):
        self.calls.append((name, value, args))
        if name == "rabbithole_stores_image_points" and self.cat is not None:
            cat = self.cat
            images, source, source_bytes, metadata, file_hash, chat_id = args
            self.images_seen.append(images)
            points = []
            for index, entry in enumerate(images):
                data = entry.get("image_bytes")
                if data is None:
                    self.reads.append(index)
                    data = chunks.read_image_bytes(
                        cat.file_manager, cat.agent_key, chat_id, source, index,
                    )
                assert data is not None
                points.append(PointStruct(
                    id=f"image-{index}",
                    vector=[0.5] * 4,
                    payload={
                        "page_content": f"[Image] {source}",
                        "metadata": {
                            **(metadata or {}),
                            "source": source,
                            "hash": file_hash,
                            "image": True,
                            "image_file": f"image_{index}",
                        },
                    },
                ))
            return points
        return value


class _Cat:
    def __init__(self, file_manager, plugin_manager=None):
        self.agent_key = "agent"
        self.file_manager = file_manager
        self.plugin_manager = plugin_manager or _PluginManager()
        self.plugin_manager.cat = self
        self.vector_memory_handler = _Handler()
        self.lizard = _Lizard()


def _rabbit_hole(cat):
    rabbit_hole = RabbitHole()
    rabbit_hole.cat = cat
    rabbit_hole.stray = None
    return rabbit_hole


def _patch_status(monkeypatch, metadata=None):
    async def get_status(agent_id, chat_id, source):
        return {"content_type": "application/pdf", "metadata": metadata or {}}

    monkeypatch.setattr(crud_ingestions, "get_status", get_status)


def test_read_image_bytes_reads_one_stored_image_and_returns_none_when_missing(tmp_path):
    files = _Files(tmp_path)
    chunks.write_chunks(
        files, "agent", None, "doc.pdf", [Document(page_content="x")],
        [{"image_bytes": b"IMG0", "image_mime_type": "image/png"},
         {"image_bytes": b"IMG1", "image_mime_type": "image/jpeg"}],
    )

    assert chunks.read_image_bytes(files, "agent", None, "doc.pdf", 0) == b"IMG0"
    assert chunks.read_image_bytes(files, "agent", None, "doc.pdf", 1) == b"IMG1"
    assert chunks.read_image_bytes(files, "agent", None, "doc.pdf", 9) is None
    assert chunks.read_image_bytes(files, "agent", None, "doc.pdf", -1) is None
    assert chunks.read_image_bytes(files, "agent", None, "missing.pdf", 0) is None


async def test_embedding_phase_source_hash_and_images_use_payload_without_loading_bytes(tmp_path, monkeypatch):
    files = _Files(tmp_path)
    cat = _Cat(files)
    rabbit_hole = _rabbit_hole(cat)
    phase = EmbeddingPhase(rabbit_hole)
    chunks.write_chunks(
        files, "agent", None, "doc.pdf",
        [Document(page_content=LONG_TEXT, metadata={"hash": "filehash", "source": "doc.pdf"})],
        [{"image_bytes": b"IMG0", "image_mime_type": "image/png"}],
    )

    def fail_read_chunks(*args, **kwargs):
        raise AssertionError("embedding phase must not call read_chunks")

    monkeypatch.setattr(chunks, "read_chunks", fail_read_chunks)

    source = IngestionSource("agent", None, "doc.pdf")
    assert await phase._source_hash(source) == "filehash"
    images = await phase._source_images(source, cat)
    assert images == [{"image_mime_type": "image/png"}]


async def test_embedding_fallback_uses_reference_entries_and_reads_images_one_at_a_time(tmp_path, monkeypatch):
    files = _Files(tmp_path)
    cat = _Cat(files)
    rabbit_hole = _rabbit_hole(cat)
    chunks.write_chunks(
        files, "agent", None, "doc.pdf",
        [Document(page_content=LONG_TEXT, metadata={"hash": "filehash", "source": "doc.pdf"})],
        [{"image_bytes": b"IMG0", "image_mime_type": "image/png"},
         {"image_bytes": b"IMG1", "image_mime_type": "image/jpeg"}],
    )
    _patch_status(monkeypatch)

    def fail_read_chunks(*args, **kwargs):
        raise AssertionError("embedding fallback must read references via read_chunks_payload")

    monkeypatch.setattr(chunks, "read_chunks", fail_read_chunks)

    result = await rabbit_hole._embedding(IngestionSource("agent", None, "doc.pdf"))

    assert result.status == "done"
    assert cat.plugin_manager.images_seen == [[
        {"image_mime_type": "image/png"}, {"image_mime_type": "image/jpeg"},
    ]]
    assert all(
        "image_bytes" not in entry and "image_base64" not in entry
        for entry in cat.plugin_manager.images_seen[0]
    )
    assert cat.plugin_manager.reads == [0, 1]
    points = cat.vector_memory_handler.collections["declarative"]
    assert len(points) == 3  # one text point + two image points
    assert all("image_base64" not in point.payload["metadata"] for point in points)


async def test_embedding_pending_reference_images_are_forwarded_without_bytes(tmp_path, monkeypatch):
    files = _Files(tmp_path)
    cat = _Cat(files)
    rabbit_hole = _rabbit_hole(cat)
    docs = [Document(page_content=LONG_TEXT, metadata={"hash": "filehash", "source": "doc.pdf"})]
    chunks.write_chunks(
        files, "agent", None, "doc.pdf", docs,
        [{"image_bytes": b"IMG0", "image_mime_type": "image/png"}],
    )
    rabbit_hole._pending_chunks = ("doc.pdf", docs, [{"image_mime_type": "image/png"}], None)
    _patch_status(monkeypatch)

    def fail_read_chunks(*args, **kwargs):
        raise AssertionError("pending embedding must not call read_chunks")

    monkeypatch.setattr(chunks, "read_chunks", fail_read_chunks)

    result = await rabbit_hole._embedding(IngestionSource("agent", None, "doc.pdf"))

    assert result.status == "done"
    assert cat.plugin_manager.images_seen == [[{"image_mime_type": "image/png"}]]
    assert cat.plugin_manager.reads == [0]
    image_hook = next(call for call in cat.plugin_manager.calls if call[0] == "rabbithole_stores_image_points")
    assert image_hook[2][2] is None, "a non-image source passes no source bytes"


async def test_store_documents_forwards_reference_entries_one_image_at_a_time(tmp_path):
    files = _Files(tmp_path)
    cat = _Cat(files)
    rabbit_hole = _rabbit_hole(cat)
    chunks.write_chunks(
        files, "agent", None, "doc.pdf",
        [Document(page_content="stored")],
        [{"image_bytes": b"IMG0", "image_mime_type": "image/png"},
         {"image_bytes": b"IMG1", "image_mime_type": "image/jpeg"}],
    )

    points = await rabbit_hole.store_documents(
        docs=[Document(page_content=LONG_TEXT)],
        source="doc.pdf",
        file_hash="filehash",
        metadata={},
        images=[{"image_mime_type": "image/png"}, {"image_mime_type": "image/jpeg"}],
    )

    assert len(points) == 3
    assert cat.plugin_manager.images_seen == [[
        {"image_mime_type": "image/png"}, {"image_mime_type": "image/jpeg"},
    ]]
    assert cat.plugin_manager.reads == [0, 1]
