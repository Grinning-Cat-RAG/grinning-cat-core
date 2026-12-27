"""Streaming dedup copy and reference-only pending chunks (todo 3).

Baseline characterization tests pin the observable behavior that must not change: the copied source has the same
docs/images/points/vectors/payloads as the donor, an image source still embeds the whole image, and a non-PDF source
still embeds every extracted image one at a time. The failing-first tests pin the new streaming contract: no
``read_chunks`` in copy, reference-only ``_pending_chunks`` (no image/source bytes), finite-limit paged donor/old-point
reads, bounded upserts/deletes, stale ids deleted after the scan, and lazy source bytes only for image sources.
"""
from __future__ import annotations

import base64
import hashlib
import mimetypes
import os
from types import SimpleNamespace
from uuid import uuid4

import pytest
from langchain_core.documents import Document

from cat.core_plugins.base_plugin.file_managers.custom import LocalFileManager
from cat.db.cruds import ingestions as crud_ingestions
from cat.rabbit_hole import RabbitHole, chunks
from cat.rabbit_hole.phases import (
    REUSE_ORIGIN_AT_METADATA,
    REUSE_ORIGIN_KEY_METADATA,
    EmbeddingPhase,
    IngestionSource,
    ParsingChunkingPhase,
    ReuseDonor,
    ReuseStale,
)
from cat.services.memory.models import PointStruct, VectorMemoryType

COLLECTION = str(VectorMemoryType.DECLARATIVE)
SOURCE_BYTES = b"the same bytes " * 20
FILE_HASH = hashlib.sha256(SOURCE_BYTES).hexdigest()


class _Files(LocalFileManager):
    def __init__(self, root):
        super().__init__()
        self._root_dir = str(root)


class _Embedder:
    size = 4
    max_input_tokens = 1000
    name = "fake-embedder"

    def __init__(self):
        self.document_calls = []
        self.image_calls = []

    def embed_documents(self, texts):
        self.document_calls.append(list(texts))
        return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

    def embed_images(self, images):
        self.image_calls.append(list(images))
        return [[0.5, 0.5, 0.5, 0.5] for _ in images]


class _Lizard:
    def __init__(self, embedder):
        self._embedder = embedder

    async def embedder(self):
        return self._embedder


class _Handler:
    """Vector handler honoring limit/offset with a numeric skip (like the GraphRAG handler)."""

    def __init__(self, points=None):
        self.collections = {COLLECTION: list(points or [])}
        self.reads = []
        self.upserts = []
        self.deletes = []
        self.calls = []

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
        if not with_vectors:
            page = [SimpleNamespace(id=p.id, payload=p.payload) for p in page]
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


class _MultimodalPluginManager:
    """Mimics the multimodal plugin's image hook: whole image for image sources, one image at a time otherwise."""

    def __init__(self, cat=None):
        self.cat = cat
        self.calls = []
        self.image_hook_args = []
        self.reads = []
        self.saved = []

    async def execute_hook(self, name, value, *args, caller=None):
        self.calls.append((name, value, args))
        if name == "rabbithole_stores_image_points":
            images, source, source_bytes, metadata, file_hash, chat_id = args
            self.image_hook_args.append(args)
            return await self._image_points(images, source, source_bytes, metadata, file_hash, chat_id)
        return value

    async def _image_points(self, images, source, source_bytes, metadata, file_hash, chat_id):
        cat = self.cat
        is_image_source = (mimetypes.guess_type(source)[0] or "").startswith("image/")
        points = []
        if is_image_source:
            if source_bytes is not None:
                whole_image = source_bytes
            elif images:
                whole_image = self._entry_bytes(source, chat_id, 0, images[0])
            else:
                whole_image = None
            if whole_image is not None:
                embedder = await cat.lizard.embedder()
                vectors = embedder.embed_images([whole_image])
                points.append(PointStruct(
                    id=uuid4().hex,
                    vector=vectors[0],
                    payload={
                        "page_content": f"[Image] {source}",
                        "metadata": {
                            **(metadata or {}),
                            "source": source,
                            "hash": file_hash,
                            "image": True,
                            "image_file": source,
                            **({"chat_id": chat_id} if chat_id else {}),
                        },
                    },
                ))
            return points
        embedder = await cat.lizard.embedder()
        for index, entry in enumerate(images):
            data = self._entry_bytes(source, chat_id, index, entry)
            mime_type = entry.get("image_mime_type") or "image/jpeg"
            ext = mimetypes.guess_extension(mime_type) or ".png"
            digest = hashlib.sha256(data).hexdigest()[:8]
            stem = os.path.splitext(os.path.basename(source))[0]
            image_file = f"{stem}_img_{index}_{digest}{ext}"
            await cat.save_file(data, mime_type, image_file, chat_id)
            self.saved.append(image_file)
            vectors = embedder.embed_images([data])
            points.append(PointStruct(
                id=uuid4().hex,
                vector=vectors[0],
                payload={
                    "page_content": f"[Image] {source}",
                    "metadata": {
                        **(metadata or {}),
                        "source": source,
                        "hash": file_hash,
                        "image": True,
                        "image_file": image_file,
                        **({"chat_id": chat_id} if chat_id else {}),
                    },
                },
            ))
        return points

    def _entry_bytes(self, source, chat_id, index, entry):
        data = entry.get("image_bytes")
        if data is not None:
            return data
        encoded = entry.get("image_base64")
        if encoded:
            return base64.b64decode(encoded)
        self.reads.append(index)
        data = chunks.read_image_bytes(self.cat.file_manager, self.cat.agent_key, chat_id, source, index)
        assert data is not None
        return data


class _Cat:
    def __init__(self, files, handler=None, embedder=None, plugin_manager=None):
        self.agent_key = "agent"
        self.file_manager = files
        self.vector_memory_handler = handler or _Handler()
        self.plugin_manager = plugin_manager or _MultimodalPluginManager()
        self.plugin_manager.cat = self
        self.lizard = _Lizard(embedder or _Embedder())
        self.saved = []

    async def save_file(self, file_bytes, content_type, source, chat_id=None):
        self.saved.append((source, chat_id))
        folder = chunks.owner_folder(self.agent_key, chat_id)
        self.file_manager.write_file(file_bytes, source, folder)


def _rabbit_hole(cat):
    rabbit_hole = RabbitHole()
    rabbit_hole.cat = cat
    rabbit_hole.stray = None
    return rabbit_hole


def _patch_status(monkeypatch, content_type, metadata=None):
    async def get_status(agent_id, chat_id, source):
        return {"content_type": content_type, "metadata": metadata or {}}

    monkeypatch.setattr(crud_ingestions, "get_status", get_status)


def _stored_hook_calls(plugin_manager):
    return [call for call in plugin_manager.calls if call[0] == "after_rabbithole_stored_documents"]


# --- baseline characterization (passes on the pre-streaming implementation) ---------------------------------------


@pytest.mark.parametrize("name,content_type,page_required", [
    ("copy.md", "text/markdown", False),
    ("copy.pdf", "application/pdf", True),
])
async def test_baseline_parsing_copy_equivalence(tmp_path, monkeypatch, name, content_type, page_required):
    files = _Files(tmp_path)
    cat = _Cat(files)
    rabbit_hole = _rabbit_hole(cat)
    phase = ParsingChunkingPhase(rabbit_hole)
    donor_name = "donor" + os.path.splitext(name)[1]
    image_bytes = [b"\x89PNG-img0", b"\xff\xd8\xff-img1"]
    donor_docs = [
        Document(page_content="chunk zero", metadata={"hash": FILE_HASH, "source": donor_name, "page": 0}),
        Document(page_content="chunk one", metadata={"hash": FILE_HASH, "source": donor_name, "page": 1}),
    ]
    chunks.write_chunks(
        files, "agent", None, donor_name, donor_docs,
        [{"image_bytes": image_bytes[0], "image_mime_type": "image/png"},
         {"image_bytes": image_bytes[1], "image_mime_type": "image/jpeg"}],
    )
    if page_required:
        sha = chunks.source_id(donor_name)
        files.write_file(b"%PDF-page1", f".rabbithole/{sha}.page1.pdf", "agent")
        files.write_file(b'{"count": 1}', f".rabbithole/{sha}.pages.json", "agent")
    chunks.write_source_bytes(files, "agent", None, name, SOURCE_BYTES)
    _patch_status(monkeypatch, content_type)

    result = await phase.copy(ReuseDonor("agent", None, donor_name), IngestionSource("agent", None, name), cat)

    assert result is not None and result.status == "done" and result.processed == 2
    docs, images = chunks.read_chunks_payload(files, "agent", None, name)
    assert [d.page_content for d in docs] == [d.page_content for d in donor_docs]
    assert all(d.metadata["source"] == name and d.metadata["hash"] == FILE_HASH for d in docs)
    assert images == [{"image_mime_type": "image/png"}, {"image_mime_type": "image/jpeg"}]
    read_docs, read_images = chunks.read_chunks(files, "agent", None, name)
    assert [d.page_content for d in read_docs] == [d.page_content for d in donor_docs]
    assert [i["image_bytes"] for i in read_images] == image_bytes
    if page_required:
        assert chunks.read_page_count(files, "agent", None, name) == 1
        assert chunks.read_page(files, "agent", None, name, 1) == b"%PDF-page1"
    else:
        assert chunks.read_page_count(files, "agent", None, name) is None
    pending = rabbit_hole._pending_chunks
    assert pending is not None and pending[0] == name
    assert [d.page_content for d in pending[1]] == [d.page_content for d in donor_docs]
    assert [
        {k: v for k, v in entry.items() if k not in ("image_bytes", "image_base64")}
        for entry in pending[2]
    ] == [{"image_mime_type": "image/png"}, {"image_mime_type": "image/jpeg"}]
    donor_docs_after, donor_images_after = chunks.read_chunks(files, "agent", None, donor_name)
    assert [d.page_content for d in donor_docs_after] == [d.page_content for d in donor_docs]
    assert [i["image_bytes"] for i in donor_images_after] == image_bytes


async def test_baseline_embedding_copy_equivalence(tmp_path, monkeypatch):
    files = _Files(tmp_path)
    image_bytes = b"\xff\xd8\xff\xe0copy-image"
    digest = hashlib.sha256(image_bytes).hexdigest()[:8]
    donor_name, copy_name = "donor.pdf", "copy.pdf"
    donor_image_file = f"donor_img_0_{digest}.jpg"
    copy_image_file = f"copy_img_0_{digest}.jpg"
    donor_points = [
        PointStruct(
            id=uuid4().hex, vector=[0.1, 0.2, 0.3, 0.4],
            payload={"page_content": "chunk zero", "metadata": {"source": donor_name, "hash": FILE_HASH}},
        ),
        PointStruct(
            id=uuid4().hex, vector=[0.5, 0.6, 0.7, 0.8],
            payload={"page_content": "chunk one", "metadata": {"source": donor_name, "hash": FILE_HASH}},
        ),
        PointStruct(
            id=uuid4().hex, vector=[0.9, 0.1, 0.2, 0.3],
            payload={
                "page_content": f"[Image] {donor_name}",
                "metadata": {
                    "source": donor_name, "hash": FILE_HASH, "image": True, "image_file": donor_image_file,
                },
            },
        ),
    ]
    handler = _Handler(donor_points)
    cat = _Cat(files, handler=handler)
    rabbit_hole = _rabbit_hole(cat)
    phase = EmbeddingPhase(rabbit_hole)
    chunks.write_chunks(
        files, "agent", None, copy_name,
        [Document(page_content="chunk zero", metadata={"hash": FILE_HASH, "source": copy_name})],
        [{"image_bytes": image_bytes, "image_mime_type": "image/jpeg"}],
    )
    files.write_file(image_bytes, donor_image_file, chunks.owner_folder("agent", None))
    _patch_status(monkeypatch, "application/pdf")

    result = await phase.copy(ReuseDonor("agent", None, donor_name), IngestionSource("agent", None, copy_name), cat)

    assert result is not None and result.status == "done" and result.processed == 3
    copied = [
        p for p in handler.collections[COLLECTION]
        if ((p.payload or {}).get("metadata") or {}).get("source") == copy_name
    ]
    assert len(copied) == 3
    assert sorted(list(p.vector) for p in copied) == sorted(list(p.vector) for p in donor_points)
    by_content = {p.payload["page_content"]: p for p in copied}
    assert by_content["chunk zero"].payload["metadata"]["hash"] == FILE_HASH
    assert by_content["chunk one"].payload["metadata"]["hash"] == FILE_HASH
    image_point = by_content[f"[Image] {copy_name}"]
    assert image_point.payload["metadata"]["image_file"] == copy_image_file
    assert files.read_file(copy_image_file, chunks.owner_folder("agent", None)) == image_bytes
    assert files.read_file(donor_image_file, chunks.owner_folder("agent", None)) == image_bytes
    assert all(p.id not in {d.id for d in donor_points} for p in copied)
    donor_after = [
        p for p in handler.collections[COLLECTION]
        if ((p.payload or {}).get("metadata") or {}).get("source") == donor_name
    ]
    assert len(donor_after) == 3
    stored_hooks = _stored_hook_calls(cat.plugin_manager)
    assert len(stored_hooks) == 1
    hook_source, hook_points = stored_hooks[0][1], stored_hooks[0][2][0]
    assert hook_source == copy_name
    assert {p.id for p in hook_points} == {p.id for p in copied}


async def test_baseline_image_source_upload_embeds_whole_image(tmp_path, monkeypatch):
    files = _Files(tmp_path)
    image_bytes = b"\x89PNG\r\n\x1a\nwhole-image"
    embedder = _Embedder()
    cat = _Cat(files, embedder=embedder)
    rabbit_hole = _rabbit_hole(cat)
    source_name = "photo.png"
    docs = [Document(page_content="image text", metadata={"hash": FILE_HASH, "source": source_name})]
    chunks.write_chunks(
        files, "agent", None, source_name, docs,
        [{"image_bytes": image_bytes, "image_mime_type": "image/png"}],
    )
    files.write_file(image_bytes, source_name, chunks.owner_folder("agent", None))
    rabbit_hole._pending_chunks = (
        source_name, docs, [{"image_mime_type": "image/png"}], image_bytes,
    )
    _patch_status(monkeypatch, "image/png")

    result = await rabbit_hole._embedding(IngestionSource("agent", None, source_name))

    assert result.status == "done" and result.processed == 2
    assert embedder.image_calls == [[image_bytes]]
    stored = cat.vector_memory_handler.collections[COLLECTION]
    image_points = [p for p in stored if (p.payload["metadata"] or {}).get("image")]
    assert len(image_points) == 1
    assert image_points[0].payload["metadata"]["image_file"] == source_name
    assert image_points[0].payload["page_content"] == f"[Image] {source_name}"


async def test_baseline_non_pdf_image_upload_embeds_each_image_one_at_a_time(tmp_path, monkeypatch):
    files = _Files(tmp_path)
    image_bytes = [b"\x89PNG-img0", b"\xff\xd8\xff-img1"]
    embedder = _Embedder()
    cat = _Cat(files, embedder=embedder)
    rabbit_hole = _rabbit_hole(cat)
    source_name = "doc.md"
    data = b"the same bytes " * 20
    files.write_file(data, source_name, chunks.owner_folder("agent", None))
    rabbit_hole._pending = (source_name, data)

    async def fake_parse(self, source, file_bytes, content_type, transaction=None):
        return (
            [Document(page_content="some text content " * 20)],
            [{"image_bytes": image_bytes[0], "image_mime_type": "image/png"},
             {"image_bytes": image_bytes[1], "image_mime_type": "image/jpeg"}],
        )

    monkeypatch.setattr(RabbitHole, "_parse_to_docs", fake_parse)
    _patch_status(monkeypatch, "text/markdown")

    parsed = await rabbit_hole._parsing_chunking(IngestionSource("agent", None, source_name))
    assert parsed.status == "done"
    result = await rabbit_hole._embedding(IngestionSource("agent", None, source_name))

    assert result.status == "done" and result.processed == 3
    assert embedder.image_calls == [[image_bytes[0]], [image_bytes[1]]]
    stored = cat.vector_memory_handler.collections[COLLECTION]
    image_points = [p for p in stored if (p.payload["metadata"] or {}).get("image")]
    assert len(image_points) == 2
    assert {p.payload["metadata"]["image_file"] for p in image_points} == {
        f"doc_img_0_{hashlib.sha256(image_bytes[0]).hexdigest()[:8]}.png",
        f"doc_img_1_{hashlib.sha256(image_bytes[1]).hexdigest()[:8]}.jpg",
    }
    assert files.read_file(f".rabbithole/{chunks.source_id(source_name)}.img0", "agent") == image_bytes[0]
    assert files.read_file(f".rabbithole/{chunks.source_id(source_name)}.img1", "agent") == image_bytes[1]


# --- streaming behavior (failing-first before the implementation) -------------------------------------------------


def _donor_points(count, source="donor.pdf", hash_value=FILE_HASH, image_index=None, image_file=None):
    points = []
    for i in range(count):
        metadata = {"source": source, "hash": hash_value}
        page_content = f"chunk {i}"
        if image_index is not None and i == image_index:
            metadata.update({"image": True, "image_file": image_file})
            page_content = f"[Image] {source}"
        points.append(PointStruct(
            id=f"donor-{i:03d}", vector=[float(i), 0.1, 0.2, 0.3],
            payload={"page_content": page_content, "metadata": metadata},
        ))
    return points


def _old_points(count, source="copy.pdf"):
    return [
        PointStruct(
            id=f"old-{i:03d}", vector=[0.9, 0.8, 0.7, 0.6],
            payload={"page_content": f"old {i}", "metadata": {"source": source, "hash": "oldhash"}},
        )
        for i in range(count)
    ]


@pytest.mark.parametrize("name,content_type,page_required", [
    ("copy.md", "text/markdown", False),
    ("copy.pdf", "application/pdf", True),
])
async def test_parsing_copy_never_calls_read_chunks(tmp_path, monkeypatch, name, content_type, page_required):
    files = _Files(tmp_path)
    cat = _Cat(files)
    rabbit_hole = _rabbit_hole(cat)
    phase = ParsingChunkingPhase(rabbit_hole)
    donor_name = "donor" + os.path.splitext(name)[1]
    image_bytes = [b"\x89PNG-img0", b"\xff\xd8\xff-img1"]
    chunks.write_chunks(
        files, "agent", None, donor_name,
        [Document(page_content="chunk", metadata={"hash": FILE_HASH, "source": donor_name})],
        [{"image_bytes": image_bytes[0], "image_mime_type": "image/png"},
         {"image_bytes": image_bytes[1], "image_mime_type": "image/jpeg"}],
    )
    if page_required:
        sha = chunks.source_id(donor_name)
        files.write_file(b"%PDF-page1", f".rabbithole/{sha}.page1.pdf", "agent")
        files.write_file(b'{"count": 1}', f".rabbithole/{sha}.pages.json", "agent")
    chunks.write_source_bytes(files, "agent", None, name, SOURCE_BYTES)
    _patch_status(monkeypatch, content_type)

    def fail_read_chunks(*args, **kwargs):
        raise AssertionError("parsing copy must not call read_chunks")

    monkeypatch.setattr(chunks, "read_chunks", fail_read_chunks)

    result = await phase.copy(ReuseDonor("agent", None, donor_name), IngestionSource("agent", None, name), cat)

    assert result is not None and result.status == "done"
    _, images = chunks.read_chunks_payload(files, "agent", None, name)
    assert images == [{"image_mime_type": "image/png"}, {"image_mime_type": "image/jpeg"}]
    assert [chunks.read_image_bytes(files, "agent", None, name, i) for i in range(2)] == image_bytes
    pending = rabbit_hole._pending_chunks
    assert pending is not None and pending[0] == name
    assert pending[2] == [{"image_mime_type": "image/png"}, {"image_mime_type": "image/jpeg"}]
    assert pending[3] is None


async def test_parsing_chunking_pending_chunks_hold_reference_entries_and_no_source_bytes(tmp_path, monkeypatch):
    files = _Files(tmp_path)
    cat = _Cat(files)
    rabbit_hole = _rabbit_hole(cat)
    source_name = "doc.md"
    data = b"the same bytes " * 20
    files.write_file(data, source_name, chunks.owner_folder("agent", None))
    rabbit_hole._pending = (source_name, data)

    async def fake_parse(self, source, file_bytes, content_type, transaction=None):
        return (
            [Document(page_content="some text content " * 20)],
            [{"image_bytes": b"img0", "image_mime_type": "image/png"},
             {"image_bytes": b"img1", "image_mime_type": "image/jpeg"}],
        )

    monkeypatch.setattr(RabbitHole, "_parse_to_docs", fake_parse)
    _patch_status(monkeypatch, "text/markdown")

    result = await rabbit_hole._parsing_chunking(IngestionSource("agent", None, source_name))

    assert result.status == "done"
    pending = rabbit_hole._pending_chunks
    assert pending is not None and pending[0] == source_name
    assert pending[2] == [{"image_mime_type": "image/png"}, {"image_mime_type": "image/jpeg"}]
    assert all("image_bytes" not in entry and "image_base64" not in entry for entry in pending[2])
    assert pending[3] is None
    assert chunks.read_image_bytes(files, "agent", None, source_name, 0) == b"img0"
    assert chunks.read_image_bytes(files, "agent", None, source_name, 1) == b"img1"


async def test_parsing_copy_pending_chunks_hold_reference_entries_and_no_source_bytes(tmp_path, monkeypatch):
    files = _Files(tmp_path)
    cat = _Cat(files)
    rabbit_hole = _rabbit_hole(cat)
    phase = ParsingChunkingPhase(rabbit_hole)
    donor_name, copy_name = "donor.md", "copy.md"
    chunks.write_chunks(
        files, "agent", None, donor_name,
        [Document(page_content="chunk", metadata={"hash": FILE_HASH, "source": donor_name})],
        [{"image_bytes": b"img0", "image_mime_type": "image/png"}],
    )
    chunks.write_source_bytes(files, "agent", None, copy_name, SOURCE_BYTES)
    _patch_status(monkeypatch, "text/markdown")

    result = await phase.copy(ReuseDonor("agent", None, donor_name), IngestionSource("agent", None, copy_name), cat)

    assert result is not None and result.status == "done"
    pending = rabbit_hole._pending_chunks
    assert pending is not None and pending[0] == copy_name
    assert pending[2] == [{"image_mime_type": "image/png"}]
    assert all("image_bytes" not in entry and "image_base64" not in entry for entry in pending[2])
    assert pending[3] is None


async def test_embedding_copy_pages_donor_and_old_points_with_finite_limits_and_bounded_writes(
    tmp_path, monkeypatch,
):
    monkeypatch.setenv("CAT_INGESTION_POINT_BATCH_SIZE", "2")
    files = _Files(tmp_path)
    image_bytes = b"\xff\xd8\xff\xe0copy-image"
    digest = hashlib.sha256(image_bytes).hexdigest()[:8]
    donor_name, copy_name = "donor.pdf", "copy.pdf"
    donor_image_file = f"donor_img_0_{digest}.jpg"
    donor_points = _donor_points(5, source=donor_name, image_index=4, image_file=donor_image_file)
    old_points = _old_points(5, source=copy_name)
    handler = _Handler(donor_points + old_points)
    cat = _Cat(files, handler=handler)
    rabbit_hole = _rabbit_hole(cat)
    phase = EmbeddingPhase(rabbit_hole)
    chunks.write_chunks(
        files, "agent", None, copy_name,
        [Document(page_content="chunk", metadata={"hash": FILE_HASH, "source": copy_name})],
        [{"image_bytes": image_bytes, "image_mime_type": "image/jpeg"}],
    )
    files.write_file(image_bytes, donor_image_file, chunks.owner_folder("agent", None))
    _patch_status(monkeypatch, "application/pdf")

    result = await phase.copy(ReuseDonor("agent", None, donor_name), IngestionSource("agent", None, copy_name), cat)

    assert result is not None and result.status == "done" and result.processed == 5
    donor_reads = [r for r in handler.reads if r["metadata"] == {"source": donor_name}]
    old_reads = [r for r in handler.reads if r["metadata"] == {"source": copy_name}]
    assert donor_reads and all(r["limit"] == 2 for r in donor_reads)
    assert [r["with_vectors"] for r in donor_reads] == [False, False, False, True, True, True]
    assert old_reads and all(r["limit"] == 2 for r in old_reads)
    assert all(r["with_vectors"] is False for r in old_reads)
    assert [len(batch) for batch in handler.upserts] == [2, 2, 1]
    assert all(len(batch) <= 2 for batch in handler.upserts)
    assert [len(ids) for ids in handler.deletes] == [2, 2, 1]
    assert all(len(ids) <= 2 for ids in handler.deletes)
    kinds = [call[0] for call in handler.calls]
    assert kinds.index("delete") > max(i for i, kind in enumerate(kinds) if kind == "read")
    final = [
        p for p in handler.collections[COLLECTION]
        if ((p.payload or {}).get("metadata") or {}).get("source") == copy_name
    ]
    assert len(final) == 5
    assert all(not str(p.id).startswith("old-") for p in final)
    stored_hooks = _stored_hook_calls(cat.plugin_manager)
    assert len(stored_hooks) == 1
    hook_source, hook_points = stored_hooks[0][1], stored_hooks[0][2][0]
    assert hook_source == copy_name
    assert len(hook_points) == 5
    assert {p.id for p in hook_points} == {p.id for p in final}
    assert all(p.vector == [] for p in hook_points)
    final_by_id = {p.id: p for p in final}
    for point in hook_points:
        assert point.payload == final_by_id[point.id].payload


async def test_embedding_copy_hash_mismatch_on_page_3_raises_reuse_stale_with_zero_writes(tmp_path, monkeypatch):
    monkeypatch.setenv("CAT_INGESTION_POINT_BATCH_SIZE", "2")
    files = _Files(tmp_path)
    donor_name, copy_name = "donor.pdf", "copy.pdf"
    donor_points = _donor_points(5, source=donor_name)
    donor_points[4].payload["metadata"]["hash"] = "other-hash"
    handler = _Handler(donor_points)
    cat = _Cat(files, handler=handler)
    rabbit_hole = _rabbit_hole(cat)
    phase = EmbeddingPhase(rabbit_hole)
    chunks.write_chunks(
        files, "agent", None, copy_name,
        [Document(page_content="chunk", metadata={"hash": FILE_HASH, "source": copy_name})],
        [],
    )
    _patch_status(monkeypatch, "application/pdf")

    with pytest.raises(ReuseStale):
        await phase.copy(ReuseDonor("agent", None, donor_name), IngestionSource("agent", None, copy_name), cat)

    donor_reads = [r for r in handler.reads if r["metadata"] == {"source": donor_name}]
    assert donor_reads and all(r["limit"] == 2 for r in donor_reads)
    assert handler.upserts == [] and handler.deletes == []
    assert _stored_hook_calls(cat.plugin_manager) == []


async def test_parsing_copy_missing_donor_image_raises_reuse_stale_and_preserves_target(tmp_path, monkeypatch):
    files = _Files(tmp_path)
    cat = _Cat(files)
    rabbit_hole = _rabbit_hole(cat)
    phase = ParsingChunkingPhase(rabbit_hole)
    donor_name, copy_name = "donor.md", "copy.md"
    chunks.write_chunks(
        files, "agent", None, donor_name,
        [Document(page_content="chunk", metadata={"hash": FILE_HASH, "source": donor_name})],
        [{"image_bytes": b"img0", "image_mime_type": "image/png"}],
    )
    files.remove_file(f"agent/.rabbithole/{chunks.source_id(donor_name)}.img0")
    chunks.write_chunks(
        files, "agent", None, copy_name,
        [Document(page_content="old", metadata={"hash": "oldhash", "source": copy_name})],
        [{"image_bytes": b"old-img", "image_mime_type": "image/png"}],
    )
    chunks.write_source_bytes(files, "agent", None, copy_name, SOURCE_BYTES)
    _patch_status(monkeypatch, "text/markdown")
    called = {"read_chunks": False}

    def spy_read_chunks(*args, **kwargs):
        called["read_chunks"] = True
        raise FileNotFoundError("missing")

    monkeypatch.setattr(chunks, "read_chunks", spy_read_chunks)

    with pytest.raises(ReuseStale):
        await phase.copy(ReuseDonor("agent", None, donor_name), IngestionSource("agent", None, copy_name), cat)

    assert called["read_chunks"] is False
    docs, _ = chunks.read_chunks_payload(files, "agent", None, copy_name)
    assert docs[0].page_content == "old"
    assert chunks.read_image_bytes(files, "agent", None, copy_name, 0) == b"old-img"
    assert not any(
        ".staging." in name for name in os.listdir(os.path.join(files._root_dir, "agent", ".rabbithole"))
    )


async def test_parsing_copy_page_required_donor_missing_pages_raises_reuse_stale(tmp_path, monkeypatch):
    files = _Files(tmp_path)
    cat = _Cat(files)
    rabbit_hole = _rabbit_hole(cat)
    phase = ParsingChunkingPhase(rabbit_hole)
    donor_name, copy_name = "donor.pdf", "copy.pdf"
    chunks.write_chunks(
        files, "agent", None, donor_name,
        [Document(page_content="chunk", metadata={"hash": FILE_HASH, "source": donor_name})],
        [],
    )
    chunks.write_source_bytes(files, "agent", None, copy_name, SOURCE_BYTES)
    _patch_status(monkeypatch, "application/pdf")

    with pytest.raises(ReuseStale):
        await phase.copy(ReuseDonor("agent", None, donor_name), IngestionSource("agent", None, copy_name), cat)

    assert chunks.read_page_count(files, "agent", None, copy_name) is None


async def test_pending_image_entries_allow_embedding_hook_to_read_each_image_from_rabbithole(tmp_path, monkeypatch):
    files = _Files(tmp_path)
    image_bytes = [b"\x89PNG-img0", b"\xff\xd8\xff-img1"]
    embedder = _Embedder()
    cat = _Cat(files, embedder=embedder)
    rabbit_hole = _rabbit_hole(cat)
    source_name = "doc.md"
    data = b"the same bytes " * 20
    files.write_file(data, source_name, chunks.owner_folder("agent", None))
    rabbit_hole._pending = (source_name, data)

    async def fake_parse(self, source, file_bytes, content_type, transaction=None):
        return (
            [Document(page_content="some text content " * 20)],
            [{"image_bytes": image_bytes[0], "image_mime_type": "image/png"},
             {"image_bytes": image_bytes[1], "image_mime_type": "image/jpeg"}],
        )

    monkeypatch.setattr(RabbitHole, "_parse_to_docs", fake_parse)
    _patch_status(monkeypatch, "text/markdown")

    assert (await rabbit_hole._parsing_chunking(IngestionSource("agent", None, source_name))).status == "done"
    result = await rabbit_hole._embedding(IngestionSource("agent", None, source_name))

    assert result.status == "done" and result.processed == 3
    hook_images = cat.plugin_manager.image_hook_args[0][0]
    assert hook_images == [{"image_mime_type": "image/png"}, {"image_mime_type": "image/jpeg"}]
    assert all("image_bytes" not in entry and "image_base64" not in entry for entry in hook_images)
    assert cat.plugin_manager.reads == [0, 1]
    assert embedder.image_calls == [[image_bytes[0]], [image_bytes[1]]]


async def test_image_source_embedding_reads_kept_bytes_lazily(tmp_path, monkeypatch):
    files = _Files(tmp_path)
    image_bytes = b"\x89PNG\r\n\x1a\nwhole-image"
    embedder = _Embedder()
    cat = _Cat(files, embedder=embedder)
    rabbit_hole = _rabbit_hole(cat)
    source_name = "photo.png"
    docs = [Document(page_content="image text", metadata={"hash": FILE_HASH, "source": source_name})]
    chunks.write_chunks(
        files, "agent", None, source_name, docs,
        [{"image_bytes": image_bytes, "image_mime_type": "image/png"}],
    )
    files.write_file(image_bytes, source_name, chunks.owner_folder("agent", None))
    rabbit_hole._pending_chunks = (source_name, docs, [{"image_mime_type": "image/png"}], None)
    _patch_status(monkeypatch, "image/png")
    reads = []
    real_read_source_bytes = chunks.read_source_bytes

    def tracked_read_source_bytes(*args, **kwargs):
        reads.append(args[-1])
        return real_read_source_bytes(*args, **kwargs)

    monkeypatch.setattr(chunks, "read_source_bytes", tracked_read_source_bytes)

    result = await rabbit_hole._embedding(IngestionSource("agent", None, source_name))

    assert result.status == "done" and result.processed == 2
    assert reads == [source_name]
    hook_source_bytes = cat.plugin_manager.image_hook_args[0][2]
    assert hook_source_bytes == image_bytes
    assert embedder.image_calls == [[image_bytes]]


async def test_non_image_source_embedding_passes_no_source_bytes(tmp_path, monkeypatch):
    files = _Files(tmp_path)
    image_bytes = b"\x89PNG-img0"
    embedder = _Embedder()
    cat = _Cat(files, embedder=embedder)
    rabbit_hole = _rabbit_hole(cat)
    source_name = "doc.md"
    data = b"the same bytes " * 20
    files.write_file(data, source_name, chunks.owner_folder("agent", None))
    rabbit_hole._pending = (source_name, data)

    async def fake_parse(self, source, file_bytes, content_type, transaction=None):
        return (
            [Document(page_content="some text content " * 20)],
            [{"image_bytes": image_bytes, "image_mime_type": "image/png"}],
        )

    monkeypatch.setattr(RabbitHole, "_parse_to_docs", fake_parse)
    _patch_status(monkeypatch, "text/markdown")
    reads = []
    real_read_source_bytes = chunks.read_source_bytes

    def tracked_read_source_bytes(*args, **kwargs):
        reads.append(args[-1])
        return real_read_source_bytes(*args, **kwargs)

    monkeypatch.setattr(chunks, "read_source_bytes", tracked_read_source_bytes)

    assert (await rabbit_hole._parsing_chunking(IngestionSource("agent", None, source_name))).status == "done"
    result = await rabbit_hole._embedding(IngestionSource("agent", None, source_name))

    assert result.status == "done" and result.processed == 2
    assert cat.plugin_manager.image_hook_args[0][2] is None
    assert reads == []

    rabbit_hole._pending_chunks = None
    cat.plugin_manager.image_hook_args.clear()
    cat.plugin_manager.reads.clear()
    result = await rabbit_hole._embedding(IngestionSource("agent", None, source_name))
    assert result.status == "done" and result.processed == 2
    assert cat.plugin_manager.image_hook_args[0][2] is None
    assert reads == []


async def test_embedding_copy_retry_after_partial_failure_replaces_everything(tmp_path, monkeypatch):
    monkeypatch.setenv("CAT_INGESTION_POINT_BATCH_SIZE", "2")
    files = _Files(tmp_path)
    donor_name, copy_name = "donor.pdf", "copy.pdf"
    donor_points = _donor_points(5, source=donor_name)
    old_points = _old_points(3, source=copy_name)
    handler = _Handler(donor_points + old_points)
    fail = {"on": True}
    real_add = handler.add_points_to_tenant
    upsert_calls = {"count": 0}

    async def flaky_add(collection_name, points):
        upsert_calls["count"] += 1
        if fail["on"] and upsert_calls["count"] == 2:
            raise ConnectionError("vector store down")
        await real_add(collection_name, points)

    handler.add_points_to_tenant = flaky_add
    cat = _Cat(files, handler=handler)
    rabbit_hole = _rabbit_hole(cat)
    phase = EmbeddingPhase(rabbit_hole)
    chunks.write_chunks(
        files, "agent", None, copy_name,
        [Document(page_content="chunk", metadata={"hash": FILE_HASH, "source": copy_name})],
        [],
    )
    _patch_status(monkeypatch, "application/pdf")

    with pytest.raises(ConnectionError, match="vector store down"):
        await phase.copy(ReuseDonor("agent", None, donor_name), IngestionSource("agent", None, copy_name), cat)

    assert handler.deletes == []
    assert _stored_hook_calls(cat.plugin_manager) == []
    ids_after_failure = {p.id for p in handler.collections[COLLECTION]}
    assert {p.id for p in old_points} <= ids_after_failure
    partial = ids_after_failure - {p.id for p in old_points} - {p.id for p in donor_points}
    assert len(partial) == 2

    fail["on"] = False
    result = await phase.copy(ReuseDonor("agent", None, donor_name), IngestionSource("agent", None, copy_name), cat)

    assert result is not None and result.status == "done" and result.processed == 5
    final = [
        p for p in handler.collections[COLLECTION]
        if ((p.payload or {}).get("metadata") or {}).get("source") == copy_name
    ]
    assert len(final) == 5
    assert {p.id for p in final}.isdisjoint(ids_after_failure)
    stored_hooks = _stored_hook_calls(cat.plugin_manager)
    assert len(stored_hooks) == 1
    assert {p.id for p in stored_hooks[0][2][0]} == {p.id for p in final}


# --- copy_origin bounded paging (failing-first before the implementation) -----------------------------------------


def _origin_points(count, source="copy.pdf", origin_index=None, origin_key="origin-key", origin_at=123.5):
    points = _old_points(count, source=source)
    if origin_index is not None:
        points[origin_index].payload["metadata"].update({
            REUSE_ORIGIN_KEY_METADATA: origin_key,
            REUSE_ORIGIN_AT_METADATA: origin_at,
        })
    return points


async def test_embedding_copy_origin_pages_with_finite_limits_and_stops_at_the_origin(tmp_path, monkeypatch):
    monkeypatch.setenv("CAT_INGESTION_POINT_BATCH_SIZE", "2")
    files = _Files(tmp_path)
    handler = _Handler(_origin_points(5, origin_index=3))
    cat = _Cat(files, handler=handler)
    phase = EmbeddingPhase(_rabbit_hole(cat))

    origin = await phase.copy_origin(IngestionSource("agent", None, "copy.pdf"), cat)

    assert origin == ("origin-key", 123.5)
    assert handler.reads and all(r["limit"] == 2 for r in handler.reads)
    assert all(r["limit"] is not None for r in handler.reads)
    assert [r["offset"] for r in handler.reads] == [None, "2"]
    assert all(r["with_vectors"] is False for r in handler.reads)
    assert all(r["metadata"] == {"source": "copy.pdf"} for r in handler.reads)


async def test_embedding_copy_origin_stops_on_the_first_page_when_the_origin_is_there(tmp_path, monkeypatch):
    monkeypatch.setenv("CAT_INGESTION_POINT_BATCH_SIZE", "2")
    files = _Files(tmp_path)
    handler = _Handler(_origin_points(5, origin_index=0))
    cat = _Cat(files, handler=handler)
    phase = EmbeddingPhase(_rabbit_hole(cat))

    origin = await phase.copy_origin(IngestionSource("agent", None, "copy.pdf"), cat)

    assert origin == ("origin-key", 123.5)
    assert len(handler.reads) == 1
    assert handler.reads[0]["limit"] == 2 and handler.reads[0]["offset"] is None


async def test_embedding_copy_origin_pages_all_points_when_no_origin_is_stored(tmp_path, monkeypatch):
    monkeypatch.setenv("CAT_INGESTION_POINT_BATCH_SIZE", "2")
    files = _Files(tmp_path)
    handler = _Handler(_origin_points(5))
    cat = _Cat(files, handler=handler)
    phase = EmbeddingPhase(_rabbit_hole(cat))

    origin = await phase.copy_origin(IngestionSource("agent", None, "copy.pdf"), cat)

    assert origin == (None, None)
    assert [r["limit"] for r in handler.reads] == [2, 2, 2]
    assert [r["offset"] for r in handler.reads] == [None, "2", "4"]


async def test_embedding_copy_origin_returns_none_on_empty_store_or_read_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("CAT_INGESTION_POINT_BATCH_SIZE", "2")
    files = _Files(tmp_path)
    empty = _Handler([])
    cat = _Cat(files, handler=empty)
    phase = EmbeddingPhase(_rabbit_hole(cat))

    assert await phase.copy_origin(IngestionSource("agent", None, "copy.pdf"), cat) == (None, None)
    assert len(empty.reads) == 1 and empty.reads[0]["limit"] == 2 and empty.reads[0]["offset"] is None

    class _FailingHandler(_Handler):
        async def get_all_tenant_points(self, collection_name, limit=None, offset=None, metadata=None, with_vectors=True):
            self.reads.append({
                "collection": collection_name, "limit": limit, "offset": offset,
                "metadata": metadata, "with_vectors": with_vectors,
            })
            raise ConnectionError("vector store down")

    failing = _FailingHandler()
    cat = _Cat(files, handler=failing)
    phase = EmbeddingPhase(_rabbit_hole(cat))

    assert await phase.copy_origin(IngestionSource("agent", None, "copy.pdf"), cat) == (None, None)
    assert len(failing.reads) == 1 and failing.reads[0]["limit"] == 2


# --- optional finalizer hook (GraphRAG derived graph built once after the embedding copy) --------------------------


class _FinalizingHandler(_Handler):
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


async def test_embedding_copy_finalizer_called_once_after_all_pages_and_stale_deletion(tmp_path, monkeypatch):
    monkeypatch.setenv("CAT_INGESTION_POINT_BATCH_SIZE", "2")
    files = _Files(tmp_path)
    donor_name, copy_name = "donor.md", "copy.md"
    handler = _FinalizingHandler(_donor_points(5, source=donor_name) + _old_points(5, source=copy_name))
    cat = _Cat(files, handler=handler)
    phase = EmbeddingPhase(_rabbit_hole(cat))
    chunks.write_chunks(
        files, "agent", None, copy_name,
        [Document(page_content="chunk", metadata={"hash": FILE_HASH, "source": copy_name})],
        [],
    )
    _patch_status(monkeypatch, "text/markdown")

    result = await phase.copy(ReuseDonor("agent", None, donor_name), IngestionSource("agent", None, copy_name), cat)

    assert result is not None and result.status == "done" and result.processed == 5
    assert handler.finalize_calls == [(COLLECTION, copy_name, None)]
    kinds = [call[0] for call in handler.calls]
    assert kinds.count("finalize") == 1
    finalize_at = kinds.index("finalize")
    assert finalize_at > max(i for i, kind in enumerate(kinds) if kind == "upsert")
    assert finalize_at > max(i for i, kind in enumerate(kinds) if kind == "delete")
    assert finalize_at == len(kinds) - 1


async def test_embedding_copy_handler_without_finalizer_still_works(tmp_path, monkeypatch):
    monkeypatch.setenv("CAT_INGESTION_POINT_BATCH_SIZE", "2")
    files = _Files(tmp_path)
    donor_name, copy_name = "donor.md", "copy.md"
    handler = _Handler(_donor_points(3, source=donor_name))
    assert not hasattr(handler, "finalize_source_graph")
    cat = _Cat(files, handler=handler)
    phase = EmbeddingPhase(_rabbit_hole(cat))
    chunks.write_chunks(
        files, "agent", None, copy_name,
        [Document(page_content="chunk", metadata={"hash": FILE_HASH, "source": copy_name})],
        [],
    )
    _patch_status(monkeypatch, "text/markdown")

    result = await phase.copy(ReuseDonor("agent", None, donor_name), IngestionSource("agent", None, copy_name), cat)

    assert result is not None and result.status == "done" and result.processed == 3


async def test_embedding_copy_finalizer_failure_propagates(tmp_path, monkeypatch):
    monkeypatch.setenv("CAT_INGESTION_POINT_BATCH_SIZE", "2")
    files = _Files(tmp_path)
    donor_name, copy_name = "donor.md", "copy.md"
    handler = _FinalizingHandler(
        _donor_points(3, source=donor_name) + _old_points(3, source=copy_name), fail=True,
    )
    cat = _Cat(files, handler=handler)
    phase = EmbeddingPhase(_rabbit_hole(cat))
    chunks.write_chunks(
        files, "agent", None, copy_name,
        [Document(page_content="chunk", metadata={"hash": FILE_HASH, "source": copy_name})],
        [],
    )
    _patch_status(monkeypatch, "text/markdown")

    with pytest.raises(RuntimeError, match="finalize failed"):
        await phase.copy(ReuseDonor("agent", None, donor_name), IngestionSource("agent", None, copy_name), cat)

    assert handler.finalize_calls == [(COLLECTION, copy_name, None)]
    final = [
        p for p in handler.collections[COLLECTION]
        if ((p.payload or {}).get("metadata") or {}).get("source") == copy_name
    ]
    assert len(final) == 3 and all(not str(p.id).startswith("old-") for p in final)


async def test_embedding_copy_finalizer_not_called_when_donor_is_stale(tmp_path, monkeypatch):
    monkeypatch.setenv("CAT_INGESTION_POINT_BATCH_SIZE", "2")
    files = _Files(tmp_path)
    donor_name, copy_name = "donor.md", "copy.md"
    handler = _FinalizingHandler(_donor_points(3, source=donor_name, hash_value="otherhash"))
    cat = _Cat(files, handler=handler)
    phase = EmbeddingPhase(_rabbit_hole(cat))
    chunks.write_chunks(
        files, "agent", None, copy_name,
        [Document(page_content="chunk", metadata={"hash": FILE_HASH, "source": copy_name})],
        [],
    )
    _patch_status(monkeypatch, "text/markdown")

    with pytest.raises(ReuseStale):
        await phase.copy(ReuseDonor("agent", None, donor_name), IngestionSource("agent", None, copy_name), cat)

    assert handler.finalize_calls == []
