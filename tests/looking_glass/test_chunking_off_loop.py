"""Chunking off the event loop and early release of the raw chunks JSON bytes.

Characterization of the pre-change observable behavior (chunk text/order/metadata, the
``_merge_short_chunks`` warning-on-error fallback, the ``read_chunks_payload`` return shape and
the ``_chunks_payload`` JSON format) plus the new behavior: ``_split_text`` awaits the
``before_rabbithole_splits_documents`` hook on the event loop and runs the chunker and the
short-chunk merge on the ingestion lane, and ``read_chunks_payload`` drops the raw JSON bytes
before constructing the ``Document`` objects.
"""
import asyncio
import inspect
import json
import os
import threading
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

import cat.rabbit_hole.chunks as chunks_module
import cat.rabbit_hole.core as core_module
from cat.core_plugins.base_plugin.file_managers.custom import LocalFileManager
from cat.core_plugins.base_plugin.parsers import MimeTypeBasedParser
from cat.db.cruds import ingestions as crud_ingestions
from cat.rabbit_hole import RabbitHole, chunks
from cat.rabbit_hole.phases import IngestionSource


class RecordingPluginManager:
    """Records the thread of every hook call; returns the hook value unchanged (or a scripted result)."""

    def __init__(self, hook_result=None):
        self.calls = []
        self.hook_result = hook_result

    async def execute_hook(self, name, value, *args, caller=None):
        self.calls.append((name, threading.current_thread(), value, args, caller))
        if name == "before_rabbithole_splits_documents" and self.hook_result is not None:
            return self.hook_result
        if name == "rabbithole_converts_source_to_pdf":
            return None
        return value


class RecordingChunker:
    """A deterministic chunker that records the thread where ``split_documents`` runs."""

    def __init__(self, output=None, error=None):
        self.splitter = SimpleNamespace(chunk_size=1000, chunk_overlap=100)
        self.output = output
        self.error = error
        self.calls = []

    async def split_documents(self, documents):
        docs = list(documents)
        self.calls.append((threading.current_thread(), docs))
        if self.error is not None:
            raise self.error
        if self.output is not None:
            return self.output(docs) if callable(self.output) else list(self.output)
        return docs


class EmbeddedRecordingChunker(RecordingChunker):
    """A chunker exposing ``_ensure_embedder`` bound to the event loop it was created on.

    ``_ensure_embedder`` awaits a future created on the main loop: awaiting it from another loop
    raises ``RuntimeError: ... attached to a different loop``, so the test proves the embedder is
    resolved on the main loop before the chunker runs on the ingestion lane.
    """

    def __init__(self, output=None):
        super().__init__(output=output)
        self.ensure_threads = []
        self.embedder = None
        self._loop = asyncio.get_running_loop()
        self._embedder_future = self._loop.create_future()

    async def _ensure_embedder(self):
        self.ensure_threads.append(threading.current_thread())
        if self.embedder is None:
            if asyncio.get_running_loop() is self._loop:
                self._loop.call_soon(self._embedder_future.set_result, "embedder-from-main-loop")
            self.embedder = await self._embedder_future

    async def split_documents(self, documents):
        await self._ensure_embedder()
        return await super().split_documents(documents)


class FakeCat:
    def __init__(self, chunker, plugin_manager, file_manager=None, handlers=None):
        self.agent_key = "agent"
        self.chunker = chunker
        self.plugin_manager = plugin_manager
        self.file_manager = file_manager
        self._handlers = handlers or {}

    async def file_handlers(self):
        return dict(self._handlers)


class MemoryFileManager:
    """In-memory file manager for the chunks JSON round-trip tests."""

    def __init__(self):
        self.files = {}

    def write_file(self, data, path, folder=""):
        if isinstance(data, str):
            data = data.encode("utf-8")
        self.files[(folder, path)] = data
        return True

    def read_file(self, path, folder=""):
        return self.files.get((folder, path))


def _rabbit_hole(cat):
    rabbit_hole = RabbitHole()
    rabbit_hole.cat = cat
    rabbit_hole.stray = None
    return rabbit_hole


@pytest.fixture
def fresh_pool(monkeypatch):
    monkeypatch.setattr(core_module, "_pool", None)
    monkeypatch.setenv("CAT_INGESTION_WORKERS", "1")
    monkeypatch.setenv("CAT_INGESTION_NICENESS", "0")
    yield
    if core_module._pool is not None:
        core_module._pool.shutdown(wait=True)


def _split_fixture():
    docs = [
        Document(page_content="alpha " * 30, metadata={"source": "a.txt", "page": 1}),
        Document(page_content="beta " * 30, metadata={"source": "a.txt", "page": 2}),
    ]
    split = [
        Document(page_content="alpha " * 30, metadata={"source": "a.txt", "page": 1, "chunk_index": 0}),
        Document(page_content="short", metadata={"source": "a.txt", "page": 2, "chunk_index": 1}),
        Document(page_content="beta " * 30, metadata={"source": "a.txt", "page": 2, "chunk_index": 2}),
    ]
    return docs, split


# --- baseline characterization (passes on unchanged code) ---------------------------------------------------------


async def test_split_text_characterization_chunk_outputs(fresh_pool):
    docs, split = _split_fixture()
    plugin_manager = RecordingPluginManager()
    chunker = RecordingChunker(output=split)
    rabbit_hole = _rabbit_hole(FakeCat(chunker, plugin_manager))

    result = await rabbit_hole._split_text(docs)

    assert [(d.page_content, d.metadata) for d in result] == [
        (
            ("alpha " * 30).rstrip() + "\n\nshort",
            {
                "source": "a.txt", "page": 1, "chunk_index": 0,
                "page_start": 2, "page_end": 3,
                "_merge_count": 2, "_is_merged": True,
            },
        ),
        ("beta " * 30, {"source": "a.txt", "page": 2, "chunk_index": 2}),
    ]
    assert [name for name, *_ in plugin_manager.calls] == ["before_rabbithole_splits_documents"]
    assert chunker.calls[0][1] == docs


async def test_split_text_passes_hook_result_to_chunker(fresh_pool):
    docs, _ = _split_fixture()
    hook_docs = [Document(page_content="from hook", metadata={"source": "h.txt"})]
    plugin_manager = RecordingPluginManager(hook_result=hook_docs)
    chunker = RecordingChunker()
    rabbit_hole = _rabbit_hole(FakeCat(chunker, plugin_manager))

    result = await rabbit_hole._split_text(docs)

    assert chunker.calls[0][1] == hook_docs
    assert result == hook_docs


async def test_split_text_propagates_chunker_error(fresh_pool):
    docs, _ = _split_fixture()
    chunker = RecordingChunker(error=RuntimeError("chunk boom"))
    rabbit_hole = _rabbit_hole(FakeCat(chunker, RecordingPluginManager()))

    with pytest.raises(RuntimeError, match="chunk boom"):
        await rabbit_hole._split_text(docs)


async def test_split_text_logs_warning_and_returns_unmerged_chunks_when_merge_raises(fresh_pool, monkeypatch):
    docs, split = _split_fixture()
    chunker = RecordingChunker(output=split)
    rabbit_hole = _rabbit_hole(FakeCat(chunker, RecordingPluginManager()))
    warnings = []
    monkeypatch.setattr(core_module.log, "warning", warnings.append)

    def boom(self, docs, chunker):
        raise RuntimeError("merge boom")

    monkeypatch.setattr(RabbitHole, "_merge_short_chunks", boom)

    result = await rabbit_hole._split_text(docs)

    assert result == split
    assert warnings == ["Error merging short chunks: merge boom. Proceeding with original chunks."]


def test_read_chunks_payload_characterization_shape_and_entries():
    files = MemoryFileManager()
    docs = [
        Document(page_content="uno", metadata={"source": "doc.pdf", "page": 1}),
        Document(page_content="due ü", metadata={"source": "doc.pdf", "page": 2}),
    ]
    images = [
        {"image_bytes": b"\x89PNG", "image_base64": "ignored", "image_mime_type": "image/png"},
        {"image_bytes": b"\xff\xd8", "image_mime_type": "image/jpeg"},
    ]
    chunks.write_chunks(files, "a1", "c1", "doc.pdf", docs, images)

    read_docs, entries = chunks.read_chunks_payload(files, "a1", "c1", "doc.pdf")

    assert [(d.page_content, d.metadata) for d in read_docs] == [
        ("uno", {"source": "doc.pdf", "page": 1}),
        ("due ü", {"source": "doc.pdf", "page": 2}),
    ]
    assert entries == [
        {"image_mime_type": "image/png"},
        {"image_mime_type": "image/jpeg"},
    ]
    assert all("image_bytes" not in entry and "image_base64" not in entry for entry in entries)


def test_read_chunks_payload_missing_raises_file_not_found():
    files = MemoryFileManager()

    with pytest.raises(FileNotFoundError, match="No chunks stored"):
        chunks.read_chunks_payload(files, "a1", None, "doc.pdf")


def test_chunks_payload_json_format_unchanged():
    docs = [Document(page_content="hello", metadata={"source": "doc.pdf"})]
    images = [{"image_bytes": b"img", "image_base64": "ignored", "image_mime_type": "image/png"}]

    payload = json.loads(chunks._chunks_payload(docs, images))

    assert payload == {
        "docs": [{"id": None, "metadata": {"source": "doc.pdf"}, "page_content": "hello", "type": "Document"}],
        "images": [{"image_mime_type": "image/png"}],
    }


# --- failing-first proofs for the new behavior --------------------------------------------------------------------


async def test_split_text_runs_chunker_and_merge_on_ingestion_lane_and_hook_on_loop(fresh_pool, monkeypatch):
    docs, split = _split_fixture()
    loop_thread = threading.current_thread()
    plugin_manager = RecordingPluginManager()
    chunker = RecordingChunker(output=split)
    rabbit_hole = _rabbit_hole(FakeCat(chunker, plugin_manager))

    merge_threads = []
    original_merge = RabbitHole._merge_short_chunks

    def spy_merge(self, docs, chunker):
        merge_threads.append(threading.current_thread())
        return original_merge(self, docs, chunker)

    monkeypatch.setattr(RabbitHole, "_merge_short_chunks", spy_merge)

    await rabbit_hole._split_text(docs)

    hook_thread = plugin_manager.calls[0][1]
    chunker_thread = chunker.calls[0][0]
    assert hook_thread is loop_thread
    assert chunker_thread is not loop_thread
    assert chunker_thread.name.startswith("cat-ingestion")
    assert merge_threads and merge_threads[0] is not loop_thread
    assert merge_threads[0].name.startswith("cat-ingestion")


async def test_split_text_resolves_embedded_chunker_embedder_on_main_loop(fresh_pool):
    docs, split = _split_fixture()
    loop_thread = threading.current_thread()
    plugin_manager = RecordingPluginManager()
    chunker = EmbeddedRecordingChunker(output=split)
    rabbit_hole = _rabbit_hole(FakeCat(chunker, plugin_manager))

    result = await rabbit_hole._split_text(docs)

    assert plugin_manager.calls[0][1] is loop_thread
    assert chunker.ensure_threads[0] is loop_thread
    assert chunker.embedder == "embedder-from-main-loop"
    assert chunker.calls[0][0] is not loop_thread
    assert chunker.calls[0][0].name.startswith("cat-ingestion")
    assert [(d.page_content, d.metadata) for d in result] == [
        (
            ("alpha " * 30).rstrip() + "\n\nshort",
            {
                "source": "a.txt", "page": 1, "chunk_index": 0,
                "page_start": 2, "page_end": 3,
                "_merge_count": 2, "_is_merged": True,
            },
        ),
        ("beta " * 30, {"source": "a.txt", "page": 2, "chunk_index": 2}),
    ]


def test_read_chunks_payload_releases_raw_bytes_before_constructing_documents(monkeypatch):
    files = MemoryFileManager()
    docs = [Document(page_content="hello", metadata={"source": "doc.pdf"})]
    chunks.write_chunks(files, "a1", None, "doc.pdf", docs, [])

    real_document = chunks_module.Document
    raw_present_at_construction = []

    def spy_document(**kwargs):
        frame = inspect.currentframe()
        present = None
        while frame is not None:
            if frame.f_code.co_name == "read_chunks_payload":
                present = "raw" in frame.f_locals
                break
            frame = frame.f_back
        raw_present_at_construction.append(present)
        return real_document(**kwargs)

    monkeypatch.setattr(chunks_module, "Document", spy_document)

    read_docs, entries = chunks.read_chunks_payload(files, "a1", None, "doc.pdf")

    assert [d.page_content for d in read_docs] == ["hello"]
    assert entries == []
    assert raw_present_at_construction == [False]


async def test_chunker_error_aborts_transaction_and_cleans_staging(tmp_path, monkeypatch):
    files = LocalFileManager()
    files._root_dir = str(tmp_path)
    old_docs = [Document(page_content="old", metadata={"source": "doc.md"})]
    with chunks.ArtifactTransaction(files, "agent", None, "doc.md", page_artifacts=False) as tx:
        tx.write_image(0, b"old-img")
        tx.write_chunks(old_docs, [{"image_mime_type": "image/png"}])
    old_names = sorted(os.listdir(os.path.join(files._root_dir, "agent", chunks.FOLDER)))

    def fake_parse(self, blob):
        return [Document(page_content="new content", metadata={"source": "doc.md"})]

    monkeypatch.setattr(MimeTypeBasedParser, "parse", fake_parse)

    async def get_status(agent_id, chat_id, name):
        return {"content_type": "text/markdown", "metadata": {}}

    monkeypatch.setattr(crud_ingestions, "get_status", get_status)

    chunker = RecordingChunker(error=RuntimeError("chunk boom"))
    cat = FakeCat(chunker, RecordingPluginManager(), file_manager=files)
    rabbit_hole = _rabbit_hole(cat)
    source = IngestionSource("agent", None, "doc.md")
    rabbit_hole._pending = (source.name, b"new content")

    with pytest.raises(RuntimeError, match="chunk boom"):
        await rabbit_hole._parsing_chunking(source)

    names = sorted(os.listdir(os.path.join(files._root_dir, "agent", chunks.FOLDER)))
    assert names == old_names
    assert not any(".staging." in name for name in names)
    docs, images = chunks.read_chunks(files, "agent", None, "doc.md")
    assert [d.page_content for d in docs] == ["old"]
    assert images[0]["image_bytes"] == b"old-img"
