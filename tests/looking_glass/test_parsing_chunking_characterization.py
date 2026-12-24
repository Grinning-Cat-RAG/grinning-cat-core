"""Baseline characterization of the parsing/chunking phase before PDF page streaming.

These tests pin the behavior that must stay unchanged when the PDF page-streaming path is
wired into ``ParsingChunkingPhase``: the non-PDF ``_parse_to_docs`` path (parser dispatch,
image collection hook, payload stripping, source propagation, chunking), the non-PDF
``_parsing_chunking`` artifacts and pending chunks, and the non-PDF copy/delete/diagnose
lifecycle. They pass on the code before the streaming integration.
"""
from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest
from langchain_core.document_loaders import BaseBlobParser
from langchain_core.documents import Document

from cat.core_plugins.base_plugin.file_managers.custom import LocalFileManager
from cat.db.cruds import ingestions as crud_ingestions
from cat.rabbit_hole import RabbitHole, chunks
from cat.rabbit_hole.phases import IngestionSource, ParsingChunkingPhase, ReuseDonor

LONG_TEXT = (
    "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike "
    "november oscar papa quebec romeo sierra tango uniform victor whiskey xray yankee zulu "
    "amber bronze copper diamond emerald feldspar garnet hematite ivory jade kyanite lapis "
    "marble nephrite onyx pearl quartz ruby sapphire topaz umber violet wulfenite xenotime "
    "yellow zircon"
)
CLEAN_A = (
    "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike "
    "november oscar papa quebec romeo sierra tango uniform victor whiskey xray yankee zulu "
    "amber bronze copper diamond emerald feldspar garnet hematite ivory jade kyanite lapis "
    "marble nephrite onyx pearl quartz ruby sapphire topaz umber violet wulfenite xenotime "
    "yellow zircon"
)
CLEAN_B = (
    "acorn birch cedar dogwood elm fir ginkgo hazel ironwood juniper kauri larch maple "
    "nutmeg oak pine quince redwood spruce teak ulmus viburnum willow xylem yew zelkova "
    "aster bluebell crocus daffodil edelweiss foxglove geranium hyacinth iris jasmine "
    "lavender marigold narcissus orchid peony queen anne rose snowdrop tulip violet "
    "wisteria yarrow zinnia"
)


class RecordingChunker:
    """A chunker that records the Documents it receives and returns them unchanged."""

    def __init__(self):
        self.inputs = []
        self.splitter = SimpleNamespace(chunk_size=1000, chunk_overlap=0)

    async def split_documents(self, documents):
        docs = list(documents)
        self.inputs.append(docs)
        return docs


class PassThroughPluginManager:
    """A plugin manager whose hooks return the carrier (optionally injecting images)."""

    def __init__(self, images=None):
        self.calls = []
        self.images = images

    async def execute_hook(self, name, value, *args, caller=None):
        if name == "rabbithole_converts_source_to_pdf":
            return None
        self.calls.append((name, value, args))
        if name == "rabbithole_collects_document_images" and self.images is not None:
            return list(self.images)
        return value


class FakeEmbedder:
    max_input_tokens = 1000
    size = 1024
    name = "fake-embedder"

    def _estimate_tokens(self, text):
        return len(text.split())


class FakeLizard:
    def __init__(self, embedder=None):
        self._embedder = embedder or FakeEmbedder()

    async def embedder(self):
        return self._embedder


class FakeCat:
    def __init__(self, file_manager, handlers=None, chunker=None, plugin_manager=None):
        self.agent_key = "agent"
        self.file_manager = file_manager
        self._handlers = handlers or {}
        self.chunker = chunker or RecordingChunker()
        self.plugin_manager = plugin_manager or PassThroughPluginManager()
        self.lizard = FakeLizard()

    async def file_handlers(self):
        return dict(self._handlers)


class FakeParser(BaseBlobParser):
    def __init__(self, docs):
        self.docs = docs

    def lazy_parse(self, blob):
        yield from self.docs


def _files(tmp_path):
    files = LocalFileManager()
    files._root_dir = str(tmp_path)
    return files


async def test_characterization_non_pdf_parse_to_docs_path(tmp_path):
    files = _files(tmp_path)
    parsed_doc = Document(
        page_content=LONG_TEXT,
        metadata={"image_base64": "aGVsbG8=", "image_mime_type": "image/png", "keep": "me"},
    )
    images = [{"image_bytes": b"hello", "image_base64": "aGVsbG8=", "image_mime_type": "image/png"}]
    plugin_manager = PassThroughPluginManager(images=images)
    chunker = RecordingChunker()
    cat = FakeCat(
        files,
        handlers={"text/markdown": FakeParser([parsed_doc])},
        chunker=chunker,
        plugin_manager=plugin_manager,
    )
    rabbit_hole = RabbitHole()
    rabbit_hole.cat = cat
    rabbit_hole.stray = None

    docs, returned_images = await rabbit_hole._parse_to_docs("doc.md", b"hello world", "text/markdown")

    assert returned_images == images
    assert [name for name, *_ in plugin_manager.calls].count("rabbithole_collects_document_images") == 1
    assert len(chunker.inputs) == 1
    chunker_doc = chunker.inputs[0][0]
    assert chunker_doc.metadata["source"] == "doc.md"
    assert "image_base64" not in chunker_doc.metadata
    assert chunker_doc.metadata["keep"] == "me"
    assert docs and docs[0].page_content == LONG_TEXT


async def test_characterization_parsing_chunking_non_pdf_writes_chunks_and_pending(tmp_path, monkeypatch):
    files = _files(tmp_path)
    chunker = RecordingChunker()
    cat = FakeCat(files, chunker=chunker)
    rabbit_hole = RabbitHole()
    rabbit_hole.cat = cat
    rabbit_hole.stray = None
    source = IngestionSource("agent", None, "doc.md")
    data = b"the same bytes " * 20
    files.write_file(data, "doc.md", "agent")
    rabbit_hole._pending = (source.name, data)

    async def fake_parse(self, source_name, file_bytes, content_type, transaction=None):
        return (
            [Document(page_content=LONG_TEXT)],
            [{"image_bytes": b"img", "image_mime_type": "image/png"}],
        )

    async def get_status(agent_id, chat_id, name):
        return {"content_type": "text/markdown", "metadata": {}}

    monkeypatch.setattr(RabbitHole, "_parse_to_docs", fake_parse)
    monkeypatch.setattr(crud_ingestions, "get_status", get_status)

    result = await rabbit_hole._parsing_chunking(source)

    assert result.status == "done"
    docs, images = chunks.read_chunks(files, "agent", None, "doc.md")
    assert docs and docs[0].page_content == LONG_TEXT
    assert images[0]["image_bytes"] == b"img"
    assert rabbit_hole._pending_chunks is not None
    assert rabbit_hole._pending_chunks[0] == "doc.md"
    assert chunks.read_page_count(files, "agent", None, "doc.md") is None
    assert chunks.list_page_artifacts(files, "agent", None, "doc.md") == []


async def test_characterization_copy_delete_diagnose_non_pdf(tmp_path, monkeypatch):
    files = _files(tmp_path)
    plugin_manager = PassThroughPluginManager()
    cat = FakeCat(files, plugin_manager=plugin_manager)
    rabbit_hole = RabbitHole()
    rabbit_hole.cat = cat
    rabbit_hole.stray = None
    phase = ParsingChunkingPhase(rabbit_hole)
    data = b"the same bytes " * 20
    file_hash = hashlib.sha256(data).hexdigest()
    copy = IngestionSource("agent", None, "copy.md")
    chunks.write_source_bytes(files, "agent", None, "copy.md", data)
    chunks.write_chunks(
        files, "agent", None, "donor.md",
        [Document(page_content=LONG_TEXT, metadata={"hash": file_hash, "source": "donor.md"})],
        [{"image_bytes": b"img", "image_mime_type": "image/png"}],
    )

    async def get_status(agent_id, chat_id, name):
        return {"content_type": "text/markdown", "metadata": {}}

    monkeypatch.setattr(crud_ingestions, "get_status", get_status)

    result = await phase.copy(ReuseDonor("agent", None, "donor.md"), copy, cat)

    assert result is not None and result.status == "done"
    docs, images = chunks.read_chunks(files, "agent", None, "copy.md")
    assert docs[0].metadata["source"] == "copy.md"
    assert docs[0].metadata["hash"] == file_hash
    assert images[0]["image_bytes"] == b"img"
    assert rabbit_hole._pending_chunks is not None
    assert rabbit_hole._pending_chunks[0] == "copy.md"

    await rabbit_hole.delete_parsing_chunking(copy, cat)

    with pytest.raises(FileNotFoundError):
        chunks.read_chunks(files, "agent", None, "copy.md")
    assert chunks.read_source_bytes(files, "agent", None, "copy.md") is None
    assert any(name == "rabbithole_deletes_source_images" for name, *_ in plugin_manager.calls)

    clean = IngestionSource("agent", None, "clean.md")
    clean_data = b"clean source bytes"
    clean_hash = hashlib.sha256(clean_data).hexdigest()
    files.write_file(clean_data, "clean.md", "agent")
    chunks.write_chunks(
        files, "agent", None, "clean.md",
        [
            Document(page_content=CLEAN_A, metadata={"source": "clean.md", "hash": clean_hash}),
            Document(page_content=CLEAN_B, metadata={"source": "clean.md", "hash": clean_hash}),
        ],
        [],
    )

    diagnosis = await rabbit_hole.diagnose_parsing_chunking(clean, cat)

    assert diagnosis.status == "ok"
    assert not any(finding.code.startswith("parsing.page") for finding in diagnosis.findings)
