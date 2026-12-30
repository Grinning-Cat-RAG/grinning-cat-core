"""Integration tests for PDF page streaming in ``ParsingChunkingPhase`` (todo 4).

Covers the streaming ``_parse_to_docs`` path (page artifacts staged, images staged immediately,
text-only chunker input, exact reconstruction), the ``_parsing_chunking`` transaction lifecycle,
the dedup copy guard and streaming copy, delete, diagnosis and the shared page-required MIME
predicate.
"""
from __future__ import annotations

import hashlib
import json
import os
from types import SimpleNamespace

import pymupdf
import pytest
from langchain_core.document_loaders import BaseBlobParser, Blob
from langchain_core.documents import Document

from cat.core_plugins.base_plugin.file_managers.custom import LocalFileManager
from cat.core_plugins.base_plugin.parsers.pdf_parser import PyMuPDFParser
from cat.core_plugins.base_plugin.parsers.pdf_streaming import PdfParseError, PdfStreamingOptions
from cat.db.cruds import ingestions as crud_ingestions
from cat.rabbit_hole import RabbitHole, chunks, engine
from cat.rabbit_hole import core as rabbit_hole_core
from cat.rabbit_hole import phases as phases_module
from cat.rabbit_hole.phases import (
    IngestionSource,
    ParsingChunkingPhase,
    ReuseDonor,
    ReuseStale,
)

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
    def __init__(self):
        self.inputs = []
        self.splitter = SimpleNamespace(chunk_size=1000, chunk_overlap=0)

    async def split_documents(self, documents):
        docs = list(documents)
        self.inputs.append(docs)
        return docs


class PassThroughPluginManager:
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


class FakePdfProvider:
    """A page provider returning scripted per-page Documents and image records."""

    def __init__(self, pages, images_per_page=None, *, mode="page", delimiter="\n\n", finalize=None):
        self.pages = pages
        self.images_per_page = images_per_page or {}
        self.mode = mode
        self.delimiter = delimiter
        self.finalize = finalize
        self.parse_calls = []
        self.finalize_calls = []

    def pdf_streaming_options(self):
        return PdfStreamingOptions(mode=self.mode, pages_delimiter=self.delimiter)

    def parse_pdf_page(self, page_pdf, page_index, metadata):
        self.parse_calls.append((page_index, page_pdf, dict(metadata)))
        docs = [
            Document(page_content=doc.page_content, metadata=dict(doc.metadata))
            for doc in self.pages[page_index]
        ]
        images = [dict(image) for image in self.images_per_page.get(page_index, [])]
        return docs, images

    def finalize_pdf_documents(self, documents):
        self.finalize_calls.append([(doc.page_content, dict(doc.metadata)) for doc in documents])
        if self.finalize is not None:
            return self.finalize(documents)
        return documents


class RecordingFileManager(LocalFileManager):
    def __init__(self):
        super().__init__()
        self.calls = []

    def read_file(self, remote_filename, remote_root_dir=None):
        self.calls.append(("read", os.path.join(remote_root_dir or "", remote_filename)))
        return super().read_file(remote_filename, remote_root_dir)

    def write_file(self, file_content, remote_filename, remote_root_dir=None):
        self.calls.append(("write", os.path.join(remote_root_dir or "", remote_filename)))
        return super().write_file(file_content, remote_filename, remote_root_dir)

    def remove_file(self, file_path):
        self.calls.append(("remove", file_path))
        return super().remove_file(file_path)


def _files(tmp_path, manager_class=LocalFileManager):
    files = manager_class()
    files._root_dir = str(tmp_path)
    return files


def _rabbit_hole_names(files, folder="agent"):
    path = os.path.join(files._root_dir, folder, chunks.FOLDER)
    return sorted(os.listdir(path)) if os.path.isdir(path) else []


def _pdf_bytes(tmp_path, pages=3, prefix="Page"):
    path = tmp_path / "fixture.pdf"
    doc = pymupdf.open()
    try:
        for number in range(1, pages + 1):
            page = doc.new_page()
            page.insert_text(
                (72, 72),
                f"{prefix} {number} alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu",
            )
        doc.save(path)
    finally:
        doc.close()
    return path.read_bytes()


def _zero_page_pdf_bytes():
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [] /Count 0 >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def _rabbit_hole(cat):
    rabbit_hole = RabbitHole()
    rabbit_hole.cat = cat
    rabbit_hole.stray = None
    return rabbit_hole


async def _status(content_type, metadata=None):
    return {"content_type": content_type, "metadata": metadata or {}}


def _patch_status(monkeypatch, content_type, metadata=None):
    async def get_status(agent_id, chat_id, name):
        return {"content_type": content_type, "metadata": metadata or {}}

    monkeypatch.setattr(crud_ingestions, "get_status", get_status)


def _commit_artifacts(files, source, pages=(), images=(), docs=None, image_entries=None):
    docs = docs if docs is not None else [Document(page_content=LONG_TEXT)]
    image_entries = image_entries if image_entries is not None else [
        {"image_mime_type": "image/png"} for _ in images
    ]
    with chunks.ArtifactTransaction(files, "agent", None, source) as tx:
        for number, data in pages:
            tx.write_page(number, data)
        for index, data in enumerate(images):
            tx.write_image(index, data)
        tx.write_chunks(docs, image_entries)


# --- streaming _parse_to_docs ------------------------------------------------------------------------------------


async def test_parse_to_docs_streams_pdf_pages_stages_artifacts_and_reconstructs_exactly(tmp_path):
    files = _files(tmp_path)
    pdf_bytes = _pdf_bytes(tmp_path, pages=3)
    chunker = RecordingChunker()
    plugin_manager = PassThroughPluginManager()
    cat = FakeCat(
        files,
        handlers={"application/pdf": PyMuPDFParser()},
        chunker=chunker,
        plugin_manager=plugin_manager,
    )
    rabbit_hole = _rabbit_hole(cat)
    tx = chunks.ArtifactTransaction(files, "agent", None, "doc.pdf")

    docs, images = await rabbit_hole._parse_to_docs(
        "doc.pdf", pdf_bytes, "application/pdf", transaction=tx,
    )

    sha = chunks.source_id("doc.pdf")
    staged = _rabbit_hole_names(files)
    assert f"{sha}.staging.page1.pdf" in staged
    assert f"{sha}.staging.page2.pdf" in staged
    assert f"{sha}.staging.page3.pdf" in staged
    assert f"{sha}.pages.json" not in staged
    assert images == []
    assert [name for name, *_ in plugin_manager.calls].count("rabbithole_collects_document_images") == 0
    assert len(chunker.inputs) == 1
    assert all(doc.page_content.strip() for doc in chunker.inputs[0])

    expected_super = list(
        PyMuPDFParser().lazy_parse(Blob(data=pdf_bytes, mimetype="application/pdf", path="doc.pdf"))
    )
    expected_chunker = RecordingChunker()
    expected_rabbit_hole = _rabbit_hole(FakeCat(files, chunker=expected_chunker))
    expected_docs = await expected_rabbit_hole._split_text(docs=expected_super)
    assert [(doc.page_content, doc.metadata) for doc in docs] == [
        (doc.page_content, doc.metadata) for doc in expected_docs
    ]
    assert all("page" not in doc.metadata and "page_number" not in doc.metadata for doc in docs)

    tx.write_chunks(docs, images)
    tx.commit()

    assert chunks.read_page_count(files, "agent", None, "doc.pdf") == 3
    assert len(chunks.list_page_artifacts(files, "agent", None, "doc.pdf")) == 3
    assert not any(".staging." in name for name in _rabbit_hole_names(files))
    for page in range(1, 4):
        page_bytes = chunks.read_page(files, "agent", None, "doc.pdf", page)
        one = pymupdf.open(stream=page_bytes, filetype="pdf")
        try:
            assert one.page_count == 1
            assert f"Page {page} alpha beta gamma" in one.load_page(0).get_text()
        finally:
            one.close()


async def test_parse_to_docs_streaming_filters_empty_image_documents_and_stages_images(tmp_path):
    files = _files(tmp_path)
    provider = FakePdfProvider(
        pages=[
            [
                Document(page_content=LONG_TEXT, metadata={"page_number": 1, "languages": ["eng"]}),
                Document(page_content="", metadata={"page_number": 1, "image_mime_type": "image/png"}),
            ],
            [
                Document(page_content=CLEAN_B, metadata={"page_number": 2, "languages": ["ita"]}),
                Document(page_content="   ", metadata={"page_number": 2}),
            ],
        ],
        images_per_page={
            0: [{"image_bytes": b"img-0", "image_mime_type": "image/png", "metadata": {"page_number": 1}}],
            1: [{"image_bytes": b"img-1", "image_mime_type": "image/jpeg", "metadata": {"page_number": 2}}],
        },
    )
    chunker = RecordingChunker()
    plugin_manager = PassThroughPluginManager()
    cat = FakeCat(
        files,
        handlers={"application/pdf": provider},
        chunker=chunker,
        plugin_manager=plugin_manager,
    )
    rabbit_hole = _rabbit_hole(cat)
    tx = chunks.ArtifactTransaction(files, "agent", None, "doc.pdf")
    pdf_bytes = _pdf_bytes(tmp_path, pages=2)

    docs, images = await rabbit_hole._parse_to_docs(
        "doc.pdf", pdf_bytes, "application/pdf", transaction=tx,
    )

    sha = chunks.source_id("doc.pdf")
    staged = _rabbit_hole_names(files)
    assert f"{sha}.staging.page1.pdf" in staged
    assert f"{sha}.staging.page2.pdf" in staged
    assert f"{sha}.staging.img0" in staged
    assert f"{sha}.staging.img1" in staged
    assert [call[0] for call in provider.parse_calls] == [0, 1]
    assert all(call[2]["source"] == "doc.pdf" for call in provider.parse_calls)
    assert len(provider.finalize_calls) == 1
    assert [text for text, _ in provider.finalize_calls[0]] == [LONG_TEXT, "", CLEAN_B, "   "]
    assert [name for name, *_ in plugin_manager.calls].count("rabbithole_collects_document_images") == 0

    assert len(images) == 2
    assert all("image_bytes" not in image and "image_base64" not in image for image in images)
    assert [image["image_mime_type"] for image in images] == ["image/png", "image/jpeg"]
    assert [image["metadata"]["page_number"] for image in images] == [1, 2]

    assert len(chunker.inputs) == 1
    chunker_docs = chunker.inputs[0]
    assert [doc.page_content for doc in chunker_docs] == [LONG_TEXT, CLEAN_B]
    assert [doc.metadata["page_number"] for doc in chunker_docs] == [1, 2]
    assert [doc.metadata["languages"] for doc in chunker_docs] == [["eng"], ["ita"]]

    tx.write_chunks(docs, images)
    tx.commit()

    assert chunks.read_page_count(files, "agent", None, "doc.pdf") == 2
    for page in (1, 2):
        page_bytes = chunks.read_page(files, "agent", None, "doc.pdf", page)
        assert page_bytes is not None and page_bytes.startswith(b"%PDF")
        one = pymupdf.open(stream=page_bytes, filetype="pdf")
        try:
            assert one.page_count == 1
        finally:
            one.close()
    read_docs, read_images = chunks.read_chunks(files, "agent", None, "doc.pdf")
    assert [doc.page_content for doc in read_docs] == [LONG_TEXT, CLEAN_B]
    assert [image["image_bytes"] for image in read_images] == [b"img-0", b"img-1"]
    payload = json.loads(files.read_file(f".rabbithole/{sha}.json", "agent"))
    assert all("image_bytes" not in image and "image_base64" not in image for image in payload["images"])


async def test_parse_to_docs_streaming_single_mode_reconstruction_uses_delimiter_and_first_metadata(tmp_path):
    files = _files(tmp_path)
    provider = FakePdfProvider(
        pages=[
            [Document(page_content="  first page  ", metadata={"page": 0, "source": "doc.pdf", "format": "PDF 1.7"})],
            [Document(page_content="second page", metadata={"page": 1, "source": "doc.pdf", "format": "PDF 1.7"})],
        ],
        mode="single",
        delimiter="\n--PAGE--\n",
    )
    chunker = RecordingChunker()
    cat = FakeCat(files, handlers={"application/pdf": provider}, chunker=chunker)
    rabbit_hole = _rabbit_hole(cat)
    tx = chunks.ArtifactTransaction(files, "agent", None, "doc.pdf")
    pdf_bytes = _pdf_bytes(tmp_path, pages=2)

    docs, images = await rabbit_hole._parse_to_docs(
        "doc.pdf", pdf_bytes, "application/pdf", transaction=tx,
    )

    assert images == []
    assert len(chunker.inputs) == 1
    [reconstructed] = chunker.inputs[0]
    assert reconstructed.page_content == "first page\n--PAGE--\nsecond page"
    assert reconstructed.metadata == {
        "source": "doc.pdf",
        "format": "PDF 1.7",
        "page_start": 1,
        "page_end": 2,
    }
    assert "page" not in reconstructed.metadata and "page_number" not in reconstructed.metadata
    assert docs and docs[0].page_content == reconstructed.page_content
    tx.abort()


async def test_parse_to_docs_non_pdf_with_transaction_does_not_stage_pages(tmp_path):
    files = _files(tmp_path)
    plugin_manager = PassThroughPluginManager(images=[{"image_bytes": b"img", "image_mime_type": "image/png"}])
    chunker = RecordingChunker()
    cat = FakeCat(
        files,
        handlers={"text/plain": FakeParser([Document(page_content=LONG_TEXT)])},
        chunker=chunker,
        plugin_manager=plugin_manager,
    )
    rabbit_hole = _rabbit_hole(cat)
    tx = chunks.ArtifactTransaction(files, "agent", None, "doc.txt", page_artifacts=False)

    docs, images = await rabbit_hole._parse_to_docs(
        "doc.txt", b"hello", "text/plain", transaction=tx,
    )

    assert images == [{"image_bytes": b"img", "image_mime_type": "image/png"}]
    assert [name for name, *_ in plugin_manager.calls].count("rabbithole_collects_document_images") == 1
    assert not any(".staging.page" in name for name in _rabbit_hole_names(files))
    tx.write_chunks(docs, images)
    tx.commit()
    assert chunks.read_page_count(files, "agent", None, "doc.txt") is None
    assert chunks.list_page_artifacts(files, "agent", None, "doc.txt") == []
    assert not any(name.endswith(".pages.json") for name in _rabbit_hole_names(files))


async def test_parse_to_docs_streaming_corrupt_pdf_aborts_and_preserves_old_artifacts(tmp_path):
    files = _files(tmp_path)
    _commit_artifacts(
        files, "doc.pdf", pages=[(1, b"%PDF-old")], images=[b"old-img"],
        docs=[Document(page_content="old")],
    )
    old_names = _rabbit_hole_names(files)
    cat = FakeCat(files, handlers={"application/pdf": PyMuPDFParser()})
    rabbit_hole = _rabbit_hole(cat)
    tx = chunks.ArtifactTransaction(files, "agent", None, "doc.pdf")

    with pytest.raises(PdfParseError):
        await rabbit_hole._parse_to_docs("doc.pdf", b"not a pdf", "application/pdf", transaction=tx)
    tx.abort()

    assert _rabbit_hole_names(files) == old_names
    assert chunks.read_page(files, "agent", None, "doc.pdf", 1) == b"%PDF-old"
    docs, images = chunks.read_chunks(files, "agent", None, "doc.pdf")
    assert docs[0].page_content == "old" and images[0]["image_bytes"] == b"old-img"


async def test_parse_to_docs_streaming_zero_page_pdf_writes_count_zero(tmp_path):
    files = _files(tmp_path)
    cat = FakeCat(files, handlers={"application/pdf": PyMuPDFParser()})
    rabbit_hole = _rabbit_hole(cat)
    tx = chunks.ArtifactTransaction(files, "agent", None, "zero.pdf")

    docs, images = await rabbit_hole._parse_to_docs(
        "zero.pdf", _zero_page_pdf_bytes(), "application/pdf", transaction=tx,
    )

    assert docs == [] and images == []
    tx.write_chunks(docs, images)
    tx.commit()
    assert chunks.read_page_count(files, "agent", None, "zero.pdf") == 0
    assert chunks.list_page_artifacts(files, "agent", None, "zero.pdf") == []


# --- _parsing_chunking transaction lifecycle ----------------------------------------------------------------------


async def test_parsing_chunking_commits_pdf_pages_and_chunks(tmp_path, monkeypatch):
    files = _files(tmp_path)
    pdf_bytes = _pdf_bytes(tmp_path, pages=3)
    chunker = RecordingChunker()
    cat = FakeCat(files, handlers={"application/pdf": PyMuPDFParser()}, chunker=chunker)
    rabbit_hole = _rabbit_hole(cat)
    source = IngestionSource("agent", None, "doc.pdf")
    rabbit_hole._pending = (source.name, pdf_bytes)
    _patch_status(monkeypatch, "application/pdf")

    result = await rabbit_hole._parsing_chunking(source)

    assert result.status == "done"
    assert chunks.read_page_count(files, "agent", None, "doc.pdf") == 3
    assert len(chunks.list_page_artifacts(files, "agent", None, "doc.pdf")) == 3
    assert not any(".staging." in name for name in _rabbit_hole_names(files))
    docs, images = chunks.read_chunks(files, "agent", None, "doc.pdf")
    assert docs and images == []
    assert rabbit_hole._pending_chunks is not None
    assert rabbit_hole._pending_chunks[0] == "doc.pdf"
    assert len(chunker.inputs) == 1
    assert all(doc.page_content.strip() for doc in chunker.inputs[0])


async def test_parsing_chunking_streaming_pdf_keeps_reference_entries_in_pending_chunks(tmp_path, monkeypatch):
    files = _files(tmp_path)
    provider = FakePdfProvider(
        pages=[[Document(page_content=LONG_TEXT, metadata={"page_number": 1})]],
        images_per_page={0: [{"image_bytes": b"img", "image_mime_type": "image/png"}]},
    )
    cat = FakeCat(files, handlers={"application/pdf": provider})
    rabbit_hole = _rabbit_hole(cat)
    source = IngestionSource("agent", None, "doc.pdf")
    rabbit_hole._pending = (source.name, _pdf_bytes(tmp_path, pages=1))
    _patch_status(monkeypatch, "application/pdf")

    result = await rabbit_hole._parsing_chunking(source)

    assert result.status == "done"
    assert chunks.read_page_count(files, "agent", None, "doc.pdf") == 1
    docs, images = chunks.read_chunks(files, "agent", None, "doc.pdf")
    assert docs and images[0]["image_bytes"] == b"img"
    pending = rabbit_hole._pending_chunks
    assert pending is not None and pending[0] == "doc.pdf"
    assert pending[2] == [{"image_mime_type": "image/png"}]
    assert all("image_bytes" not in entry and "image_base64" not in entry for entry in pending[2])
    assert files.read_file(
        f".rabbithole/{chunks.source_id('doc.pdf')}.img0", "agent",
    ) == b"img"


async def test_parse_to_docs_stages_pages_before_split_and_abort_preserves_old_artifacts(tmp_path, monkeypatch):
    files = _files(tmp_path)
    pdf_bytes = _pdf_bytes(tmp_path, pages=2)
    _commit_artifacts(
        files, "doc.pdf", pages=[(1, b"%PDF-old")], images=[b"old-img"],
        docs=[Document(page_content="old")],
    )
    old_names = _rabbit_hole_names(files)
    cat = FakeCat(files, handlers={"application/pdf": PyMuPDFParser()})
    rabbit_hole = _rabbit_hole(cat)
    tx = chunks.ArtifactTransaction(files, "agent", None, "doc.pdf")

    async def failing_split(self, docs):
        raise RuntimeError("split failed")

    monkeypatch.setattr(RabbitHole, "_split_text", failing_split)

    with pytest.raises(RuntimeError, match="split failed"):
        await rabbit_hole._parse_to_docs("doc.pdf", pdf_bytes, "application/pdf", transaction=tx)

    sha = chunks.source_id("doc.pdf")
    staged = _rabbit_hole_names(files)
    assert f"{sha}.staging.page1.pdf" in staged
    assert f"{sha}.staging.page2.pdf" in staged
    assert chunks.read_page(files, "agent", None, "doc.pdf", 1) == b"%PDF-old"

    tx.abort()

    assert _rabbit_hole_names(files) == old_names
    assert chunks.read_page(files, "agent", None, "doc.pdf", 1) == b"%PDF-old"
    docs, images = chunks.read_chunks(files, "agent", None, "doc.pdf")
    assert docs[0].page_content == "old" and images[0]["image_bytes"] == b"old-img"


async def test_parsing_chunking_aborts_on_prepare_failure_and_preserves_old_artifacts(tmp_path, monkeypatch):
    files = _files(tmp_path)
    pdf_bytes = _pdf_bytes(tmp_path, pages=2)
    _commit_artifacts(
        files, "doc.pdf", pages=[(1, b"%PDF-old")], images=[b"old-img"],
        docs=[Document(page_content="old")],
    )
    old_names = _rabbit_hole_names(files)
    cat = FakeCat(files, handlers={"application/pdf": PyMuPDFParser()})
    rabbit_hole = _rabbit_hole(cat)
    source = IngestionSource("agent", None, "doc.pdf")
    rabbit_hole._pending = (source.name, pdf_bytes)
    _patch_status(monkeypatch, "application/pdf")

    async def failing_prepare(self, docs, source_name, file_hash, metadata, chat_id):
        raise RuntimeError("prepare failed")

    monkeypatch.setattr(RabbitHole, "_prepare_documents", failing_prepare)

    with pytest.raises(RuntimeError, match="prepare failed"):
        await rabbit_hole._parsing_chunking(source)

    assert _rabbit_hole_names(files) == old_names
    assert chunks.read_page(files, "agent", None, "doc.pdf", 1) == b"%PDF-old"
    docs, images = chunks.read_chunks(files, "agent", None, "doc.pdf")
    assert docs[0].page_content == "old" and images[0]["image_bytes"] == b"old-img"


async def test_artifact_transaction_page_artifacts_flag_controls_sidecar(tmp_path):
    files = _files(tmp_path)
    _commit_artifacts(files, "doc.txt", pages=[(1, b"%PDF-old")], docs=[Document(page_content="old")])

    with chunks.ArtifactTransaction(files, "agent", None, "doc.txt", page_artifacts=False) as tx:
        tx.write_chunks([Document(page_content="new")], [])

    assert chunks.read_page_count(files, "agent", None, "doc.txt") is None
    assert chunks.list_page_artifacts(files, "agent", None, "doc.txt") == []
    assert not any(name.endswith(".pages.json") for name in _rabbit_hole_names(files))

    with chunks.ArtifactTransaction(files, "agent", None, "zero.pdf") as tx:
        tx.write_chunks([], [])

    assert chunks.read_page_count(files, "agent", None, "zero.pdf") == 0
    assert chunks.list_page_artifacts(files, "agent", None, "zero.pdf") == []


# --- copy guard and streaming copy --------------------------------------------------------------------------------


async def test_copy_guard_refuses_donor_missing_pages_before_origin_fresh_shortcut(tmp_path, monkeypatch):
    files = _files(tmp_path)
    cat = FakeCat(files)
    rabbit_hole = _rabbit_hole(cat)
    phase = ParsingChunkingPhase(rabbit_hole)
    data = b"the same pdf bytes " * 20
    file_hash = hashlib.sha256(data).hexdigest()
    source = IngestionSource("agent", None, "copy.pdf")
    chunks.write_source_bytes(files, "agent", None, "copy.pdf", data)
    chunks.write_chunks(
        files, "agent", None, "copy.pdf",
        [Document(page_content=LONG_TEXT, metadata={
            "source": "copy.pdf", "hash": file_hash,
            "_reuse_origin_key": "key", "_reuse_origin_at": 200.0,
        })],
        [],
    )
    chunks.write_chunks(
        files, "agent", None, "donor.pdf",
        [Document(page_content=LONG_TEXT, metadata={"source": "donor.pdf", "hash": file_hash})],
        [],
    )
    _patch_status(monkeypatch, "application/pdf")
    donor = ReuseDonor("agent", None, "donor.pdf", created_at=100.0, reuse_key="key")
    deleted = []

    async def read_donor(entry, reuse_key=None):
        return donor

    async def delete_donor(entry):
        deleted.append(entry)

    async def fail_copy(self, donor, source, cat):
        raise AssertionError("copy must not run when the donor lacks page artifacts")

    monkeypatch.setattr(engine, "_read_donor", read_donor)
    monkeypatch.setattr(engine, "_delete_donor", delete_donor)
    monkeypatch.setattr(ParsingChunkingPhase, "copy", fail_copy)

    result = await engine._copy_from_donor(phase, "entry", source, cat, reuse_key="key")

    assert result is None
    assert deleted == ["entry"]


async def test_copy_guard_accepts_donor_with_pages_and_keeps_origin_fresh_shortcut(tmp_path, monkeypatch):
    files = _files(tmp_path)
    cat = FakeCat(files)
    rabbit_hole = _rabbit_hole(cat)
    phase = ParsingChunkingPhase(rabbit_hole)
    data = b"the same pdf bytes " * 20
    file_hash = hashlib.sha256(data).hexdigest()
    source = IngestionSource("agent", None, "copy.pdf")
    chunks.write_source_bytes(files, "agent", None, "copy.pdf", data)
    chunks.write_chunks(
        files, "agent", None, "copy.pdf",
        [Document(page_content=LONG_TEXT, metadata={
            "source": "copy.pdf", "hash": file_hash,
            "_reuse_origin_key": "key", "_reuse_origin_at": 200.0,
        })],
        [],
    )
    _commit_artifacts(
        files, "donor.pdf", pages=[(1, b"%PDF-donor")],
        docs=[Document(page_content=LONG_TEXT, metadata={"source": "donor.pdf", "hash": file_hash})],
    )
    _patch_status(monkeypatch, "application/pdf")
    donor = ReuseDonor("agent", None, "donor.pdf", created_at=100.0, reuse_key="key")
    deleted = []

    async def read_donor(entry, reuse_key=None):
        return donor

    async def delete_donor(entry):
        deleted.append(entry)

    async def fail_copy(self, donor, source, cat):
        raise AssertionError("an existing newer copy must not be replaced")

    monkeypatch.setattr(engine, "_read_donor", read_donor)
    monkeypatch.setattr(engine, "_delete_donor", delete_donor)
    monkeypatch.setattr(ParsingChunkingPhase, "copy", fail_copy)

    result = await engine._copy_from_donor(phase, "entry", source, cat, reuse_key="key")

    assert result is not None and result.status == "done"
    assert deleted == []


async def test_parsing_chunking_copy_refuses_donor_missing_pages(tmp_path, monkeypatch):
    files = _files(tmp_path)
    cat = FakeCat(files)
    rabbit_hole = _rabbit_hole(cat)
    phase = ParsingChunkingPhase(rabbit_hole)
    data = b"the same pdf bytes " * 20
    file_hash = hashlib.sha256(data).hexdigest()
    source = IngestionSource("agent", None, "copy.pdf")
    chunks.write_source_bytes(files, "agent", None, "copy.pdf", data)
    chunks.write_chunks(
        files, "agent", None, "donor.pdf",
        [Document(page_content=LONG_TEXT, metadata={"source": "donor.pdf", "hash": file_hash})],
        [],
    )
    _patch_status(monkeypatch, "application/pdf")

    with pytest.raises(ReuseStale):
        await phase.copy(ReuseDonor("agent", None, "donor.pdf"), source, cat)

    sha = chunks.source_id("donor.pdf")
    files.write_file(b"%PDF-page1", f".rabbithole/{sha}.page1.pdf", "agent")
    files.write_file(b'{"count": 2}', f".rabbithole/{sha}.pages.json", "agent")
    with pytest.raises(ReuseStale):
        await phase.copy(ReuseDonor("agent", None, "donor.pdf"), source, cat)


async def test_copy_origin_reads_chunks_without_loading_images(tmp_path, monkeypatch):
    files = _files(tmp_path)
    cat = FakeCat(files)
    rabbit_hole = _rabbit_hole(cat)
    phase = ParsingChunkingPhase(rabbit_hole)
    chunks.write_chunks(
        files, "agent", None, "doc.pdf",
        [Document(page_content=LONG_TEXT, metadata={
            "_reuse_origin_key": "key", "_reuse_origin_at": 123.0,
        })],
        [{"image_bytes": b"img", "image_mime_type": "image/png"}],
    )

    def fail_read_chunks(*args, **kwargs):
        raise AssertionError("copy_origin must not load all images via read_chunks")

    monkeypatch.setattr(chunks, "read_chunks", fail_read_chunks)

    origin = await phase.copy_origin(IngestionSource("agent", None, "doc.pdf"), cat)

    assert origin == ("key", 123.0)


async def test_copy_pdf_streams_pages_and_images_atomically(tmp_path, monkeypatch):
    files = _files(tmp_path, RecordingFileManager)
    cat = FakeCat(files)
    rabbit_hole = _rabbit_hole(cat)
    phase = ParsingChunkingPhase(rabbit_hole)
    data = b"the same pdf bytes " * 20
    file_hash = hashlib.sha256(data).hexdigest()
    source = IngestionSource("agent", None, "copy.pdf")
    chunks.write_source_bytes(files, "agent", None, "copy.pdf", data)
    _commit_artifacts(
        files, "donor.pdf", pages=[(1, b"%PDF-page1"), (2, b"%PDF-page2")],
        images=[b"img0", b"img1"],
        docs=[Document(page_content=LONG_TEXT, metadata={"source": "donor.pdf", "hash": file_hash})],
        image_entries=[{"image_mime_type": "image/png"}, {"image_mime_type": "image/jpeg"}],
    )
    _patch_status(monkeypatch, "application/pdf")

    real_read_chunks = chunks.read_chunks

    def fail_read_chunks(*args, **kwargs):
        raise AssertionError("PDF copy must not load all images via read_chunks")

    monkeypatch.setattr(chunks, "read_chunks", fail_read_chunks)
    files.calls.clear()

    result = await phase.copy(ReuseDonor("agent", None, "donor.pdf"), source, cat)

    assert result is not None and result.status == "done"
    assert chunks.read_page_count(files, "agent", None, "copy.pdf") == 2
    assert chunks.read_page(files, "agent", None, "copy.pdf", 1) == b"%PDF-page1"
    assert chunks.read_page(files, "agent", None, "copy.pdf", 2) == b"%PDF-page2"
    docs, images = real_read_chunks(files, "agent", None, "copy.pdf")
    assert docs[0].metadata["source"] == "copy.pdf"
    assert docs[0].metadata["hash"] == file_hash
    assert [image["image_bytes"] for image in images] == [b"img0", b"img1"]
    pending = rabbit_hole._pending_chunks
    assert pending is not None and pending[0] == "copy.pdf"
    assert pending[2] == [{"image_mime_type": "image/png"}, {"image_mime_type": "image/jpeg"}]
    assert all("image_bytes" not in entry and "image_base64" not in entry for entry in pending[2])
    assert not any(".staging." in name for name in _rabbit_hole_names(files))
    assert chunks.read_page(files, "agent", None, "donor.pdf", 1) == b"%PDF-page1"

    donor_sha = chunks.source_id("donor.pdf")
    target_sha = chunks.source_id("copy.pdf")

    def call_index(op, path):
        return files.calls.index((op, path))

    read1 = call_index("read", f"agent/.rabbithole/{donor_sha}.page1.pdf")
    stage1 = call_index("write", f"agent/.rabbithole/{target_sha}.staging.page1.pdf")
    read2 = call_index("read", f"agent/.rabbithole/{donor_sha}.page2.pdf")
    stage2 = call_index("write", f"agent/.rabbithole/{target_sha}.staging.page2.pdf")
    read_img0 = call_index("read", f"agent/.rabbithole/{donor_sha}.img0")
    stage_img0 = call_index("write", f"agent/.rabbithole/{target_sha}.staging.img0")
    read_img1 = call_index("read", f"agent/.rabbithole/{donor_sha}.img1")
    stage_img1 = call_index("write", f"agent/.rabbithole/{target_sha}.staging.img1")
    assert read1 < stage1 < read2 < stage2 < read_img0 < stage_img0 < read_img1 < stage_img1


async def test_copy_pdf_missing_image_aborts_and_preserves_target(tmp_path, monkeypatch):
    files = _files(tmp_path, RecordingFileManager)
    cat = FakeCat(files)
    rabbit_hole = _rabbit_hole(cat)
    phase = ParsingChunkingPhase(rabbit_hole)
    data = b"the same pdf bytes " * 20
    file_hash = hashlib.sha256(data).hexdigest()
    source = IngestionSource("agent", None, "copy.pdf")
    chunks.write_source_bytes(files, "agent", None, "copy.pdf", data)
    _commit_artifacts(
        files, "copy.pdf", pages=[(1, b"%PDF-old")], images=[b"old-img"],
        docs=[Document(page_content="old")],
    )
    _commit_artifacts(
        files, "donor.pdf", pages=[(1, b"%PDF-page1")], images=[b"img0", b"img1"],
        docs=[Document(page_content=LONG_TEXT, metadata={"source": "donor.pdf", "hash": file_hash})],
        image_entries=[{"image_mime_type": "image/png"}, {"image_mime_type": "image/jpeg"}],
    )
    donor_sha = chunks.source_id("donor.pdf")
    files.remove_file(f"agent/.rabbithole/{donor_sha}.img1")
    _patch_status(monkeypatch, "application/pdf")
    files.calls.clear()

    with pytest.raises(ReuseStale):
        await phase.copy(ReuseDonor("agent", None, "donor.pdf"), source, cat)

    target_sha = chunks.source_id("copy.pdf")
    assert ("write", f"agent/.rabbithole/{target_sha}.staging.page1.pdf") in files.calls
    assert chunks.read_page(files, "agent", None, "copy.pdf", 1) == b"%PDF-old"
    docs, images = chunks.read_chunks(files, "agent", None, "copy.pdf")
    assert docs[0].page_content == "old" and images[0]["image_bytes"] == b"old-img"
    assert not any(".staging." in name for name in _rabbit_hole_names(files))


# --- delete and diagnosis -----------------------------------------------------------------------------------------


async def test_delete_parsing_chunking_removes_pages_images_chunks_source(tmp_path):
    files = _files(tmp_path)
    plugin_manager = PassThroughPluginManager()
    cat = FakeCat(files, plugin_manager=plugin_manager)
    rabbit_hole = _rabbit_hole(cat)
    source = IngestionSource("agent", None, "doc.pdf")
    _commit_artifacts(
        files, "doc.pdf", pages=[(1, b"%PDF-1"), (2, b"%PDF-2")], images=[b"img0", b"img1"],
        docs=[Document(page_content=LONG_TEXT)],
    )
    chunks.write_source_bytes(files, "agent", None, "doc.pdf", b"%PDF-source")

    await rabbit_hole.delete_parsing_chunking(source, cat)

    assert chunks.read_page_count(files, "agent", None, "doc.pdf") is None
    assert chunks.list_page_artifacts(files, "agent", None, "doc.pdf") == []
    assert chunks._stored(files, "agent", "doc.pdf") == []
    assert chunks.read_source_bytes(files, "agent", None, "doc.pdf") is None
    with pytest.raises(FileNotFoundError):
        chunks.read_chunks(files, "agent", None, "doc.pdf")
    assert any(name == "rabbithole_deletes_source_images" for name, *_ in plugin_manager.calls)


def _store_pdf_source(files, name, data, docs, pages=(), sidecar_count=None):
    chunks.write_source_bytes(files, "agent", None, name, data)
    chunks.write_chunks(files, "agent", None, name, docs, [])
    sha = chunks.source_id(name)
    for number, page_bytes in pages:
        files.write_file(page_bytes, f".rabbithole/{sha}.page{number}.pdf", "agent")
    if sidecar_count is not None:
        files.write_file(json.dumps({"count": sidecar_count}), f".rabbithole/{sha}.pages.json", "agent")


def _pdf_docs(data, name="doc.pdf"):
    file_hash = hashlib.sha256(data).hexdigest()
    return [
        Document(page_content=CLEAN_A, metadata={"source": name, "hash": file_hash, "page": 1}),
        Document(page_content=CLEAN_B, metadata={"source": name, "hash": file_hash, "page": 2}),
    ]


async def test_diagnose_parsing_chunking_reports_page_findings_and_legacy_skip(tmp_path, monkeypatch):
    files = _files(tmp_path)
    cat = FakeCat(files)
    rabbit_hole = _rabbit_hole(cat)
    _patch_status(monkeypatch, "application/pdf")
    data = b"%PDF-1.4 healthy source"

    healthy = IngestionSource("agent", None, "healthy.pdf")
    _store_pdf_source(
        files, "healthy.pdf", data, _pdf_docs(data, "healthy.pdf"),
        pages=[(1, b"%PDF-1"), (2, b"%PDF-2")], sidecar_count=2,
    )
    diagnosis = await rabbit_hole.diagnose_parsing_chunking(healthy, cat)
    assert diagnosis.status == "ok"
    assert not any(finding.code.startswith("parsing.page") for finding in diagnosis.findings)

    missing = IngestionSource("agent", None, "missing.pdf")
    _store_pdf_source(
        files, "missing.pdf", data, _pdf_docs(data, "missing.pdf"),
        pages=[(1, b"%PDF-1")], sidecar_count=2,
    )
    diagnosis = await rabbit_hole.diagnose_parsing_chunking(missing, cat)
    finding = next(f for f in diagnosis.findings if f.code == "parsing.page_file_missing")
    assert finding.severity == "error"
    assert (finding.count, finding.expected) == (1, 2)

    legacy = IngestionSource("agent", None, "legacy.pdf")
    _store_pdf_source(files, "legacy.pdf", data, _pdf_docs(data, "legacy.pdf"))
    before = _rabbit_hole_names(files)
    diagnosis = await rabbit_hole.diagnose_parsing_chunking(legacy, cat)
    finding = next(f for f in diagnosis.findings if f.code == "parsing.pages_missing")
    assert finding.severity == "info"
    assert "legacy" in finding.detail.lower() or "no backfill" in finding.detail.lower()
    assert not any(f.code == "parsing.page_file_missing" for f in diagnosis.findings)
    assert _rabbit_hole_names(files) == before

    corrupt = IngestionSource("agent", None, "corrupt.pdf")
    _store_pdf_source(
        files, "corrupt.pdf", data, _pdf_docs(data, "corrupt.pdf"),
        pages=[(1, b"%PDF-1")], sidecar_count=None,
    )
    diagnosis = await rabbit_hole.diagnose_parsing_chunking(corrupt, cat)
    finding = next(f for f in diagnosis.findings if f.code == "parsing.pages_metadata_missing")
    assert finding.severity == "warning"

    extra = IngestionSource("agent", None, "extra.pdf")
    _store_pdf_source(
        files, "extra.pdf", data, _pdf_docs(data, "extra.pdf"),
        pages=[(1, b"%PDF-1"), (2, b"%PDF-2"), (3, b"%PDF-3")], sidecar_count=2,
    )
    diagnosis = await rabbit_hole.diagnose_parsing_chunking(extra, cat)
    finding = next(f for f in diagnosis.findings if f.code == "parsing.page_count_mismatch")
    assert finding.severity == "warning"
    assert (finding.count, finding.expected) == (1, 2)

    non_pdf = IngestionSource("agent", None, "plain.md")
    chunks.write_source_bytes(files, "agent", None, "plain.md", b"plain source")
    chunks.write_chunks(
        files, "agent", None, "plain.md",
        [Document(page_content=CLEAN_A, metadata={
            "source": "plain.md", "hash": hashlib.sha256(b"plain source").hexdigest(),
        })],
        [],
    )
    _patch_status(monkeypatch, "text/markdown")
    diagnosis = await rabbit_hole.diagnose_parsing_chunking(non_pdf, cat)
    assert not any(finding.code.startswith("parsing.page") for finding in diagnosis.findings)


def test_requires_page_artifacts_predicate_is_shared_and_extensible():
    predicate = getattr(phases_module, "requires_page_artifacts", None)
    assert callable(predicate)
    assert predicate("application/pdf") is True
    assert predicate("application/pdf; charset=utf-8") is True
    assert predicate("text/plain") is True
    assert predicate("application/vnd.openxmlformats-officedocument.wordprocessingml.document") is True
    assert predicate("image/png") is True
    assert predicate("text/markdown") is False
    assert predicate(None) is False
    assert "application/pdf" in phases_module.PAGE_REQUIRED_MIMETYPES
    assert "text/plain" in phases_module.PAGE_REQUIRED_MIMETYPES


# --- content type sniffing for missing/generic sources ------------------------------------------------------------


async def test_parse_to_docs_sniffs_extensionless_pdf_with_missing_content_type(tmp_path):
    files = _files(tmp_path)
    provider = FakePdfProvider(
        pages=[[Document(page_content=LONG_TEXT, metadata={"page_number": 1})]],
    )
    cat = FakeCat(files, handlers={"application/pdf": provider})
    rabbit_hole = _rabbit_hole(cat)
    pdf_bytes = _pdf_bytes(tmp_path, pages=1)

    docs, images = await rabbit_hole._parse_to_docs("Aldrup_et_al., 2024", pdf_bytes, None)

    assert len(provider.parse_calls) == 1
    assert docs and docs[0].page_content == LONG_TEXT
    assert images == []


async def test_parse_to_docs_sniffs_pdf_bytes_when_content_type_is_text_plain(tmp_path):
    files = _files(tmp_path)
    provider = FakePdfProvider(
        pages=[[Document(page_content=LONG_TEXT, metadata={"page_number": 1})]],
    )
    cat = FakeCat(files, handlers={"application/pdf": provider})
    rabbit_hole = _rabbit_hole(cat)
    pdf_bytes = _pdf_bytes(tmp_path, pages=1)

    docs, images = await rabbit_hole._parse_to_docs("Almeqdad_et_al., 2023", pdf_bytes, "text/plain")

    assert len(provider.parse_calls) == 1
    assert docs and docs[0].page_content == LONG_TEXT
    assert images == []


async def test_parse_to_docs_keeps_text_plain_for_real_text(tmp_path):
    files = _files(tmp_path)
    parser = FakeParser([Document(page_content=LONG_TEXT)])
    cat = FakeCat(files, handlers={"text/plain": parser})
    rabbit_hole = _rabbit_hole(cat)

    for source_name, content_type in (("note.txt", "text/plain"), ("notes", None)):
        docs, _ = await rabbit_hole._parse_to_docs(
            source_name, b"just some plain utf-8 text\n", content_type,
        )
        assert docs and docs[0].page_content == LONG_TEXT


def test_sniff_content_type_preserves_specific_types_and_handles_malformed_bytes(tmp_path):
    from cat.rabbit_hole.core import _sniff_content_type

    pdf_bytes = _pdf_bytes(tmp_path, pages=1)
    assert _sniff_content_type(None, b"\x00\x01\x02\xff\xfe") is None
    assert _sniff_content_type(None, b"plain utf-8 text") == "text/plain"
    assert _sniff_content_type("text/plain", b"plain utf-8 text") == "text/plain"
    assert _sniff_content_type("text/plain; charset=utf-8", b"plain text") == "text/plain; charset=utf-8"
    assert _sniff_content_type("text/markdown", pdf_bytes) == "text/markdown"
    assert _sniff_content_type(None, pdf_bytes) == "application/pdf"
    assert _sniff_content_type("", pdf_bytes) == "application/pdf"
    assert _sniff_content_type("text/plain", pdf_bytes) == "application/pdf"


async def test_parsing_chunking_persists_sniffed_pdf_content_type(tmp_path, monkeypatch):
    files = _files(tmp_path)
    pdf_bytes = _pdf_bytes(tmp_path, pages=1)
    cat = FakeCat(files, handlers={"application/pdf": PyMuPDFParser()})
    rabbit_hole = _rabbit_hole(cat)
    source = IngestionSource("agent", None, "Aldrup_et_al., 2024")
    rabbit_hole._pending = (source.name, pdf_bytes)
    _patch_status(monkeypatch, None)
    updates = []

    async def update_status(agent_id, chat_id, source_name, **fields):
        updates.append((agent_id, chat_id, source_name, fields))
        return True

    monkeypatch.setattr(crud_ingestions, "update_status", update_status)

    result = await rabbit_hole._parsing_chunking(source)

    assert result.status == "done"
    assert updates == [("agent", None, source.name, {"content_type": "application/pdf"})]
    assert chunks.read_page_count(files, "agent", None, source.name) == 1


# --- parsing page progress reporting ------------------------------------------------------------------------------


async def test_parsing_chunking_process_reports_page_progress_payloads(tmp_path, monkeypatch):
    files = _files(tmp_path)
    pdf_bytes = _pdf_bytes(tmp_path, pages=3)
    cat = FakeCat(files, handlers={"application/pdf": PyMuPDFParser()})
    rabbit_hole = _rabbit_hole(cat)
    source = IngestionSource("agent", None, "doc.pdf")
    rabbit_hole._pending = (source.name, pdf_bytes)
    _patch_status(monkeypatch, "application/pdf")
    calls = []

    def record_set_progress(agent_id, chat_id, name, payload):
        calls.append(payload)
        return True

    monkeypatch.setattr(crud_ingestions, "set_progress", record_set_progress)

    result = await ParsingChunkingPhase(rabbit_hole).process(source, cat)

    assert result.status == "done"
    assert calls == [
        {"done": 0, "total": 3, "percent": 0},
        {"done": 1, "total": 3, "percent": 33},
        {"done": 2, "total": 3, "percent": 66},
        {"done": 3, "total": 3, "percent": 99},
    ]


def test_page_progress_reporter_writes_once_per_percent(monkeypatch):
    calls = []

    def record_set_progress(agent_id, chat_id, name, payload):
        calls.append(payload)
        return True

    monkeypatch.setattr(crud_ingestions, "set_progress", record_set_progress)
    reporter = rabbit_hole_core._page_progress_reporter(IngestionSource("agent", None, "doc.pdf"))

    reporter(0, 0)
    reporter(1, 3)
    reporter(1, 3)
    reporter(2, 3)
    reporter(2, 3)

    assert calls == [
        {"done": 1, "total": 3, "percent": 33},
        {"done": 2, "total": 3, "percent": 66},
    ]


async def test_parsing_chunking_copy_and_non_page_source_do_not_report_progress(tmp_path, monkeypatch):
    files = _files(tmp_path)
    cat = FakeCat(files)
    rabbit_hole = _rabbit_hole(cat)
    phase = ParsingChunkingPhase(rabbit_hole)
    data = b"the same pdf bytes " * 20
    file_hash = hashlib.sha256(data).hexdigest()
    source = IngestionSource("agent", None, "copy.pdf")
    chunks.write_source_bytes(files, "agent", None, "copy.pdf", data)
    _commit_artifacts(
        files, "donor.pdf", pages=[(1, b"%PDF-page1")],
        docs=[Document(page_content=LONG_TEXT, metadata={"source": "donor.pdf", "hash": file_hash})],
    )
    calls = []

    def record_set_progress(*args):
        calls.append(args)
        return True

    monkeypatch.setattr(crud_ingestions, "set_progress", record_set_progress)
    _patch_status(monkeypatch, "application/pdf")

    result = await phase.copy(ReuseDonor("agent", None, "donor.pdf"), source, cat)

    assert result is not None and result.status == "done"
    assert calls == []

    json_cat = FakeCat(
        files,
        handlers={"application/json": FakeParser([Document(page_content=LONG_TEXT)])},
    )
    json_rabbit_hole = _rabbit_hole(json_cat)
    json_source = IngestionSource("agent", None, "data.json")
    json_rabbit_hole._pending = (json_source.name, b'{"hello": "world"}')
    _patch_status(monkeypatch, "application/json")

    result = await json_rabbit_hole._parsing_chunking(json_source)

    assert result.status == "done"
    assert calls == []


async def test_stage_pdf_artifacts_forwards_transaction_progress_callback(tmp_path):
    files = _files(tmp_path)
    pdf_path = tmp_path / "one.pdf"
    pdf_path.write_bytes(_pdf_bytes(tmp_path, pages=1))
    cat = FakeCat(files)
    rabbit_hole = _rabbit_hole(cat)
    events = []
    tx = chunks.ArtifactTransaction(
        files, "agent", None, "image.png",
        on_progress=lambda done, total: events.append((done, total)),
    )

    await rabbit_hole._stage_pdf_artifacts(pdf_path, "image.png", tx)

    assert events == [(0, 1), (1, 1)]
