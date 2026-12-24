"""Converted non-PDF source parsing through the PDF page-streaming path (todo 7).

The characterization tests pin the existing parser path used when no conversion plugin is
available (and by formats excluded from conversion); the integration tests cover the
conversion hook, page-streaming of converted PDFs, presentations, images, the per-MIME
fallback and cleanup.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest
from langchain_core.document_loaders import BaseBlobParser
from langchain_core.documents import Document

from cat.core_plugins.base_plugin.file_managers.custom import LocalFileManager
from cat.core_plugins.base_plugin.parsers.pdf_parser import PyMuPDFParser
from cat.core_plugins.base_plugin.parsers.pdf_streaming import PdfParseError, PdfStreamingOptions
from cat.db.cruds import ingestions as crud_ingestions
from cat.rabbit_hole import RabbitHole, chunks
from cat.rabbit_hole import phases as phases_module
from cat.rabbit_hole.phases import (
    IngestionSource,
    ParsingChunkingPhase,
    ReuseDonor,
    ReuseStale,
    requires_page_artifacts,
)

LONG_TEXT = (
    "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike "
    "november oscar papa quebec romeo sierra tango uniform victor whiskey xray yankee zulu "
    "amber bronze copper diamond emerald feldspar garnet hematite ivory jade kyanite lapis "
    "marble nephrite onyx pearl quartz ruby sapphire topaz umber violet wulfenite xenotime "
    "yellow zircon " * 3
)

DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
PPTX_MIME = "application/vnd.openxmlformats-officedocument.presentationml.presentation"
XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
ODT_MIME = "application/vnd.oasis.opendocument.text"
PPT_MIME = "application/vnd.ms-powerpoint"
ODP_MIME = "application/vnd.oasis.opendocument.presentation"
DOC_MIME = "application/msword"
XLS_MIME = "application/vnd.ms-excel"
ODS_MIME = "application/vnd.oasis.opendocument.spreadsheet"

APPROVED_BASELINE_FORMATS = [
    pytest.param(DOCX_MIME, "doc.docx", id="docx"),
    pytest.param(PPTX_MIME, "slides.pptx", id="pptx"),
    pytest.param(XLSX_MIME, "sheet.xlsx", id="xlsx"),
    pytest.param(ODT_MIME, "doc.odt", id="odt"),
    pytest.param("text/html", "page.html", id="html"),
    pytest.param("text/plain", "note.txt", id="txt"),
    pytest.param("text/csv", "table.csv", id="csv"),
    pytest.param("image/png", "photo.png", id="image"),
]


class RecordingChunker:
    def __init__(self):
        self.inputs = []
        self.splitter = SimpleNamespace(chunk_size=1000, chunk_overlap=0)

    async def split_documents(self, documents):
        docs = list(documents)
        self.inputs.append(docs)
        return docs


class FixedPluginManager:
    """No conversion plugin: the conversion hook returns None; images come from the parser hook."""

    def __init__(self, images=None, converted_pdf=None):
        self.calls = []
        self.images = images
        self.converted_pdf = converted_pdf
        self.conversion_workdirs = []
        self.conversion_blobs = []

    async def execute_hook(self, name, value, *args, caller=None):
        self.calls.append((name, value, args))
        if name == "rabbithole_converts_source_to_pdf":
            blob, workdir = value, args[0]
            self.conversion_blobs.append(blob)
            self.conversion_workdirs.append(workdir)
            if self.converted_pdf is not None:
                return self.converted_pdf(blob, Path(workdir))
            return None
        if name == "rabbithole_collects_document_images" and self.images is not None:
            return list(self.images)
        return value


class RecordingParser(BaseBlobParser):
    def __init__(self, docs):
        self.docs = docs
        self.blobs = []

    def lazy_parse(self, blob):
        self.blobs.append(blob)
        yield from self.docs


def _files(tmp_path):
    files = LocalFileManager()
    files._root_dir = str(tmp_path)
    return files


class FakeCat:
    def __init__(self, file_manager, handlers=None, chunker=None, plugin_manager=None):
        self.agent_key = "agent"
        self.file_manager = file_manager
        self._handlers = handlers or {}
        self.chunker = chunker or RecordingChunker()
        self.plugin_manager = plugin_manager or FixedPluginManager()
        self.lizard = SimpleNamespace(agent_key="agent")

    async def file_handlers(self):
        return dict(self._handlers)


def _rabbit_hole(cat):
    rabbit_hole = RabbitHole()
    rabbit_hole.cat = cat
    rabbit_hole.stray = None
    return rabbit_hole


@pytest.mark.parametrize("content_type,source_name", APPROVED_BASELINE_FORMATS)
async def test_characterization_no_converter_keeps_the_existing_parser_path(
    tmp_path, content_type, source_name,
):
    files = _files(tmp_path)
    parsed = Document(
        page_content=LONG_TEXT,
        metadata={"image_base64": "aGVsbG8=", "image_mime_type": "image/png", "keep": "me"},
    )
    images = [{"image_bytes": b"hello", "image_base64": "aGVsbG8=", "image_mime_type": "image/png"}]
    parser = RecordingParser([parsed])
    chunker = RecordingChunker()
    plugin_manager = FixedPluginManager(images=images)
    cat = FakeCat(
        files,
        handlers={content_type: parser},
        chunker=chunker,
        plugin_manager=plugin_manager,
    )
    rabbit_hole = _rabbit_hole(cat)

    docs, returned_images = await rabbit_hole._parse_to_docs(
        source_name, b"raw source bytes", content_type,
    )

    assert returned_images == images
    assert len(parser.blobs) == 1
    assert parser.blobs[0].as_bytes() == b"raw source bytes"
    assert parser.blobs[0].mimetype == content_type
    assert parser.blobs[0].source == source_name
    assert [name for name, *_ in plugin_manager.calls].count("rabbithole_collects_document_images") == 1
    assert len(chunker.inputs) == 1
    chunker_doc = chunker.inputs[0][0]
    assert chunker_doc.metadata["source"] == source_name
    assert "image_base64" not in chunker_doc.metadata
    assert chunker_doc.metadata["keep"] == "me"
    assert docs and docs[0].page_content == LONG_TEXT


# --- conversion integration ---------------------------------------------------------------------------------------


def _write_pdf_hook(pdf_bytes: bytes, filename: str = "converted.pdf"):
    def convert(blob, workdir):
        path = workdir / filename
        path.write_bytes(pdf_bytes)
        return path

    return convert


def _pdf_bytes(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    try:
        for text in pages:
            page = doc.new_page()
            page.insert_text((72, 72), text)
        return doc.tobytes()
    finally:
        doc.close()


def _all_files(files) -> list[str]:
    root = Path(files._root_dir)
    return sorted(str(path.relative_to(root)) for path in root.rglob("*") if path.is_file())


def _commit_artifacts(files, source, *, pages=(), images=(), docs=None, image_entries=None):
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


class FakePdfProvider:
    def __init__(self, pages, images_per_page=None, *, mode="page"):
        self.pages = pages
        self.images_per_page = images_per_page or {}
        self.mode = mode
        self.parse_calls = []

    def pdf_streaming_options(self):
        return PdfStreamingOptions(mode=self.mode)

    def parse_pdf_page(self, page_pdf, page_index, metadata):
        self.parse_calls.append((page_index, len(page_pdf), dict(metadata)))
        docs = [
            Document(page_content=doc.page_content, metadata=dict(doc.metadata))
            for doc in self.pages[page_index]
        ]
        images = [dict(image) for image in self.images_per_page.get(page_index, [])]
        return docs, images


class ForbiddenPdfProvider:
    def pdf_streaming_options(self):
        return PdfStreamingOptions(mode="page")

    def parse_pdf_page(self, page_pdf, page_index, metadata):
        raise AssertionError("the configured PDF provider must not parse this source")


class NonPdfStreamingParser(RecordingParser):
    """A non-PDF MIME parser that also implements ``PdfPageProvider`` (e.g. UnstructuredParser)."""

    def pdf_streaming_options(self):
        raise AssertionError("non-PDF MIME handler must not be dispatched as a PDF page provider")

    def parse_pdf_page(self, page_pdf, page_index, metadata):
        raise AssertionError("non-PDF MIME handler must not be asked to parse a PDF page")


@pytest.mark.parametrize(
    "content_type,source_name",
    [
        pytest.param(DOCX_MIME, "doc.docx", id="docx"),
        pytest.param(PPTX_MIME, "slides.pptx", id="pptx"),
        pytest.param(ODT_MIME, "doc.odt", id="odt"),
        pytest.param("text/plain", "note.txt", id="convertible-text"),
        pytest.param("application/x-custom", "blob.custom", id="non-convertible"),
    ],
)
async def test_non_pdf_mime_handler_implementing_pdf_page_provider_uses_original_parser(
    tmp_path, content_type, source_name,
):
    files = _files(tmp_path)
    parsed = Document(page_content=LONG_TEXT, metadata={"keep": "me"})
    original = NonPdfStreamingParser([parsed])
    provider = FakePdfProvider(pages=[[Document(page_content="PDF PROVIDER TEXT")]])
    cat = FakeCat(
        files,
        handlers={content_type: original, "application/pdf": provider},
        plugin_manager=FixedPluginManager(),
    )
    rabbit_hole = _rabbit_hole(cat)

    docs, images = await rabbit_hole._parse_to_docs(source_name, b"raw source bytes", content_type)

    assert provider.parse_calls == [], "a non-PDF MIME must never be PDF-page-streamed"
    assert len(original.blobs) == 1
    assert original.blobs[0].as_bytes() == b"raw source bytes"
    assert original.blobs[0].mimetype == content_type
    assert docs and docs[0].page_content == LONG_TEXT
    assert docs[0].metadata["source"] == source_name
    assert images == []


async def test_pdf_mime_still_streams_through_pdf_page_provider(tmp_path):
    files = _files(tmp_path)
    provider = FakePdfProvider(
        pages=[[Document(page_content=LONG_TEXT, metadata={"page_number": 1})]]
    )
    cat = FakeCat(
        files,
        handlers={"application/pdf": provider},
        plugin_manager=FixedPluginManager(),
    )
    rabbit_hole = _rabbit_hole(cat)

    docs, images = await rabbit_hole._parse_to_docs(
        "doc.pdf", _pdf_bytes(["PDF PAGE ONE"]), "application/pdf",
    )

    assert [call[0] for call in provider.parse_calls] == [0]
    assert docs and docs[0].page_content == LONG_TEXT
    assert docs[0].metadata["source"] == "doc.pdf"
    assert images == []


class FakeEmbedder:
    max_input_tokens = 1000
    size = 1024
    name = "fake-embedder"

    def _estimate_tokens(self, text):
        return len(text.split())


class FakeLizard:
    def __init__(self):
        self._embedder = FakeEmbedder()

    async def embedder(self):
        return self._embedder


def _patch_status(monkeypatch, content_type):
    async def get_status(agent_id, chat_id, name):
        return {"content_type": content_type, "metadata": {}}

    monkeypatch.setattr(crud_ingestions, "get_status", get_status)


CONVERTIBLE_DOC_FORMATS = [
    pytest.param(DOCX_MIME, "doc.docx", id="docx"),
    pytest.param(PPTX_MIME, "slides.pptx", id="pptx"),
    pytest.param(XLSX_MIME, "sheet.xlsx", id="xlsx"),
    pytest.param(ODT_MIME, "doc.odt", id="odt"),
    pytest.param("text/html", "page.html", id="html"),
    pytest.param("text/plain", "note.txt", id="txt"),
    pytest.param("text/csv", "table.csv", id="csv"),
]
PRESENTATION_MIMES = {PPT_MIME, PPTX_MIME, ODP_MIME}


@pytest.mark.parametrize("content_type,source_name", CONVERTIBLE_DOC_FORMATS)
async def test_convertible_documents_stream_converted_pdf_pages(
    tmp_path, content_type, source_name,
):
    files = _files(tmp_path)
    original = RecordingParser([Document(page_content="ORIGINAL PARSER TEXT")])
    converted_pages = [
        "CONVERTED PAGE ONE alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu "
        "nu xi omicron pi rho sigma tau upsilon phi chi psi omega",
        "CONVERTED PAGE TWO acorn birch cedar dogwood elm fir ginkgo hazel ironwood juniper kauri "
        "larch maple nutmeg oak pine quince redwood spruce teak ulmus viburnum willow xylem yew zelkova",
    ]

    def convert(blob, workdir):
        path = workdir / "converted.pdf"
        path.write_bytes(_pdf_bytes(converted_pages))
        return path

    plugin_manager = FixedPluginManager(converted_pdf=convert)
    chunker = RecordingChunker()
    cat = FakeCat(
        files,
        handlers={content_type: original, "application/pdf": PyMuPDFParser()},
        chunker=chunker,
        plugin_manager=plugin_manager,
    )
    rabbit_hole = _rabbit_hole(cat)
    tx = chunks.ArtifactTransaction(files, "agent", None, source_name, page_artifacts=True)

    docs, images = await rabbit_hole._parse_to_docs(source_name, b"source bytes", content_type, transaction=tx)

    assert original.blobs == [], "the converted PDF must replace the original MIME parser"
    assert len(plugin_manager.conversion_blobs) == 1
    hook_blob = plugin_manager.conversion_blobs[0]
    assert hook_blob.as_bytes() == b"source bytes"
    assert hook_blob.mimetype == content_type
    assert hook_blob.source == source_name
    workdir = Path(plugin_manager.conversion_workdirs[0])
    assert workdir.name.startswith("cat-pdf-convert-")
    assert not workdir.exists(), "the temporary conversion workdir must be removed after parsing"

    chunker_docs = chunker.inputs[0]
    if content_type in PRESENTATION_MIMES:
        assert [doc.metadata.get("slide") for doc in chunker_docs] == [1, 2]
    else:
        assert all("slide" not in doc.metadata for doc in chunker_docs)
    all_text = "\n".join(doc.page_content for doc in docs)
    assert "CONVERTED PAGE ONE" in all_text and "CONVERTED PAGE TWO" in all_text
    assert "ORIGINAL PARSER TEXT" not in all_text
    assert all(doc.metadata["source"] == source_name for doc in docs)

    staging = [name for name in _all_files(files) if ".staging." in name]
    assert any(name.endswith(".staging.page1.pdf") for name in staging)
    assert any(name.endswith(".staging.page2.pdf") for name in staging)

    tx.write_chunks(docs, images)
    tx.commit()

    assert chunks.read_page_count(files, "agent", None, source_name) == 2
    assert len(chunks.list_page_artifacts(files, "agent", None, source_name)) == 2
    full_pdfs = [
        name for name in _all_files(files)
        if name.endswith(".pdf") and ".page1.pdf" not in name and ".page2.pdf" not in name
    ]
    assert full_pdfs == [], "the full converted PDF must never be persisted"
    for page_number, expected in enumerate(converted_pages, start=1):
        page_bytes = chunks.read_page(files, "agent", None, source_name, page_number)
        with pymupdf.open(stream=page_bytes, filetype="pdf") as page_doc:
            assert page_doc.page_count == 1
            assert expected.split()[0] in page_doc.load_page(0).get_text()


async def test_converted_pdf_images_are_streamed_and_staged_without_bytes(tmp_path):
    files = _files(tmp_path)
    source_name = "doc.html"
    provider = FakePdfProvider(
        pages=[
            [Document(page_content=LONG_TEXT, metadata={"page_number": 1})],
            [Document(page_content=LONG_TEXT + " two", metadata={"page_number": 2})],
        ],
        images_per_page={
            0: [{"image_bytes": b"img-0", "image_mime_type": "image/png", "metadata": {"page_number": 1}}],
            1: [{"image_bytes": b"img-1", "image_mime_type": "image/jpeg", "metadata": {"page_number": 2}}],
        },
        mode="page",
    )

    def convert(blob, workdir):
        path = workdir / "converted.pdf"
        path.write_bytes(_pdf_bytes(["one", "two"]))
        return path

    plugin_manager = FixedPluginManager(converted_pdf=convert)
    chunker = RecordingChunker()
    cat = FakeCat(
        files,
        handlers={"text/html": RecordingParser([Document(page_content="ORIGINAL")]), "application/pdf": provider},
        chunker=chunker,
        plugin_manager=plugin_manager,
    )
    rabbit_hole = _rabbit_hole(cat)
    tx = chunks.ArtifactTransaction(files, "agent", None, source_name, page_artifacts=True)

    docs, images = await rabbit_hole._parse_to_docs(source_name, b"<html>x</html>", "text/html", transaction=tx)

    assert [call[0] for call in provider.parse_calls] == [0, 1]
    assert len(images) == 2
    assert all("image_bytes" not in image and "image_base64" not in image for image in images)
    assert [image["image_mime_type"] for image in images] == ["image/png", "image/jpeg"]
    assert [doc.metadata.get("page_number") for doc in chunker.inputs[0]] == [1, 2]
    tx.write_chunks(docs, images)
    tx.commit()
    assert chunks.read_chunks(files, "agent", None, source_name)[1][0]["image_bytes"] == b"img-0"
    assert chunks.read_chunks(files, "agent", None, source_name)[1][1]["image_bytes"] == b"img-1"
    assert not Path(plugin_manager.conversion_workdirs[0]).exists()


@pytest.mark.parametrize("content_type", [PPT_MIME, PPTX_MIME, ODP_MIME])
async def test_presentations_map_page_numbers_to_slide_metadata(tmp_path, content_type):
    files = _files(tmp_path)
    source_name = "deck.bin"
    provider = FakePdfProvider(
        pages=[
            [Document(page_content="slide one text", metadata={"page_number": 1})],
            [Document(page_content="slide two text", metadata={"page": 1})],
            [Document(page_content="slide three text", metadata={"page_number": 3})],
        ],
        mode="page",
    )

    def convert(blob, workdir):
        path = workdir / "converted.pdf"
        path.write_bytes(_pdf_bytes(["one", "two", "three"]))
        return path

    plugin_manager = FixedPluginManager(converted_pdf=convert)
    chunker = RecordingChunker()
    cat = FakeCat(
        files,
        handlers={content_type: RecordingParser([Document(page_content="ORIGINAL")]), "application/pdf": provider},
        chunker=chunker,
        plugin_manager=plugin_manager,
    )
    rabbit_hole = _rabbit_hole(cat)

    docs, _ = await rabbit_hole._parse_to_docs(source_name, b"slides", content_type)

    assert [doc.metadata["slide"] for doc in chunker.inputs[0]] == [1, 2, 3]
    assert {doc.metadata["slide"] for doc in docs} == {1, 2, 3}
    assert not Path(plugin_manager.conversion_workdirs[0]).exists()


async def test_converted_presentation_keeps_per_page_docs_in_single_mode(tmp_path):
    files = _files(tmp_path)
    source_name = "deck.pptx"
    plugin_manager = FixedPluginManager(
        converted_pdf=_write_pdf_hook(
            _pdf_bytes([
                "SLIDE ONE text alpha beta gamma delta epsilon",
                "SLIDE TWO text alpha beta gamma delta epsilon",
            ])
        )
    )
    chunker = RecordingChunker()
    cat = FakeCat(
        files,
        handlers={PPTX_MIME: RecordingParser([]), "application/pdf": PyMuPDFParser()},
        chunker=chunker,
        plugin_manager=plugin_manager,
    )
    rabbit_hole = _rabbit_hole(cat)

    docs, _ = await rabbit_hole._parse_to_docs(source_name, b"pptx", PPTX_MIME)

    assert [doc.metadata.get("slide") for doc in chunker.inputs[0]] == [1, 2]
    assert "SLIDE ONE" in chunker.inputs[0][0].page_content
    assert "SLIDE TWO" in chunker.inputs[0][1].page_content
    assert len(docs) == 2


async def test_image_source_stages_one_page_pdf_but_parses_the_whole_image(tmp_path):
    files = _files(tmp_path)
    source_name = "photo.png"
    whole_doc = Document(
        page_content="WHOLE IMAGE OCR TEXT " * 5,
        metadata={"image_base64": "aGVsbG8=", "image_mime_type": "image/png", "keep": "me"},
    )
    images = [{"image_bytes": b"img-bytes", "image_mime_type": "image/png"}]
    original = RecordingParser([whole_doc])
    plugin_manager = FixedPluginManager(images=images)
    plugin_manager.converted_pdf = _write_pdf_hook(
        _pdf_bytes(["CONVERTED IMAGE PDF PAGE"]), filename="input.pdf",
    )
    chunker = RecordingChunker()
    cat = FakeCat(
        files,
        handlers={"image/png": original, "application/pdf": ForbiddenPdfProvider()},
        chunker=chunker,
        plugin_manager=plugin_manager,
    )
    rabbit_hole = _rabbit_hole(cat)
    tx = chunks.ArtifactTransaction(files, "agent", None, source_name, page_artifacts=True)

    docs, returned_images = await rabbit_hole._parse_to_docs(source_name, b"png-bytes", "image/png", transaction=tx)

    assert returned_images == images
    assert len(original.blobs) == 1
    assert docs and docs[0].page_content.startswith("WHOLE IMAGE OCR TEXT")
    assert "CONVERTED IMAGE PDF PAGE" not in docs[0].page_content
    assert len(chunker.inputs[0]) == 1
    assert "image_base64" not in chunker.inputs[0][0].metadata
    assert [name for name, *_ in plugin_manager.calls].count("rabbithole_converts_source_to_pdf") == 1
    assert not Path(plugin_manager.conversion_workdirs[0]).exists()

    tx.write_chunks(docs, returned_images)
    tx.commit()
    assert chunks.read_page_count(files, "agent", None, source_name) == 1
    page_bytes = chunks.read_page(files, "agent", None, source_name, 1)
    with pymupdf.open(stream=page_bytes, filetype="pdf") as page_doc:
        assert page_doc.page_count == 1
        assert "CONVERTED IMAGE PDF PAGE" in page_doc.load_page(0).get_text()


EXCLUDED_FORMATS = [
    pytest.param("audio/mpeg", "song.mp3", id="audio-mpeg"),
    pytest.param("video/mp4", "clip.mp4", id="video-mp4"),
    pytest.param("application/json", "data.json", id="json"),
    pytest.param("text/markdown", "notes.md", id="markdown"),
    pytest.param("text/x-python", "script.py", id="python"),
    pytest.param("application/octet-stream", "blob.bin", id="octet-stream"),
]


@pytest.mark.parametrize("content_type,source_name", EXCLUDED_FORMATS)
async def test_excluded_formats_keep_the_existing_parser_and_create_no_pages(
    tmp_path, content_type, source_name,
):
    files = _files(tmp_path)
    original = RecordingParser([Document(page_content=LONG_TEXT)])
    def fail_conversion(blob, workdir):
        raise AssertionError("must not convert")

    plugin_manager = FixedPluginManager(converted_pdf=fail_conversion)
    chunker = RecordingChunker()
    cat = FakeCat(
        files,
        handlers={content_type: original},
        chunker=chunker,
        plugin_manager=plugin_manager,
    )
    rabbit_hole = _rabbit_hole(cat)
    tx = chunks.ArtifactTransaction(
        files, "agent", None, source_name, page_artifacts=requires_page_artifacts(content_type),
    )

    docs, images = await rabbit_hole._parse_to_docs(source_name, b"raw", content_type, transaction=tx)

    assert plugin_manager.conversion_blobs == []
    assert len(original.blobs) == 1
    assert docs and docs[0].page_content == LONG_TEXT
    assert images == []
    assert requires_page_artifacts(content_type) is False
    tx.write_chunks(docs, images)
    tx.commit()
    assert chunks.read_page_count(files, "agent", None, source_name) is None
    assert chunks.list_page_artifacts(files, "agent", None, source_name) == []


async def test_conversion_failure_propagates_and_cleans_the_workdir(tmp_path):
    files = _files(tmp_path)
    source_name = "broken.docx"
    _commit_artifacts(files, source_name, pages=[(1, b"%PDF-old")], docs=[Document(page_content="old")])
    old_names = sorted(p.name for p in (Path(files._root_dir) / "agent" / chunks.FOLDER).iterdir())
    plugin_manager = FixedPluginManager()

    def fail(blob, workdir):
        raise RuntimeError("conversion exploded")

    plugin_manager.converted_pdf = fail
    cat = FakeCat(
        files,
        handlers={DOCX_MIME: RecordingParser([]), "application/pdf": PyMuPDFParser()},
        plugin_manager=plugin_manager,
    )
    rabbit_hole = _rabbit_hole(cat)
    tx = chunks.ArtifactTransaction(files, "agent", None, source_name, page_artifacts=True)

    with pytest.raises(RuntimeError, match="conversion exploded"):
        await rabbit_hole._parse_to_docs(source_name, b"docx", DOCX_MIME, transaction=tx)
    tx.abort()

    assert not Path(plugin_manager.conversion_workdirs[0]).exists()
    assert sorted(p.name for p in (Path(files._root_dir) / "agent" / chunks.FOLDER).iterdir()) == old_names
    assert chunks.read_page(files, "agent", None, source_name, 1) == b"%PDF-old"


async def test_corrupt_converted_pdf_raises_and_preserves_old_artifacts(tmp_path):
    files = _files(tmp_path)
    source_name = "bad.docx"
    _commit_artifacts(files, source_name, pages=[(1, b"%PDF-old")], docs=[Document(page_content="old")])
    old_names = sorted(p.name for p in (Path(files._root_dir) / "agent" / chunks.FOLDER).iterdir())
    plugin_manager = FixedPluginManager()
    plugin_manager.converted_pdf = _write_pdf_hook(b"not a pdf")
    cat = FakeCat(
        files,
        handlers={DOCX_MIME: RecordingParser([]), "application/pdf": PyMuPDFParser()},
        plugin_manager=plugin_manager,
    )
    rabbit_hole = _rabbit_hole(cat)
    tx = chunks.ArtifactTransaction(files, "agent", None, source_name, page_artifacts=True)

    with pytest.raises(PdfParseError):
        await rabbit_hole._parse_to_docs(source_name, b"docx", DOCX_MIME, transaction=tx)
    tx.abort()

    assert not Path(plugin_manager.conversion_workdirs[0]).exists()
    assert sorted(p.name for p in (Path(files._root_dir) / "agent" / chunks.FOLDER).iterdir()) == old_names
    assert chunks.read_page(files, "agent", None, source_name, 1) == b"%PDF-old"


async def test_conversion_hook_returning_none_keeps_the_original_parser(tmp_path):
    files = _files(tmp_path)
    source_name = "note.txt"
    original = RecordingParser([Document(page_content=LONG_TEXT)])
    plugin_manager = FixedPluginManager()
    cat = FakeCat(
        files,
        handlers={"text/plain": original},
        plugin_manager=plugin_manager,
    )
    rabbit_hole = _rabbit_hole(cat)
    tx = chunks.ArtifactTransaction(files, "agent", None, source_name, page_artifacts=True)

    docs, images = await rabbit_hole._parse_to_docs(source_name, b"nt", "text/plain", transaction=tx)

    assert len(plugin_manager.conversion_blobs) == 1
    assert not Path(plugin_manager.conversion_workdirs[0]).exists()
    assert len(original.blobs) == 1
    assert docs and docs[0].page_content == LONG_TEXT
    tx.write_chunks(docs, images)
    tx.commit()
    assert chunks.list_page_artifacts(files, "agent", None, source_name) == []


def test_keep_original_parser_fallback_is_empty_by_default_and_normalizes_mime():
    assert hasattr(phases_module, "KEEP_ORIGINAL_PARSER_MIME_TYPES")
    assert phases_module.KEEP_ORIGINAL_PARSER_MIME_TYPES == frozenset()
    helper = phases_module.keeps_original_parser
    assert helper("text/csv") is False
    assert helper("application/vnd.openxmlformats-officedocument.spreadsheetml.sheet") is False


async def test_keep_original_parser_fallback_still_generates_page_pdfs(tmp_path, monkeypatch):
    monkeypatch.setattr(phases_module, "KEEP_ORIGINAL_PARSER_MIME_TYPES", frozenset({"text/csv"}))
    assert phases_module.keeps_original_parser("text/csv; charset=utf-8") is True
    files = _files(tmp_path)
    source_name = "table.csv"
    original = RecordingParser([Document(page_content="CSV DEDICATED PARSER TEXT " * 3)])
    plugin_manager = FixedPluginManager()
    plugin_manager.converted_pdf = _write_pdf_hook(_pdf_bytes(["PDF ONE", "PDF TWO"]))
    chunker = RecordingChunker()
    cat = FakeCat(
        files,
        handlers={"text/csv": original, "application/pdf": ForbiddenPdfProvider()},
        chunker=chunker,
        plugin_manager=plugin_manager,
    )
    rabbit_hole = _rabbit_hole(cat)
    tx = chunks.ArtifactTransaction(files, "agent", None, source_name, page_artifacts=True)

    docs, images = await rabbit_hole._parse_to_docs(source_name, b"a,b\n1,2\n", "text/csv", transaction=tx)

    assert len(original.blobs) == 1
    assert docs and docs[0].page_content.startswith("CSV DEDICATED PARSER TEXT")
    assert "PDF ONE" not in docs[0].page_content
    assert not Path(plugin_manager.conversion_workdirs[0]).exists()
    tx.write_chunks(docs, images)
    tx.commit()
    assert chunks.read_page_count(files, "agent", None, source_name) == 2
    assert len(chunks.list_page_artifacts(files, "agent", None, source_name)) == 2


async def test_parsing_chunking_converts_and_commits_pages_for_a_docx_source(tmp_path, monkeypatch):
    files = _files(tmp_path)
    source = IngestionSource("agent", None, "report.docx")
    data = b"docx source bytes " * 20
    files.write_file(data, "report.docx", "agent")
    provider = FakePdfProvider(
        pages=[
            [Document(page_content=LONG_TEXT, metadata={"page_number": 1})],
            [Document(page_content=LONG_TEXT + " second", metadata={"page_number": 2})],
        ],
        images_per_page={0: [{"image_bytes": b"img0", "image_mime_type": "image/png"}]},
        mode="page",
    )
    original = RecordingParser([Document(page_content="ORIGINAL")])

    def convert(blob, workdir):
        path = workdir / "converted.pdf"
        path.write_bytes(_pdf_bytes(["one", "two"]))
        return path

    plugin_manager = FixedPluginManager(converted_pdf=convert)
    chunker = RecordingChunker()
    cat = FakeCat(
        files,
        handlers={DOCX_MIME: original, "application/pdf": provider},
        chunker=chunker,
        plugin_manager=plugin_manager,
    )
    rabbit_hole = _rabbit_hole(cat)
    rabbit_hole._pending = (source.name, data)
    _patch_status(monkeypatch, DOCX_MIME)

    result = await rabbit_hole._parsing_chunking(source)

    assert result.status == "done"
    assert original.blobs == []
    assert chunks.read_page_count(files, "agent", None, "report.docx") == 2
    assert len(chunks.list_page_artifacts(files, "agent", None, "report.docx")) == 2
    docs, images = chunks.read_chunks(files, "agent", None, "report.docx")
    assert all("alpha bravo" in doc.page_content for doc in docs)
    assert images[0]["image_bytes"] == b"img0"
    pending = rabbit_hole._pending_chunks
    assert pending is not None and pending[0] == "report.docx"
    assert pending[2] == [{"image_mime_type": "image/png"}]
    assert all("image_bytes" not in entry for entry in pending[2])
    assert not Path(plugin_manager.conversion_workdirs[0]).exists()
    assert all(".staging." not in name for name in _all_files(files))


async def test_requires_page_artifacts_covers_convertible_mime_types_and_images():
    approved = [
        DOCX_MIME, PPTX_MIME, PPT_MIME, XLSX_MIME, ODT_MIME, ODP_MIME, ODS_MIME,
        "application/rtf", "text/html", "text/plain", "text/csv",
        "image/png", "image/jpeg", "image/gif", "image/tiff", "image/webp",
    ]
    for mime in approved:
        assert requires_page_artifacts(mime) is True, mime
        assert requires_page_artifacts(f"{mime}; charset=utf-8") is True, mime
    for mime in ("application/json", "text/markdown", "text/x-python", "audio/mpeg", "video/mp4", None):
        assert requires_page_artifacts(mime) is False, mime


async def test_copy_guard_and_copy_cover_converted_sources_pages(tmp_path, monkeypatch):
    files = _files(tmp_path)
    cat = FakeCat(files, plugin_manager=FixedPluginManager())
    rabbit_hole = _rabbit_hole(cat)
    phase = ParsingChunkingPhase(rabbit_hole)
    data = b"converted docx bytes " * 20
    file_hash = hashlib.sha256(data).hexdigest()
    source = IngestionSource("agent", None, "copy.docx")
    chunks.write_source_bytes(files, "agent", None, "copy.docx", data)
    _commit_artifacts(
        files, "donor.docx", pages=[(1, b"%PDF-one"), (2, b"%PDF-two")],
        docs=[Document(page_content=LONG_TEXT, metadata={"source": "donor.docx", "hash": file_hash})],
    )
    _patch_status(monkeypatch, DOCX_MIME)

    result = await phase.copy(ReuseDonor("agent", None, "donor.docx"), source, cat)

    assert result is not None and result.status == "done"
    assert chunks.read_page_count(files, "agent", None, "copy.docx") == 2
    assert chunks.read_page(files, "agent", None, "copy.docx", 1) == b"%PDF-one"
    assert chunks.read_page(files, "agent", None, "copy.docx", 2) == b"%PDF-two"

    chunks.write_chunks(
        files, "agent", None, "legacy.docx",
        [Document(page_content=LONG_TEXT, metadata={"source": "legacy.docx", "hash": file_hash})],
        [],
    )
    with pytest.raises(ReuseStale):
        await phase.copy(ReuseDonor("agent", None, "legacy.docx"), source, cat)


async def test_diagnosis_checks_pages_for_converted_sources(tmp_path, monkeypatch):
    files = _files(tmp_path)
    cat = SimpleNamespace(
        agent_key="agent",
        file_manager=files,
        plugin_manager=FixedPluginManager(),
        lizard=FakeLizard(),
    )
    rabbit_hole = _rabbit_hole(cat)
    _patch_status(monkeypatch, "text/plain")
    source_data = b"converted source bytes"
    source_name = "note.txt"
    file_hash = hashlib.sha256(source_data).hexdigest()
    chunks.write_source_bytes(files, "agent", None, source_name, source_data)
    docs = [
        Document(page_content=LONG_TEXT, metadata={"source": source_name, "hash": file_hash}),
        Document(page_content=LONG_TEXT + " two", metadata={"source": source_name, "hash": file_hash}),
    ]
    _commit_artifacts(files, source_name, pages=[(1, b"%PDF-1"), (2, b"%PDF-2")], docs=docs)

    diagnosis = await rabbit_hole.diagnose_parsing_chunking(IngestionSource("agent", None, source_name), cat)
    assert not any(f.code.startswith("parsing.page") for f in diagnosis.findings)

    sha = chunks.source_id(source_name)
    files.remove_file(f"agent/.rabbithole/{sha}.page2.pdf")
    diagnosis = await rabbit_hole.diagnose_parsing_chunking(IngestionSource("agent", None, source_name), cat)
    missing = next(f for f in diagnosis.findings if f.code == "parsing.page_file_missing")
    assert missing.severity == "error"
    assert (missing.count, missing.expected) == (1, 2)

    legacy_name = "legacy.txt"
    chunks.write_source_bytes(files, "agent", None, legacy_name, source_data)
    chunks.write_chunks(
        files, "agent", None, legacy_name,
        [Document(page_content=LONG_TEXT, metadata={"source": legacy_name, "hash": file_hash})],
        [],
    )
    diagnosis = await rabbit_hole.diagnose_parsing_chunking(IngestionSource("agent", None, legacy_name), cat)
    legacy = next(f for f in diagnosis.findings if f.code == "parsing.pages_missing")
    assert legacy.severity == "info"
