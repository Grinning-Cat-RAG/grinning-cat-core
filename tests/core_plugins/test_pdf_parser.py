"""Page-by-page PDF parsing with exact reconstruction to the single-run Document.

``PyMuPDFParser`` extracts pages one by one (bounded in flight) and rebuilds ``mode="single"``
from the per-page Documents: same text as ``pages_delimiter``-joined stripped pages, same
metadata, and no per-page ``page`` left on the reconstructed Document.
"""
from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest
from langchain_core.document_loaders import Blob
from langchain_core.documents import Document

from cat.core_plugins.base_plugin.file_managers.custom import LocalFileManager
from cat.core_plugins.base_plugin.hooks.rabbithole import rabbithole_instantiates_parsers
from cat.core_plugins.base_plugin.parsers.mime_type_parser import MimeTypeBasedParser
from cat.core_plugins.base_plugin.parsers.pdf_parser import PyMuPDFParser
from cat.core_plugins.base_plugin.parsers.pdf_streaming import (
    DEFAULT_PAGES_DELIMITER,
    PageSink,
    PdfPageProvider,
    PdfParseError,
    PdfStreamingOptions,
    reconstruct_pdf_documents,
    resolve_pdf_page_provider,
    stream_pdf_pages,
)
from cat.looking_glass.mad_hatter.decorators.hook import CatHook
from cat.rabbit_hole import chunks

PAGES = 4


def _pdf_bytes(tmp_path: Path, pages: int = PAGES) -> bytes:
    path = tmp_path / "multi.pdf"
    doc = pymupdf.open()
    try:
        for number in range(1, pages + 1):
            page = doc.new_page()
            page.insert_text((72, 72), f"Page {number} alpha beta gamma")
        doc.save(path)
    finally:
        doc.close()
    return path.read_bytes()


def _blob(data: bytes) -> Blob:
    return Blob(data=data, mimetype="application/pdf", path="multi.pdf")


def test_characterization_current_parser_contract(tmp_path):
    """Pin the pre-streaming PyMuPDFParser contract that the page provider must preserve."""
    blob = _blob(_pdf_bytes(tmp_path, pages=3))

    [single] = list(PyMuPDFParser().lazy_parse(blob))
    page_docs = list(PyMuPDFParser(mode="page").lazy_parse(blob))

    assert single.page_content == (
        "Page 1 alpha beta gamma\n\nPage 2 alpha beta gamma\n\nPage 3 alpha beta gamma"
    )
    assert single.metadata["source"] == "multi.pdf"
    assert single.metadata["format"] == "PDF 1.7"
    assert "page" not in single.metadata
    assert [doc.metadata["page"] for doc in page_docs] == [0, 1, 2]
    assert page_docs[0].page_content == "Page 1 alpha beta gamma\n"
    assert all(doc.page_content.endswith("\n") for doc in page_docs)
    assert single.metadata == {
        **{k: v for k, v in page_docs[0].metadata.items() if k != "page"},
        "page_start": 1,
        "page_end": len(page_docs),
    }

    delimiter = "\n--PAGE BREAK--\n"
    [custom] = list(
        PyMuPDFParser(
            mode="single",
            pages_delimiter=delimiter,
            text_kwargs={"sort": True},
            max_in_flight=2,
        ).lazy_parse(blob)
    )
    custom_pages = list(
        PyMuPDFParser(mode="page", text_kwargs={"sort": True}, max_in_flight=2).lazy_parse(blob)
    )
    assert custom.page_content == delimiter.join(doc.page_content.strip() for doc in custom_pages)


def test_single_run_reconstructs_the_page_documents_exactly(tmp_path):
    blob = _blob(_pdf_bytes(tmp_path))

    [single] = list(PyMuPDFParser().lazy_parse(blob))
    page_docs = list(PyMuPDFParser(mode="page").lazy_parse(blob))

    assert [doc.metadata["page"] for doc in page_docs] == list(range(PAGES))
    assert "page" not in single.metadata
    assert single.metadata == {
        **{k: v for k, v in page_docs[0].metadata.items() if k != "page"},
        "page_start": 1,
        "page_end": len(page_docs),
    }
    assert single.page_content == "\n\n".join(doc.page_content.strip() for doc in page_docs)


def test_reconstruct_single_preserves_page_range():
    options = PdfStreamingOptions(mode="single", pages_delimiter="\n\n")
    page_docs = [
        Document(page_content=f"page {index}", metadata={"page": index, "source": "doc.pdf"})
        for index in range(3)
    ]

    [single] = reconstruct_pdf_documents(page_docs, options, {"source": "doc.pdf"})
    assert single.metadata == {"source": "doc.pdf", "page_start": 1, "page_end": 3}

    ranged = [
        Document(page_content="a", metadata={"page": 0, "page_start": 2, "page_end": 5}),
        Document(page_content="b", metadata={"page": 1}),
    ]
    [kept] = reconstruct_pdf_documents(ranged, options)
    assert kept.metadata == {"page_start": 2, "page_end": 5}

    invalid = [
        Document(page_content="a", metadata={"page": 0, "page_start": 5, "page_end": 2}),
        Document(page_content="b", metadata={"page": 1}),
    ]
    [fixed] = reconstruct_pdf_documents(invalid, options)
    assert fixed.metadata == {"page_start": 1, "page_end": 2}

    [empty] = reconstruct_pdf_documents([], options, {"source": "zero.pdf"})
    assert empty.metadata == {"source": "zero.pdf"}
    assert "page_start" not in empty.metadata and "page_end" not in empty.metadata


def test_pages_delimiter_and_text_kwargs_are_reconstruction_exact(tmp_path):
    blob = _blob(_pdf_bytes(tmp_path))
    delimiter = "\n--PAGE BREAK--\n"

    [single] = list(
        PyMuPDFParser(pages_delimiter=delimiter, text_kwargs={"sort": True}).lazy_parse(blob)
    )
    page_docs = list(PyMuPDFParser(mode="page", text_kwargs={"sort": True}).lazy_parse(blob))

    assert single.page_content == delimiter.join(doc.page_content.strip() for doc in page_docs)


@pytest.mark.parametrize("max_in_flight", [1, 2, 8])
def test_bounded_in_flight_does_not_change_the_output(tmp_path, max_in_flight):
    blob = _blob(_pdf_bytes(tmp_path, pages=6))

    baseline = [(doc.page_content, doc.metadata) for doc in PyMuPDFParser().lazy_parse(blob)]
    bounded = [
        (doc.page_content, doc.metadata)
        for doc in PyMuPDFParser(max_in_flight=max_in_flight).lazy_parse(blob)
    ]

    assert bounded == baseline


class _RecordingSink:
    def __init__(self):
        self.writes: list[tuple[int, bytes]] = []

    def write_page(self, page: int, data: bytes) -> None:
        self.writes.append((page, data))


def _zero_page_pdf_bytes() -> bytes:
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


def _encrypted_pdf_bytes(tmp_path: Path, pages: int = 2, user_pw: str = "secret") -> bytes:
    path = tmp_path / "encrypted.pdf"
    doc = pymupdf.open()
    try:
        for number in range(1, pages + 1):
            page = doc.new_page()
            page.insert_text((72, 72), f"Secret page {number}")
        doc.save(
            path,
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            owner_pw="owner",
            user_pw=user_pw,
            permissions=pymupdf.PDF_PERM_PRINT,
        )
    finally:
        doc.close()
    return path.read_bytes()


def test_pymupdf_provider_options_and_per_page_documents(tmp_path, monkeypatch):

    default_options = PyMuPDFParser().pdf_streaming_options()
    assert default_options == PdfStreamingOptions(
        mode="single",
        pages_delimiter=DEFAULT_PAGES_DELIMITER,
        text_kwargs={},
        password=None,
        max_in_flight=4,
    )

    parser = PyMuPDFParser(
        mode="page",
        pages_delimiter="--",
        text_kwargs={"sort": True},
        password="secret",
        max_in_flight=9,
    )
    assert parser.pdf_streaming_options() == PdfStreamingOptions(
        mode="page",
        pages_delimiter="--",
        text_kwargs={"sort": True},
        password="secret",
        max_in_flight=9,
    )

    data = _pdf_bytes(tmp_path, pages=3)
    source = pymupdf.open(stream=data, filetype="pdf")
    one_page = pymupdf.open()
    try:
        one_page.insert_pdf(source, from_page=2, to_page=2)
        one_page_bytes = one_page.tobytes()
    finally:
        one_page.close()
        source.close()

    get_text_calls = []
    real_get_text = pymupdf.Page.get_text

    def spy_get_text(page, *args, **kwargs):
        get_text_calls.append(kwargs)
        return real_get_text(page, *args, **kwargs)

    monkeypatch.setattr(pymupdf.Page, "get_text", spy_get_text)
    docs, images = parser.parse_pdf_page(one_page_bytes, 2, {"source": "multi.pdf"})
    assert get_text_calls == [{"sort": True}]
    assert images == []
    assert len(docs) == 1
    assert docs[0].page_content == "Page 3 alpha beta gamma\n"
    assert docs[0].metadata["page"] == 2
    assert docs[0].metadata["source"] == "multi.pdf"

    single_docs, single_images = PyMuPDFParser().parse_pdf_page(
        one_page_bytes, 2, {"source": "multi.pdf"}
    )
    assert single_images == []
    assert single_docs[0].page_content == docs[0].page_content
    assert single_docs[0].metadata["page"] == 2

    blank = pymupdf.open()
    try:
        blank.new_page()
        blank_bytes = blank.tobytes()
    finally:
        blank.close()
    page_mode_docs, _ = PyMuPDFParser(mode="page").parse_pdf_page(blank_bytes, 0, {})
    single_mode_docs, _ = PyMuPDFParser().parse_pdf_page(blank_bytes, 0, {})
    assert page_mode_docs[0].page_content == "\n"
    assert single_mode_docs[0].page_content == ""


def test_streaming_provider_reconstructs_like_non_streaming_parser(tmp_path):

    data = _pdf_bytes(tmp_path, pages=3)
    blob = _blob(data)
    metadata = {"source": "multi.pdf"}

    expected_single = list(PyMuPDFParser().lazy_parse(blob))
    single_parser = PyMuPDFParser()
    single_sink = _RecordingSink()
    single_results = list(stream_pdf_pages(data, single_parser, single_sink, metadata=metadata))
    single_page_docs = [doc for result in single_results for doc in result.documents]
    assert [doc.metadata["page"] for doc in single_page_docs] == [0, 1, 2]
    single_reconstructed = reconstruct_pdf_documents(
        single_page_docs, single_parser.pdf_streaming_options(), metadata
    )
    assert [
        (doc.page_content, doc.metadata) for doc in single_reconstructed
    ] == [(doc.page_content, doc.metadata) for doc in expected_single]

    expected_pages = list(PyMuPDFParser(mode="page").lazy_parse(blob))
    page_parser = PyMuPDFParser(mode="page")
    page_sink = _RecordingSink()
    page_results = list(stream_pdf_pages(data, page_parser, page_sink, metadata=metadata))
    page_docs = [doc for result in page_results for doc in result.documents]
    page_reconstructed = reconstruct_pdf_documents(
        page_docs, page_parser.pdf_streaming_options(), metadata
    )
    assert [
        (doc.page_content, doc.metadata) for doc in page_reconstructed
    ] == [(doc.page_content, doc.metadata) for doc in expected_pages]

    delimiter = "\n--PAGE BREAK--\n"
    expected_custom = list(
        PyMuPDFParser(pages_delimiter=delimiter, text_kwargs={"sort": True}).lazy_parse(blob)
    )
    custom_parser = PyMuPDFParser(pages_delimiter=delimiter, text_kwargs={"sort": True})
    custom_sink = _RecordingSink()
    custom_results = list(stream_pdf_pages(data, custom_parser, custom_sink, metadata=metadata))
    custom_docs = [doc for result in custom_results for doc in result.documents]
    custom_reconstructed = reconstruct_pdf_documents(
        custom_docs, custom_parser.pdf_streaming_options(), metadata
    )
    assert [
        (doc.page_content, doc.metadata) for doc in custom_reconstructed
    ] == [(doc.page_content, doc.metadata) for doc in expected_custom]


def test_stream_pages_writes_one_page_pdfs_once_without_whole_pdf_helpers(tmp_path, monkeypatch):

    data = _pdf_bytes(tmp_path, pages=4)
    path = tmp_path / "multi.pdf"
    expected_pages = [
        (doc.page_content, doc.metadata)
        for doc in PyMuPDFParser(mode="page").lazy_parse(_blob(data))
    ]

    class SpyParser(PyMuPDFParser):
        def __init__(self):
            super().__init__(mode="page")
            self.seen = []

        def parse_pdf_page(self, page_pdf, page_index, metadata):
            self.seen.append((page_index, page_pdf, dict(metadata)))
            return super().parse_pdf_page(page_pdf, page_index, metadata)

    def fail(*args, **kwargs):
        raise AssertionError("streaming path must not call whole-PDF helpers")

    monkeypatch.setattr(PyMuPDFParser, "_iter_page_documents", fail)
    monkeypatch.setattr(PyMuPDFParser, "lazy_parse", fail)
    monkeypatch.setattr(Path, "read_bytes", fail)

    shrink_calls = []
    real_shrink = pymupdf.TOOLS.store_shrink

    def spy_shrink(percent):
        shrink_calls.append(percent)
        return real_shrink(percent)

    monkeypatch.setattr(pymupdf.TOOLS, "store_shrink", spy_shrink)

    real_open = pymupdf.open
    opened = []
    open_calls = []

    def tracking_open(*args, **kwargs):
        open_calls.append((args, kwargs))
        doc = real_open(*args, **kwargs)
        opened.append(doc)
        return doc

    monkeypatch.setattr(pymupdf, "open", tracking_open)

    sink = _RecordingSink()
    parser = SpyParser()
    results = list(
        stream_pdf_pages(path, parser, sink, metadata={"source": "multi.pdf"}, shrink_every=2)
    )

    assert [result.page for result in results] == [1, 2, 3, 4]
    assert [doc.page_content for result in results for doc in result.documents] == [
        content for content, _ in expected_pages
    ]
    assert [[doc.metadata for doc in result.documents] for result in results] == [
        [metadata] for _, metadata in expected_pages
    ]
    assert [page for page, _ in sink.writes] == [1, 2, 3, 4]
    assert len(parser.seen) == 4
    for index, ((_, page_pdf, metadata), (page_number, sink_pdf)) in enumerate(
        zip(parser.seen, sink.writes)
    ):
        assert page_number == index + 1
        assert page_pdf == sink_pdf
        assert metadata["source"] == "multi.pdf"
        assert "page" not in metadata
        one = real_open(stream=sink_pdf, filetype="pdf")
        try:
            assert one.page_count == 1
            assert one.load_page(0).get_text().strip() == expected_pages[index][0].strip()
        finally:
            one.close()

    source_opens = [
        call
        for call in open_calls
        if call[0] == (str(path),) and call[1].get("filetype") == "pdf"
    ]
    assert len(source_opens) == 1
    blank_opens = [call for call in open_calls if call[0] == () and call[1] == {}]
    assert len(blank_opens) == 4
    assert all(doc.is_closed for doc in opened)
    assert shrink_calls == [100, 100]


def test_pdf_page_provider_resolves_from_final_file_handlers_mapping(tmp_path):

    data = _pdf_bytes(tmp_path, pages=2)
    core_parser = PyMuPDFParser()
    handlers = {"application/pdf": core_parser}
    assert resolve_pdf_page_provider(handlers) is core_parser
    assert isinstance(core_parser, PdfPageProvider)

    class FakeOverrideParser:
        def __init__(self):
            self.options = PdfStreamingOptions(
                mode="page",
                pages_delimiter="|",
                text_kwargs={"sort": False},
                password="override-pw",
                max_in_flight=7,
            )
            self.calls = []

        def pdf_streaming_options(self):
            return self.options

        def parse_pdf_page(self, page_pdf, page_index, metadata):
            self.calls.append((page_index, dict(metadata), page_pdf))
            return (
                [
                    Document(
                        page_content=f"override page {page_index}",
                        metadata={**metadata, "page": page_index, "override": True},
                    )
                ],
                [
                    {
                        "image_bytes": b"\x89PNG-override",
                        "image_mime_type": "image/png",
                        "page": page_index,
                    }
                ],
            )

    fake = FakeOverrideParser()
    assert rabbithole_instantiates_parsers.priority == 999
    core_hook = rabbithole_instantiates_parsers
    plugin_hook = CatHook(
        "rabbithole_instantiates_parsers",
        lambda current, cat: {**current, "application/pdf": fake},
        priority=1,
    )
    final_handlers = {}
    for hook in sorted([plugin_hook, core_hook], key=lambda item: item.priority, reverse=True):
        final_handlers = hook.function(final_handlers, None)
    assert resolve_pdf_page_provider(final_handlers) is fake

    sink = _RecordingSink()
    results = list(
        stream_pdf_pages(data, resolve_pdf_page_provider(final_handlers), sink, metadata={"source": "multi.pdf"})
    )
    assert [page for page, _ in sink.writes] == [1, 2]
    assert [result.page for result in results] == [1, 2]
    assert [result.documents[0].page_content for result in results] == [
        "override page 0",
        "override page 1",
    ]
    assert [[image["page"] for image in result.images] for result in results] == [[0], [1]]
    assert [call[0] for call in fake.calls] == [0, 1]
    assert all(call[1]["source"] == "multi.pdf" and "page" not in call[1] for call in fake.calls)
    assert [call[2] for call in fake.calls] == [pdf for _, pdf in sink.writes]

    assert resolve_pdf_page_provider(handlers, "text/plain") is None
    assert resolve_pdf_page_provider({"text/plain": object()}, "application/pdf") is None
    assert resolve_pdf_page_provider({"application/pdf": object()}) is None

    docx_mime = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    streaming_non_pdf = PyMuPDFParser()
    assert isinstance(streaming_non_pdf, PdfPageProvider)
    mixed_handlers = {
        "application/pdf": core_parser,
        "text/plain": streaming_non_pdf,
        docx_mime: streaming_non_pdf,
    }
    assert resolve_pdf_page_provider(mixed_handlers, "application/pdf") is core_parser
    assert resolve_pdf_page_provider(mixed_handlers, "APPLICATION/PDF; charset=binary") is core_parser
    assert resolve_pdf_page_provider(mixed_handlers, "text/plain") is None
    assert resolve_pdf_page_provider(mixed_handlers, "TEXT/PLAIN; charset=utf-8") is None
    assert resolve_pdf_page_provider(mixed_handlers, docx_mime) is None
    assert resolve_pdf_page_provider(MimeTypeBasedParser({"text/plain": streaming_non_pdf}), "text/plain") is None

    wrapper = MimeTypeBasedParser({"application/pdf": fake}, fallback_parser=core_parser)
    assert wrapper.handler_for("application/pdf") is fake
    assert wrapper.handler_for("text/plain") is core_parser
    assert wrapper.handler_for(None) is None
    assert resolve_pdf_page_provider(wrapper) is fake
    with pytest.raises(ValueError, match="does not have a mimetype"):
        list(wrapper.lazy_parse(Blob(data=b"x", mimetype=None)))
    assert list(MimeTypeBasedParser({"application/pdf": core_parser}).lazy_parse(_blob(data)))
    with pytest.raises(ValueError, match="Unsupported mime type"):
        list(
            MimeTypeBasedParser({"application/pdf": core_parser}).lazy_parse(
                Blob(data=b"x", mimetype="text/plain")
            )
        )


def test_stream_encrypted_pdf_uses_password_and_rejects_missing_or_wrong(tmp_path):
    data = _encrypted_pdf_bytes(tmp_path, pages=2, user_pw="secret")

    good_sink = _RecordingSink()
    results = list(
        stream_pdf_pages(
            data,
            PyMuPDFParser(password="secret", mode="page"),
            good_sink,
            metadata={"source": "encrypted.pdf"},
        )
    )
    assert [result.page for result in results] == [1, 2]
    assert [result.documents[0].page_content.strip() for result in results] == [
        "Secret page 1",
        "Secret page 2",
    ]
    assert [result.documents[0].metadata["page"] for result in results] == [0, 1]
    assert [page for page, _ in good_sink.writes] == [1, 2]
    for _, page_pdf in good_sink.writes:
        one = pymupdf.open(stream=page_pdf, filetype="pdf")
        try:
            assert one.page_count == 1
            assert "Secret page" in one.load_page(0).get_text()
        finally:
            one.close()

    for bad_password in (None, "wrong"):
        sink = _RecordingSink()
        with pytest.raises(PdfParseError, match="(?i)password"):
            list(
                stream_pdf_pages(
                    data,
                    PyMuPDFParser(password=bad_password),
                    sink,
                    metadata={"source": "encrypted.pdf"},
                )
            )
        assert sink.writes == []


def test_stream_zero_page_pdf_yields_no_pages_or_artifacts(tmp_path):
    data = _zero_page_pdf_bytes()
    sink = _RecordingSink()
    results = list(stream_pdf_pages(data, PyMuPDFParser(), sink, metadata={"source": "zero.pdf"}))
    assert results == []
    assert sink.writes == []
    assert reconstruct_pdf_documents([], PdfStreamingOptions(), {"source": "zero.pdf"}) == [
        Document(page_content="", metadata={"source": "zero.pdf"})
    ]
    assert reconstruct_pdf_documents(
        [], PdfStreamingOptions(mode="page"), {"source": "zero.pdf"}
    ) == []

    files = LocalFileManager()
    files._root_dir = str(tmp_path)
    with chunks.ArtifactTransaction(files, "a1", None, "zero.pdf") as tx:
        assert list(stream_pdf_pages(data, PyMuPDFParser(), tx, metadata={"source": "zero.pdf"})) == []
        tx.write_chunks([], [])
    assert chunks.read_page_count(files, "a1", None, "zero.pdf") == 0
    assert chunks.list_page_artifacts(files, "a1", None, "zero.pdf") == []

    blob = Blob(data=data, mimetype="application/pdf", path="zero.pdf")
    [single] = list(PyMuPDFParser().lazy_parse(blob))
    assert single.page_content == ""
    assert list(PyMuPDFParser(mode="page").lazy_parse(blob)) == []


def test_stream_corrupt_pdf_raises_parse_error_and_touches_no_final_artifacts(tmp_path):
    files = LocalFileManager()
    files._root_dir = str(tmp_path)
    source = "broken.pdf"
    for broken in (b"not a pdf", b"%PDF-1.4 broken", b""):
        sink = _RecordingSink()
        with pytest.raises(PdfParseError, match="(?i)pdf"):
            list(stream_pdf_pages(broken, PyMuPDFParser(), sink, metadata={"source": source}))
        assert sink.writes == []

        with pytest.raises(PdfParseError):
            with chunks.ArtifactTransaction(files, "a1", None, source) as tx:
                list(stream_pdf_pages(broken, PyMuPDFParser(), tx, metadata={"source": source}))
                tx.write_chunks([Document(page_content="x")], [])
        assert chunks.read_page_count(files, "a1", None, source) is None
        assert chunks.list_page_artifacts(files, "a1", None, source) == []
        rabbit = tmp_path / "a1" / ".rabbithole"
        assert not rabbit.exists() or list(rabbit.iterdir()) == []


def test_stream_progress_callback_events_for_three_page_pdf(tmp_path):
    data = _pdf_bytes(tmp_path, pages=3)
    sink = _RecordingSink()
    events: list[tuple[int, int]] = []
    results = list(
        stream_pdf_pages(
            data,
            PyMuPDFParser(mode="page"),
            sink,
            metadata={"source": "multi.pdf"},
            on_progress=lambda done, total: events.append((done, total)),
        )
    )
    assert events == [(0, 3), (1, 3), (2, 3), (3, 3)]
    assert [result.page for result in results] == [1, 2, 3]
    assert [page for page, _ in sink.writes] == [1, 2, 3]


def test_stream_progress_callback_events_for_zero_page_pdf():
    data = _zero_page_pdf_bytes()
    sink = _RecordingSink()
    events: list[tuple[int, int]] = []
    results = list(
        stream_pdf_pages(
            data,
            PyMuPDFParser(),
            sink,
            metadata={"source": "zero.pdf"},
            on_progress=lambda done, total: events.append((done, total)),
        )
    )
    assert events == [(0, 0)]
    assert results == []
    assert sink.writes == []


def test_stream_progress_none_is_behaviour_neutral(tmp_path):
    data = _pdf_bytes(tmp_path, pages=3)
    explicit_sink = _RecordingSink()
    default_sink = _RecordingSink()
    explicit = list(
        stream_pdf_pages(
            data,
            PyMuPDFParser(mode="page"),
            explicit_sink,
            metadata={"source": "multi.pdf"},
            on_progress=None,
        )
    )
    default = list(
        stream_pdf_pages(
            data, PyMuPDFParser(mode="page"), default_sink, metadata={"source": "multi.pdf"}
        )
    )
    assert [(r.page, [d.page_content for d in r.documents], r.images) for r in explicit] == [
        (r.page, [d.page_content for d in r.documents], r.images) for r in default
    ]
    assert [page for page, _ in explicit_sink.writes] == [page for page, _ in default_sink.writes]


def test_stream_progress_raising_callback_still_yields_all_pages(tmp_path, caplog):
    data = _pdf_bytes(tmp_path, pages=3)
    baseline_sink = _RecordingSink()
    baseline = list(
        stream_pdf_pages(
            data, PyMuPDFParser(mode="page"), baseline_sink, metadata={"source": "multi.pdf"}
        )
    )
    sink = _RecordingSink()
    results = list(
        stream_pdf_pages(
            data,
            PyMuPDFParser(mode="page"),
            sink,
            metadata={"source": "multi.pdf"},
            on_progress=lambda *_: 1 / 0,
        )
    )
    assert [result.page for result in results] == [1, 2, 3]
    assert [result.page for result in results] == [result.page for result in baseline]
    assert [
        ([d.page_content for d in result.documents], [d.metadata for d in result.documents])
        for result in results
    ] == [
        ([d.page_content for d in result.documents], [d.metadata for d in result.documents])
        for result in baseline
    ]
    assert [page for page, _ in sink.writes] == [page for page, _ in baseline_sink.writes] == [1, 2, 3]


def test_stream_pages_into_artifact_transaction_and_abort_on_page_failure(tmp_path):
    files = LocalFileManager()
    files._root_dir = str(tmp_path)
    data = _pdf_bytes(tmp_path, pages=3)
    source = "multi.pdf"

    with chunks.ArtifactTransaction(files, "a1", None, source) as tx:
        assert isinstance(tx, PageSink)
        results = list(stream_pdf_pages(data, PyMuPDFParser(mode="page"), tx, metadata={"source": source}))
        docs = [doc for result in results for doc in result.documents]
        tx.write_chunks(docs, [])

    assert chunks.read_page_count(files, "a1", None, source) == 3
    assert len(chunks.list_page_artifacts(files, "a1", None, source)) == 3
    for page in range(1, 4):
        page_bytes = chunks.read_page(files, "a1", None, source, page)
        assert page_bytes is not None
        one = pymupdf.open(stream=page_bytes, filetype="pdf")
        try:
            assert one.page_count == 1
            assert f"Page {page} alpha beta gamma" in one.load_page(0).get_text()
        finally:
            one.close()

    class FailingProvider:
        def pdf_streaming_options(self):
            return PdfStreamingOptions()

        def parse_pdf_page(self, page_pdf, page_index, metadata):
            if page_index == 1:
                raise RuntimeError("boom on page 2")
            return [Document(page_content="partial", metadata={**metadata, "page": page_index})], []

    source2 = "broken-midstream.pdf"
    with pytest.raises(RuntimeError, match="boom on page 2"):
        with chunks.ArtifactTransaction(files, "a1", None, source2) as tx2:
            list(stream_pdf_pages(data, FailingProvider(), tx2, metadata={"source": source2}))
            tx2.write_chunks([Document(page_content="x")], [])
    assert chunks.read_page_count(files, "a1", None, source2) is None
    assert chunks.list_page_artifacts(files, "a1", None, source2) == []
    rabbit = tmp_path / "a1" / ".rabbithole"
    names = sorted(path.name for path in rabbit.iterdir())
    assert not any(chunks.source_id(source2) in name for name in names)
