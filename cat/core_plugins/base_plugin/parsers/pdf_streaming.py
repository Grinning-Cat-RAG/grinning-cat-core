"""Page-by-page PDF streaming shared by the core parsers and plugins.

A PDF parser able to be driven one page at a time implements ``PdfPageProvider``:
``pdf_streaming_options`` exposes the options needed to open and reconstruct the source, and
``parse_pdf_page`` parses a single one-page PDF returning the text Documents and the image
records of that page. ``resolve_pdf_page_provider`` picks the provider from the final
``file_handlers`` mapping (after all plugin hooks), so plugin overrides take precedence over the
core parser.

``stream_pdf_pages`` opens the source PDF once, writes each page as a standalone one-page PDF to a
page sink (e.g. ``chunks.ArtifactTransaction.write_page``), parses the same bytes with the provider
and yields the per-page text Documents and image records one page at a time. It never reads the
whole source again nor copies the full PDF per page.
"""
from __future__ import annotations

import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import pymupdf
from langchain_core.document_loaders import BaseBlobParser
from langchain_core.documents import Document

from cat.log import log
from cat.page_metadata import page_range_from_metadata

if TYPE_CHECKING:
    from cat.core_plugins.base_plugin.parsers.mime_type_parser import MimeTypeBasedParser

PDF_MIMETYPE = "application/pdf"
DEFAULT_PAGES_DELIMITER = "\n\n"
_STORE_SHRINK_PERCENT = 100


class PdfParseError(ValueError):
    """Raised when a PDF source cannot be opened, decrypted or read as PDF."""


@dataclass
class PdfStreamingOptions:
    """The options a PDF page provider derives from its parser configuration."""

    mode: str = "single"
    pages_delimiter: str = DEFAULT_PAGES_DELIMITER
    text_kwargs: dict[str, Any] = field(default_factory=dict)
    password: str | None = None
    max_in_flight: int = 4


@dataclass
class PdfPageOutput:
    """The result of streaming one page: 1-based page number, text Documents and image records."""

    page: int
    documents: list[Document]
    images: list[dict]


@runtime_checkable
class PageSink(Protocol):
    """Any object that can stage a 1-based page as PDF bytes (e.g. ``ArtifactTransaction``)."""

    def write_page(self, page: int, data: bytes) -> None: ...


@runtime_checkable
class PdfPageProvider(Protocol):
    """A parser able to parse a PDF page by page."""

    def pdf_streaming_options(self) -> PdfStreamingOptions: ...

    def parse_pdf_page(
        self, page_pdf: bytes, page_index: int, metadata: dict[str, Any]
    ) -> tuple[list[Document], list[dict]]: ...


def _normalize_mimetype(mimetype: str | None) -> str:
    return (mimetype or "").split(";")[0].strip().lower()


def resolve_pdf_page_provider(
    file_handlers: Mapping[str, BaseBlobParser] | MimeTypeBasedParser,
    mimetype: str | None = PDF_MIMETYPE,
) -> PdfPageProvider | None:
    """Resolve the PDF page provider for ``mimetype`` from the final ``file_handlers`` mapping.

    Accepts either the final mapping (``mimetype -> parser``) or an object exposing
    ``handler_for(mimetype)`` (``MimeTypeBasedParser``). Only the PDF MIME is eligible: a
    non-PDF MIME returns None even when its handler implements the page provider protocol
    (e.g. a structured parser for docx/pptx/odt). Returns None when the MIME has no handler
    or the handler does not implement the page provider protocol (e.g. a PDF override
    without streaming support).
    """
    if not mimetype:
        return None
    normalized = _normalize_mimetype(mimetype)
    if normalized != PDF_MIMETYPE:
        return None
    if isinstance(file_handlers, Mapping):
        handler = file_handlers.get(mimetype)
        if handler is None:
            handler = file_handlers.get(normalized)
        if handler is None:
            for key, candidate in file_handlers.items():
                if _normalize_mimetype(key) == PDF_MIMETYPE:
                    handler = candidate
                    break
    else:
        handler_for = getattr(file_handlers, "handler_for", None)
        handler = handler_for(mimetype) if callable(handler_for) else None
        if handler is None and normalized != mimetype and callable(handler_for):
            handler = handler_for(normalized)
    if handler is None or not isinstance(handler, PdfPageProvider):
        return None
    return handler


def pdf_requires_password(data: bytes) -> bool:
    """Whether the PDF bytes require a password to open (``needs_pass``).

    Owner-password/permissions-only PDFs with an empty user password open without a
    password and return False. Unreadable or malformed bytes are treated as not
    password-protected.
    """
    try:
        doc = pymupdf.open(stream=bytes(data), filetype="pdf")
    except Exception:
        return False
    try:
        return bool(doc.needs_pass)
    except Exception:
        return False
    finally:
        doc.close()


def _open_pdf_source(
    pdf_source: bytes | str | os.PathLike[str], password: str | None
) -> pymupdf.Document:
    try:
        if isinstance(pdf_source, (bytes, bytearray, memoryview)):
            doc = pymupdf.open(stream=bytes(pdf_source), filetype="pdf")
        else:
            doc = pymupdf.open(os.fspath(pdf_source), filetype="pdf")
    except Exception as e:
        raise PdfParseError(f"Cannot open PDF source: {e}") from e

    if doc.needs_pass:
        if password is None:
            doc.close()
            raise PdfParseError("PDF source is encrypted and requires a password")
        try:
            authenticated = doc.authenticate(password)
        except Exception as e:
            doc.close()
            raise PdfParseError("Cannot authenticate the encrypted PDF source") from e
        if not authenticated:
            doc.close()
            raise PdfParseError("Invalid password for the encrypted PDF source")
    return doc


def _one_page_pdf(source: pymupdf.Document, page_index: int) -> bytes:
    one_page = pymupdf.open()
    try:
        one_page.insert_pdf(source, from_page=page_index, to_page=page_index)
        return one_page.tobytes()
    finally:
        one_page.close()


def _report_progress(
    on_progress: Callable[[int, int], None] | None, done: int, total: int
) -> None:
    if on_progress is None:
        return
    try:
        on_progress(done, total)
    except Exception as e:
        log.debug(f"PDF page progress callback failed: {e}")


def stream_pdf_pages(
    pdf_source: bytes | str | os.PathLike[str],
    provider: PdfPageProvider,
    page_sink: PageSink,
    *,
    metadata: Mapping[str, Any] | None = None,
    shrink_every: int = 1,
    on_progress: Callable[[int, int], None] | None = None,
) -> Iterator[PdfPageOutput]:
    """Stream a PDF page by page, staging one-page PDFs and yielding per-page parser results.

    Opens ``pdf_source`` once, authenticates it with the provider's password when encrypted, and for
    every 0-based page builds a standalone one-page PDF with ``insert_pdf(from_page=i, to_page=i)``,
    closes the one-page document and passes the same PDF bytes both to ``page_sink.write_page``
    (1-based) and to ``provider.parse_pdf_page``. ``pymupdf.TOOLS.store_shrink`` is called every
    ``shrink_every`` pages (every page by default) and after the last page. Zero-page PDFs yield
    nothing; corrupt PDFs raise ``PdfParseError`` without staging anything after the failed page
    (the sink owns atomicity).

    ``on_progress`` is an optional keyword-only callback invoked with ``(0, page_count)`` right
    after the page count is read and with ``(page_index + 1, page_count)`` after each page is
    written to ``page_sink`` and before it is parsed; no tick is emitted for a page whose
    ``write_page`` raised. Exceptions raised by the callback are caught and logged at debug so a
    failing callback never aborts parsing. Default ``None`` is behaviour-neutral.
    """
    options = provider.pdf_streaming_options()
    source_doc = _open_pdf_source(pdf_source, options.password)
    try:
        base_metadata: dict[str, Any] = {"source": ""}
        if metadata is not None:
            base_metadata.update(dict(metadata))
        try:
            base_metadata |= source_doc.metadata or {}
        except Exception as e:
            log.warning(f"Could not read PDF metadata: {e}")

        try:
            page_count = source_doc.page_count
        except Exception as e:
            raise PdfParseError(f"Cannot read the PDF page count: {e}") from e
        _report_progress(on_progress, 0, page_count)

        interval = max(1, int(shrink_every))
        for page_index in range(page_count):
            try:
                page_pdf = _one_page_pdf(source_doc, page_index)
            except Exception as e:
                raise PdfParseError(f"Cannot extract PDF page {page_index + 1}: {e}") from e
            page_sink.write_page(page_index + 1, page_pdf)
            _report_progress(on_progress, page_index + 1, page_count)
            documents, images = provider.parse_pdf_page(page_pdf, page_index, dict(base_metadata))
            if (page_index + 1) % interval == 0 or page_index + 1 == page_count:
                pymupdf.TOOLS.store_shrink(_STORE_SHRINK_PERCENT)
            yield PdfPageOutput(
                page=page_index + 1,
                documents=list(documents),
                images=list(images),
            )
    finally:
        source_doc.close()


def reconstruct_pdf_documents(
    page_docs: Sequence[Document],
    options: PdfStreamingOptions,
    metadata: Mapping[str, Any] | None = None,
) -> list[Document]:
    """Rebuild the parser Documents from per-page Documents and the provider options.

    ``mode="page"`` returns the per-page Documents unchanged. Otherwise (``mode="single"``) joins
    the stripped page contents with ``pages_delimiter`` and keeps the metadata of the first page
    Document without its ``page`` key (or ``metadata`` when there are no pages), matching
    ``PyMuPDFParser``.

    Single-mode page range contract (Option B): when there are page Documents and the first page
    metadata has no valid page range (``page_range_from_metadata`` is ``None``), the reconstructed
    Document gets ``page_start=1`` and ``page_end=len(page_docs)``. An existing valid range is
    kept, and an empty ``page_docs`` sequence adds no page keys. This is metadata-only: chunk
    boundaries are unchanged and the default ``mode="single"`` is kept (switching the default to
    ``mode="page"``, Option A, remains gated on rag-eval).
    """
    if options.mode == "page":
        return list(page_docs)
    content = options.pages_delimiter.join(doc.page_content.strip() for doc in page_docs)
    if page_docs:
        base_metadata = {key: value for key, value in page_docs[0].metadata.items() if key != "page"}
        if page_range_from_metadata(base_metadata) is None:
            base_metadata["page_start"] = 1
            base_metadata["page_end"] = len(page_docs)
    else:
        base_metadata = dict(metadata or {})
    return [Document(page_content=content, metadata=base_metadata)]
