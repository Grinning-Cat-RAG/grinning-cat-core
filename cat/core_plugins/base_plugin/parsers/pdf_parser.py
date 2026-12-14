from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Iterator

import pymupdf
from langchain_core.document_loaders import BaseBlobParser
from langchain_core.documents.base import Blob, Document

from cat.log import log


class PyMuPDFParser(BaseBlobParser):
    """Parse a blob from a PDF using the ``pymupdf`` library.

    Drop-in replacement for ``langchain_community.document_loaders.parsers.pdf.PyMuPDFParser``
    (the ``langchain-community`` package is sunset). Supports ``mode="single"``
    (one Document for the whole file, pages joined by ``pages_delimiter``) and
    ``mode="page"`` (one Document per page, with page number in metadata).

    Pages are extracted page by page with at most ``max_in_flight`` pages in flight, so a
    large PDF cannot load every page at once. ``mode="single"`` is reconstructed from the same
    per-page Documents (join with ``pages_delimiter``, drop the per-page ``page``), so its output
    is identical to a single-run parse.
    """

    _DEFAULT_PAGES_DELIMITER = "\n\n"

    def __init__(
        self,
        *,
        password: str | None = None,
        mode: str = "single",
        pages_delimiter: str | None = None,
        text_kwargs: dict | None = None,
        max_in_flight: int = 4,
    ):
        self._password = password
        self._mode = mode
        self._pages_delimiter = pages_delimiter or self._DEFAULT_PAGES_DELIMITER
        self._text_kwargs = text_kwargs or {}
        self._max_in_flight = max(1, int(max_in_flight))

    def _page_document(self, data: bytes, page_index: int, metadata: dict) -> Document:
        """Extract one page with its own handle, so threaded pages never share a handle."""
        doc = pymupdf.open(stream=data, filetype="pdf")
        try:
            if doc.is_encrypted and self._password is not None:
                doc.authenticate(self._password)
            content = doc.load_page(page_index).get_text(**self._text_kwargs)
        finally:
            doc.close()
        if self._mode == "page" and not content.endswith("\n"):
            content += "\n"
        return Document(page_content=content, metadata={**metadata, "page": page_index})

    def _iter_page_documents(self, data: bytes, page_count: int, metadata: dict) -> Iterator[Document]:
        """Yield page Documents in order while keeping at most ``max_in_flight`` pages in flight."""
        with ThreadPoolExecutor(max_workers=self._max_in_flight) as pool:
            in_flight: deque[tuple[int, Future[Document]]] = deque()
            next_page = 0

            def submit(index: int) -> tuple[int, Future[Document]]:
                return index, pool.submit(self._page_document, data, index, metadata)

            while next_page < page_count and len(in_flight) < self._max_in_flight:
                in_flight.append(submit(next_page))
                next_page += 1

            while in_flight:
                _, future = in_flight.popleft()
                yield future.result()
                if next_page < page_count:
                    in_flight.append(submit(next_page))
                    next_page += 1

    def _reconstruct_document(self, page_docs: list[Document], metadata: dict) -> Document:
        """Rebuild the single-run Document from the page Documents, exactly as before."""
        content = self._pages_delimiter.join(page.page_content.strip() for page in page_docs)
        base_metadata = (
            {key: value for key, value in page_docs[0].metadata.items() if key != "page"}
            if page_docs
            else metadata
        )
        return Document(page_content=content, metadata=base_metadata)

    def lazy_parse(self, blob: Blob) -> Iterator[Document]:
        with blob.as_bytes_io() as f:
            data = f.read()

        doc = pymupdf.open(stream=data, filetype="pdf")
        try:
            if doc.is_encrypted and self._password is not None:
                doc.authenticate(self._password)

            metadata = {"source": blob.source or ""}
            try:
                metadata |= doc.metadata or {}
            except Exception as e:
                log.warning(f"Could not read PDF metadata: {e}")

            page_count = doc.page_count
        finally:
            doc.close()

        if self._mode == "page":
            yield from self._iter_page_documents(data, page_count, metadata)
        else:
            page_docs = list(self._iter_page_documents(data, page_count, metadata))
            yield self._reconstruct_document(page_docs, metadata)
