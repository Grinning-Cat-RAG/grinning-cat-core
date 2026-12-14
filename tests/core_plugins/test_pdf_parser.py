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

from cat.core_plugins.base_plugin.parsers.pdf_parser import PyMuPDFParser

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


def test_single_run_reconstructs_the_page_documents_exactly(tmp_path):
    blob = _blob(_pdf_bytes(tmp_path))

    [single] = list(PyMuPDFParser().lazy_parse(blob))
    page_docs = list(PyMuPDFParser(mode="page").lazy_parse(blob))

    assert [doc.metadata["page"] for doc in page_docs] == list(range(PAGES))
    assert "page" not in single.metadata
    assert single.metadata == {k: v for k, v in page_docs[0].metadata.items() if k != "page"}
    assert single.page_content == "\n\n".join(doc.page_content.strip() for doc in page_docs)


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
