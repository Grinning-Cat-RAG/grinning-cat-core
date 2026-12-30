"""qpdf fallback for PDF pages that PyMuPDF ``insert_pdf`` cannot extract."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pymupdf
import pytest

from cat.core_plugins.base_plugin.parsers import pdf_streaming
from cat.core_plugins.base_plugin.parsers.pdf_parser import PyMuPDFParser
from cat.core_plugins.base_plugin.parsers.pdf_streaming import (
    PdfParseError,
    stream_pdf_pages,
)


class _RecordingSink:
    def __init__(self):
        self.writes: list[tuple[int, bytes]] = []

    def write_page(self, page: int, data: bytes) -> None:
        self.writes.append((page, data))


def _pdf_bytes(tmp_path: Path, pages: int = 3, name: str = "multi.pdf") -> bytes:
    path = tmp_path / name
    doc = pymupdf.open()
    try:
        for number in range(1, pages + 1):
            page = doc.new_page()
            page.insert_text((72, 72), f"Page {number} alpha beta gamma")
        doc.save(path)
    finally:
        doc.close()
    return path.read_bytes()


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


def _broken_annotation_pdf_bytes() -> bytes:
    """Three-page PDF whose page 2 has a FreeText annotation with ``/AP /N 0 0 R``."""
    doc = pymupdf.open()
    try:
        for number in range(1, 4):
            page = doc.new_page()
            page.insert_text((72, 72), f"Page {number} alpha beta gamma")
        annot = doc[1].add_freetext_annot(pymupdf.Rect(72, 100, 300, 150), "Note")
        doc.xref_set_key(annot.xref, "AP", "<< /N 0 0 R >>")
        return doc.tobytes()
    finally:
        doc.close()


def _track_opened_docs(monkeypatch) -> list[pymupdf.Document]:
    opened: list[pymupdf.Document] = []
    real_open_source = pdf_streaming._open_pdf_source

    def tracking_open_source(source, password):
        doc = real_open_source(source, password)
        opened.append(doc)
        return doc

    monkeypatch.setattr(pdf_streaming, "_open_pdf_source", tracking_open_source)
    return opened


def test_normal_pdf_does_not_invoke_qpdf(tmp_path, monkeypatch):
    data = _pdf_bytes(tmp_path, pages=3)
    calls = []

    def fail_run(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("qpdf must not run for a normal PDF")

    monkeypatch.setattr(pdf_streaming.subprocess, "run", fail_run)
    sink = _RecordingSink()
    results = list(
        stream_pdf_pages(
            data,
            PyMuPDFParser(mode="page"),
            sink,
            metadata={"source": "normal.pdf"},
        )
    )
    assert [result.page for result in results] == [1, 2, 3]
    assert [page for page, _ in sink.writes] == [1, 2, 3]
    assert calls == []


def test_page_failure_repairs_once_and_reuses_repaired_document(tmp_path, monkeypatch):
    data = _pdf_bytes(tmp_path, pages=3)
    opened_docs = _track_opened_docs(monkeypatch)
    real_one_page = pdf_streaming._one_page_pdf
    one_page_calls = []

    def flaky_one_page(source, page_index):
        one_page_calls.append((source, page_index))
        if len(opened_docs) == 1 and source is opened_docs[0] and page_index == 1:
            raise RuntimeError("insert_pdf failed on page 2")
        return real_one_page(source, page_index)

    monkeypatch.setattr(pdf_streaming, "_one_page_pdf", flaky_one_page)
    repair_calls = []

    def fake_repair(pdf_source, password):
        repair_calls.append((pdf_source, password))
        return data

    monkeypatch.setattr(pdf_streaming, "_repair_pdf_with_qpdf", fake_repair)
    sink = _RecordingSink()
    results = list(
        stream_pdf_pages(
            data,
            PyMuPDFParser(mode="page"),
            sink,
            metadata={"source": "broken.pdf"},
        )
    )

    assert [result.page for result in results] == [1, 2, 3]
    assert [page for page, _ in sink.writes] == [1, 2, 3]
    assert [result.documents[0].page_content.strip() for result in results] == [
        "Page 1 alpha beta gamma",
        "Page 2 alpha beta gamma",
        "Page 3 alpha beta gamma",
    ]
    assert repair_calls == [(data, None)]
    assert len(opened_docs) == 2
    assert all(doc.is_closed for doc in opened_docs)
    assert [(source is opened_docs[0], page_index) for source, page_index in one_page_calls] == [
        (True, 0),
        (True, 1),
        (False, 1),
        (False, 2),
    ]


def test_qpdf_missing_raises_parse_error_with_original_page_context(tmp_path, monkeypatch):
    data = _pdf_bytes(tmp_path, pages=3)
    opened_docs = _track_opened_docs(monkeypatch)
    real_one_page = pdf_streaming._one_page_pdf

    def flaky_one_page(source, page_index):
        if page_index == 1:
            raise RuntimeError("insert_pdf failed on page 2")
        return real_one_page(source, page_index)

    monkeypatch.setattr(pdf_streaming, "_one_page_pdf", flaky_one_page)

    def missing_run(*args, **kwargs):
        raise FileNotFoundError("qpdf")

    monkeypatch.setattr(pdf_streaming.subprocess, "run", missing_run)
    sink = _RecordingSink()
    with pytest.raises(PdfParseError) as excinfo:
        list(
            stream_pdf_pages(
                data,
                PyMuPDFParser(mode="page"),
                sink,
                metadata={"source": "broken.pdf"},
            )
        )

    message = str(excinfo.value)
    assert "Cannot extract PDF page 2" in message
    assert "insert_pdf failed on page 2" in message
    assert "qpdf repair failed" in message
    assert "qpdf is not available" in message
    assert [page for page, _ in sink.writes] == [1]
    assert len(opened_docs) == 1
    assert opened_docs[0].is_closed


def test_qpdf_failure_raises_parse_error_with_truncated_stderr(tmp_path, monkeypatch):
    data = _pdf_bytes(tmp_path, pages=2)
    real_one_page = pdf_streaming._one_page_pdf

    def flaky_one_page(source, page_index):
        if page_index == 0:
            raise RuntimeError("insert_pdf failed on page 1")
        return real_one_page(source, page_index)

    monkeypatch.setattr(pdf_streaming, "_one_page_pdf", flaky_one_page)

    def failing_run(command, **kwargs):
        return subprocess.CompletedProcess(command, 2, stdout=b"", stderr=b"E" * 2000)

    monkeypatch.setattr(pdf_streaming.subprocess, "run", failing_run)
    sink = _RecordingSink()
    with pytest.raises(PdfParseError) as excinfo:
        list(
            stream_pdf_pages(
                data,
                PyMuPDFParser(mode="page"),
                sink,
                metadata={"source": "broken.pdf"},
            )
        )

    message = str(excinfo.value)
    assert "insert_pdf failed on page 1" in message
    assert "qpdf repair failed with exit code 2" in message
    assert "truncated" in message
    assert len(message) < 2000
    assert sink.writes == []


def test_page_count_mismatch_is_rejected(tmp_path, monkeypatch):
    data = _pdf_bytes(tmp_path, pages=3)
    short_data = _pdf_bytes(tmp_path, pages=1, name="short.pdf")
    opened_docs = _track_opened_docs(monkeypatch)
    real_one_page = pdf_streaming._one_page_pdf

    def flaky_one_page(source, page_index):
        if page_index == 1:
            raise RuntimeError("insert_pdf failed on page 2")
        return real_one_page(source, page_index)

    monkeypatch.setattr(pdf_streaming, "_one_page_pdf", flaky_one_page)
    monkeypatch.setattr(
        pdf_streaming, "_repair_pdf_with_qpdf", lambda pdf_source, password: short_data
    )
    sink = _RecordingSink()
    with pytest.raises(PdfParseError) as excinfo:
        list(
            stream_pdf_pages(
                data,
                PyMuPDFParser(mode="page"),
                sink,
                metadata={"source": "broken.pdf"},
            )
        )

    message = str(excinfo.value)
    assert "insert_pdf failed on page 2" in message
    assert "page count mismatch" in message
    assert "expected 3, got 1" in message
    assert [page for page, _ in sink.writes] == [1]
    assert len(opened_docs) == 2
    assert all(doc.is_closed for doc in opened_docs)


def test_retry_failure_after_repair_raises_parse_error_with_original_context(tmp_path, monkeypatch):
    data = _pdf_bytes(tmp_path, pages=3)
    opened_docs = _track_opened_docs(monkeypatch)
    real_one_page = pdf_streaming._one_page_pdf

    def flaky_one_page(source, page_index):
        if page_index == 1:
            raise RuntimeError("insert_pdf failed on page 2")
        return real_one_page(source, page_index)

    monkeypatch.setattr(pdf_streaming, "_one_page_pdf", flaky_one_page)
    monkeypatch.setattr(
        pdf_streaming, "_repair_pdf_with_qpdf", lambda pdf_source, password: data
    )
    sink = _RecordingSink()
    with pytest.raises(PdfParseError) as excinfo:
        list(
            stream_pdf_pages(
                data,
                PyMuPDFParser(mode="page"),
                sink,
                metadata={"source": "broken.pdf"},
            )
        )

    message = str(excinfo.value)
    assert "insert_pdf failed on page 2" in message
    assert "qpdf repair did not fix the page" in message
    assert [page for page, _ in sink.writes] == [1]
    assert len(opened_docs) == 2
    assert all(doc.is_closed for doc in opened_docs)


def test_encrypted_pdf_failure_passes_password_to_qpdf(tmp_path, monkeypatch):
    data = _encrypted_pdf_bytes(tmp_path, pages=2, user_pw="secret")
    opened_docs = _track_opened_docs(monkeypatch)
    real_one_page = pdf_streaming._one_page_pdf

    def flaky_one_page(source, page_index):
        if len(opened_docs) == 1 and page_index == 1:
            raise RuntimeError("insert_pdf failed on page 2")
        return real_one_page(source, page_index)

    monkeypatch.setattr(pdf_streaming, "_one_page_pdf", flaky_one_page)
    repair_calls = []

    def fake_repair(pdf_source, password):
        repair_calls.append(password)
        return data

    monkeypatch.setattr(pdf_streaming, "_repair_pdf_with_qpdf", fake_repair)
    sink = _RecordingSink()
    results = list(
        stream_pdf_pages(
            data,
            PyMuPDFParser(password="secret", mode="page"),
            sink,
            metadata={"source": "encrypted.pdf"},
        )
    )
    assert [result.page for result in results] == [1, 2]
    assert repair_calls == ["secret"]


def test_repair_temp_directory_is_cleaned_on_success_and_failure(tmp_path, monkeypatch):
    data = _pdf_bytes(tmp_path, pages=1)
    seen_paths = []

    def fake_run(command, **kwargs):
        assert isinstance(command, list)
        assert command[0] == "qpdf"
        assert "--replace-input" in command
        assert kwargs.get("shell") is not True
        temp_path = command[-1]
        seen_paths.append(temp_path)
        assert os.path.exists(temp_path)
        return subprocess.CompletedProcess(command, 0, stdout=b"", stderr=b"")

    monkeypatch.setattr(pdf_streaming.subprocess, "run", fake_run)
    assert pdf_streaming._repair_pdf_with_qpdf(data, None) == data
    assert len(seen_paths) == 1
    assert not os.path.exists(seen_paths[0])
    assert not os.path.exists(os.path.dirname(seen_paths[0]))

    def failing_run(command, **kwargs):
        seen_paths.append(command[-1])
        return subprocess.CompletedProcess(command, 2, stdout=b"", stderr=b"bad")

    monkeypatch.setattr(pdf_streaming.subprocess, "run", failing_run)
    with pytest.raises(PdfParseError, match="exit code 2"):
        pdf_streaming._repair_pdf_with_qpdf(data, None)
    assert len(seen_paths) == 2
    assert not os.path.exists(seen_paths[1])
    assert not os.path.exists(os.path.dirname(seen_paths[1]))


def test_qpdf_password_is_passed_and_not_logged(tmp_path, monkeypatch, caplog):
    data = _pdf_bytes(tmp_path, pages=1)
    commands = []

    def failing_run(command, **kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, 2, stdout=b"", stderr=b"encrypted")

    monkeypatch.setattr(pdf_streaming.subprocess, "run", failing_run)
    with pytest.raises(PdfParseError) as excinfo:
        pdf_streaming._repair_pdf_with_qpdf(data, "super-secret-pw")

    assert "--password=super-secret-pw" in commands[0]
    assert "super-secret-pw" not in str(excinfo.value)
    assert "super-secret-pw" not in caplog.text


@pytest.mark.skipif(shutil.which("qpdf") is None, reason="qpdf binary is not installed")
def test_real_qpdf_repairs_invalid_annotation_appearance_reference(tmp_path):
    data = _broken_annotation_pdf_bytes()
    source_path = tmp_path / "broken-annotation.pdf"
    source_path.write_bytes(data)

    source = pymupdf.open(stream=data, filetype="pdf")
    try:
        with pytest.raises(Exception, match="source object number out of range"):
            one = pymupdf.open()
            try:
                one.insert_pdf(source, from_page=1, to_page=1)
            finally:
                one.close()
    finally:
        source.close()

    sink = _RecordingSink()
    results = list(
        stream_pdf_pages(
            source_path,
            PyMuPDFParser(mode="page"),
            sink,
            metadata={"source": "broken-annotation.pdf"},
        )
    )
    assert [result.page for result in results] == [1, 2, 3]
    assert [page for page, _ in sink.writes] == [1, 2, 3]
    for number, result in enumerate(results, start=1):
        assert f"Page {number} alpha beta gamma" in result.documents[0].page_content
    assert source_path.read_bytes() == data
