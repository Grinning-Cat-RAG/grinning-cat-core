import os

import pymupdf

from cat.rabbit_hole import chunks
from tests.utils import agent_id

PDF_PAGE_1 = b"%PDF-1.4\n% stored page one\n"
PDF_PAGE_2 = b"%PDF-1.4\n% stored page two\n"


async def _set_local_file_manager(secure_client, secure_client_headers, cheshire_cat):
    response = await secure_client.put(
        "/file_manager/settings/LocalFileManagerConfig", headers=secure_client_headers, json={},
    )
    assert response.status_code == 200
    cheshire_cat.file_manager = await cheshire_cat.service_provider.get_file_manager(
        cheshire_cat.agent_key, cheshire_cat.plugin_manager,
    )


def _stage_pages(file_manager, source, pages, *, chat_id=None):
    with chunks.ArtifactTransaction(file_manager, agent_id, chat_id, source) as transaction:
        for number, data in enumerate(pages, start=1):
            transaction.write_page(number, data)
        transaction.write_chunks([], [])


async def test_pdf_page_count_and_serve_stored_pdf(
    secure_client, secure_client_headers, cheshire_cat
):
    await _set_local_file_manager(secure_client, secure_client_headers, cheshire_cat)
    _stage_pages(cheshire_cat.file_manager, "sample.pdf", [PDF_PAGE_1, PDF_PAGE_2])

    res = await secure_client.get("/file_manager/files/sample.pdf/pages", headers=secure_client_headers)
    assert res.status_code == 200
    assert res.json() == {"count": 2}

    res = await secure_client.get("/file_manager/files/sample.pdf/pages/1", headers=secure_client_headers)
    assert res.status_code == 200
    assert res.headers["content-type"] == "application/pdf"
    assert res.content == PDF_PAGE_1

    res = await secure_client.get("/file_manager/files/sample.pdf/pages/2", headers=secure_client_headers)
    assert res.status_code == 200
    assert res.headers["content-type"] == "application/pdf"
    assert res.content == PDF_PAGE_2

    for page in (0, 3, 999):
        res = await secure_client.get(
            f"/file_manager/files/sample.pdf/pages/{page}", headers=secure_client_headers,
        )
        assert res.status_code == 404


async def test_page_endpoints_never_open_or_render_a_pdf(
    secure_client, secure_client_headers, cheshire_cat, monkeypatch
):
    from cat.routes import file_manager as file_manager_module

    assert not hasattr(file_manager_module, "pymupdf")
    assert not hasattr(file_manager_module, "_load_pdf")
    for name in ("PDF_PAGE_DEFAULT_DPI", "PDF_PAGE_MIN_DPI", "PDF_PAGE_MAX_DPI"):
        assert not hasattr(file_manager_module, name)

    await _set_local_file_manager(secure_client, secure_client_headers, cheshire_cat)
    _stage_pages(cheshire_cat.file_manager, "sample.pdf", [PDF_PAGE_1])

    def _no_pdf_open(*args, **kwargs):
        raise AssertionError("the page endpoints must not open the PDF at request time")

    def _no_pixmap(*args, **kwargs):
        raise AssertionError("the page endpoints must not render page images")

    def _no_download(*args, **kwargs):
        raise AssertionError("the page endpoints must not read the source PDF")

    monkeypatch.setattr(pymupdf, "open", _no_pdf_open)
    monkeypatch.setattr(pymupdf.Page, "get_pixmap", _no_pixmap)
    monkeypatch.setattr(cheshire_cat.file_manager, "download_file", _no_download)

    res = await secure_client.get("/file_manager/files/sample.pdf/pages", headers=secure_client_headers)
    assert res.status_code == 200
    assert res.json() == {"count": 1}

    res = await secure_client.get("/file_manager/files/sample.pdf/pages/1", headers=secure_client_headers)
    assert res.status_code == 200
    assert res.content == PDF_PAGE_1
    assert "dpi" not in res.request.url.params


async def test_missing_page_sidecar_or_page_returns_404(
    secure_client, secure_client_headers, cheshire_cat
):
    await _set_local_file_manager(secure_client, secure_client_headers, cheshire_cat)
    file_manager = cheshire_cat.file_manager

    # legacy source: uploaded bytes without page artifacts
    file_manager.write_file(b"plain text", "legacy.txt", agent_id)
    res = await secure_client.get("/file_manager/files/legacy.txt/pages", headers=secure_client_headers)
    assert res.status_code == 404
    res = await secure_client.get("/file_manager/files/legacy.txt/pages/1", headers=secure_client_headers)
    assert res.status_code == 404

    # corrupt sidecar
    file_manager.write_file(b"{not json", chunks.pages_metadata_name("corrupt.pdf"), agent_id)
    res = await secure_client.get("/file_manager/files/corrupt.pdf/pages", headers=secure_client_headers)
    assert res.status_code == 404

    # sidecar says 2 pages but page 2 is missing
    with chunks.ArtifactTransaction(file_manager, agent_id, None, "partial.pdf") as transaction:
        transaction.write_page(1, PDF_PAGE_1)
        transaction.write_page(2, PDF_PAGE_2)
        transaction.write_chunks([], [])
    file_manager.remove_file(
        os.path.join(agent_id, chunks.page_artifact_name("partial.pdf", 2)),
    )
    res = await secure_client.get("/file_manager/files/partial.pdf/pages", headers=secure_client_headers)
    assert res.status_code == 200
    assert res.json() == {"count": 2}
    res = await secure_client.get("/file_manager/files/partial.pdf/pages/1", headers=secure_client_headers)
    assert res.status_code == 200
    res = await secure_client.get("/file_manager/files/partial.pdf/pages/2", headers=secure_client_headers)
    assert res.status_code == 404


async def test_non_pdf_source_without_pages_returns_404(
    secure_client, secure_client_headers, cheshire_cat
):
    await _set_local_file_manager(secure_client, secure_client_headers, cheshire_cat)
    cheshire_cat.file_manager.write_file(b"plain text", "sample.txt", agent_id)

    res = await secure_client.get("/file_manager/files/sample.txt/pages", headers=secure_client_headers)
    assert res.status_code == 404

    res = await secure_client.get("/file_manager/files/sample.txt/pages/1", headers=secure_client_headers)
    assert res.status_code == 404


async def test_chat_scoped_pages_use_the_chat_owner_folder(
    secure_client, secure_client_headers, cheshire_cat, stray_no_memory
):
    await _set_local_file_manager(secure_client, secure_client_headers, cheshire_cat)
    chat_id = stray_no_memory.id
    chat_headers = secure_client_headers | {"X-Chat-ID": chat_id}
    _stage_pages(cheshire_cat.file_manager, "chat.pdf", [PDF_PAGE_1], chat_id=chat_id)

    res = await secure_client.get("/file_manager/files/chat.pdf/pages", headers=chat_headers)
    assert res.status_code == 200
    assert res.json() == {"count": 1}
    res = await secure_client.get("/file_manager/files/chat.pdf/pages/1", headers=chat_headers)
    assert res.status_code == 200
    assert res.content == PDF_PAGE_1

    # the agent scope does not see the chat's pages
    res = await secure_client.get("/file_manager/files/chat.pdf/pages", headers=secure_client_headers)
    assert res.status_code == 404


async def test_page_endpoints_keep_auth_and_path_sanitization(
    secure_client, secure_client_headers, cheshire_cat
):
    res = await secure_client.get("/file_manager/files/sample.pdf/pages")
    assert res.status_code == 401
    res = await secure_client.get("/file_manager/files/sample.pdf/pages/1")
    assert res.status_code == 401

    await _set_local_file_manager(secure_client, secure_client_headers, cheshire_cat)
    _stage_pages(cheshire_cat.file_manager, "sample.pdf", [PDF_PAGE_1])

    for source in ("bad$name", "..%2Fsecret", "%2E%2E%2Fsecret"):
        res = await secure_client.get(f"/file_manager/files/{source}/pages", headers=secure_client_headers)
        assert res.status_code == 400, (source, res.status_code)
    res = await secure_client.get(
        "/file_manager/files/sample.pdf/pages/1", params={"dpi": 300}, headers=secure_client_headers,
    )
    assert res.status_code == 200
    assert res.headers["content-type"] == "application/pdf"
    assert res.content == PDF_PAGE_1
