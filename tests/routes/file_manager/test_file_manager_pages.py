from tests.utils import send_file

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


async def _set_local_file_manager(secure_client, secure_client_headers):
    response = await secure_client.put(
        "/file_manager/settings/LocalFileManagerConfig", headers=secure_client_headers, json={},
    )
    assert response.status_code == 200


async def test_pdf_page_count_and_render(secure_client, secure_client_headers, cheshire_cat):
    await _set_local_file_manager(secure_client, secure_client_headers)

    response, _ = await send_file("sample.pdf", "application/pdf", secure_client, secure_client_headers)
    assert response.status_code == 200

    # the page count of the PDF
    res = await secure_client.get("/file_manager/files/sample.pdf/pages", headers=secure_client_headers)
    assert res.status_code == 200
    count = res.json()["count"]
    assert count >= 1

    # a valid page is rendered as a PNG image
    res = await secure_client.get("/file_manager/files/sample.pdf/pages/1", headers=secure_client_headers)
    assert res.status_code == 200
    assert res.headers["content-type"] == "image/png"
    assert res.content.startswith(PNG_SIGNATURE)

    # an out-of-range page is not found
    res = await secure_client.get(
        f"/file_manager/files/sample.pdf/pages/{count + 1}", headers=secure_client_headers
    )
    assert res.status_code == 404


async def test_non_pdf_page_rejected(secure_client, secure_client_headers, cheshire_cat):
    await _set_local_file_manager(secure_client, secure_client_headers)

    response, _ = await send_file("sample.txt", "text/plain", secure_client, secure_client_headers)
    assert response.status_code == 200

    # a non-PDF source cannot be parsed as a PDF
    res = await secure_client.get("/file_manager/files/sample.txt/pages", headers=secure_client_headers)
    assert res.status_code == 400

    res = await secure_client.get("/file_manager/files/sample.txt/pages/1", headers=secure_client_headers)
    assert res.status_code == 400
