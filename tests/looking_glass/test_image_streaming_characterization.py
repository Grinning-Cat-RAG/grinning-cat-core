"""Characterization of the image lifecycle streaming must preserve (todo 5).

These tests pin the behavior that existed before the reference-based image
streaming change: the stored chunks payload shape and `.rabbithole` keep the
images (and pages, when present), `_pending_chunks` carries reference entries
without bytes, and deleting a source removes those artifacts and fires the
image delete hook. They must pass on unchanged code and after the change.
"""
import json
import os
from types import SimpleNamespace

from langchain_core.documents import Document

from cat.core_plugins.base_plugin.file_managers.custom import LocalFileManager
from cat.db.cruds import ingestions as crud_ingestions
from cat.rabbit_hole import RabbitHole, chunks
from cat.rabbit_hole.phases import IngestionSource


class _Files(LocalFileManager):
    def __init__(self, root):
        super().__init__()
        self._root_dir = str(root)


class _PassThroughPluginManager:
    def __init__(self):
        self.calls = []

    async def execute_hook(self, name, value, *args, caller=None):
        if name == "rabbithole_converts_source_to_pdf":
            return None
        self.calls.append(name)
        return value


def test_characterization_non_pdf_chunks_images_and_delete_all(tmp_path):
    files = _Files(tmp_path)
    docs = [Document(page_content="hello", metadata={"source": "doc.txt"})]
    images = [
        {"image_bytes": b"img-0", "image_base64": "aWdub3JlZA==", "image_mime_type": "image/png"},
        {"image_bytes": b"img-1", "image_mime_type": "image/jpeg"},
    ]
    sha = chunks.source_id("doc.txt")

    chunks.write_chunks(files, "agent", None, "doc.txt", docs, images)
    chunks.write_source_bytes(files, "agent", None, "doc.txt", b"source")

    rabbit_hole_dir = os.path.join(files._root_dir, "agent", chunks.FOLDER)
    assert sorted(os.listdir(rabbit_hole_dir)) == sorted([
        f"{sha}.json", f"{sha}.img0", f"{sha}.img1", f"{sha}.source",
    ])
    raw = files.read_file(f".rabbithole/{sha}.json", "agent")
    assert raw is not None
    payload = json.loads(raw)
    assert payload["images"] == [{"image_mime_type": "image/png"}, {"image_mime_type": "image/jpeg"}]
    assert "image_bytes" not in json.dumps(payload) and "image_base64" not in json.dumps(payload)

    payload_docs, payload_images = chunks.read_chunks_payload(files, "agent", None, "doc.txt")
    assert [d.page_content for d in payload_docs] == ["hello"]
    assert payload_images == [{"image_mime_type": "image/png"}, {"image_mime_type": "image/jpeg"}]

    read_docs, read_images = chunks.read_chunks(files, "agent", None, "doc.txt")
    assert [d.page_content for d in read_docs] == ["hello"]
    assert [(i["image_bytes"], i["image_base64"]) for i in read_images] == [
        (b"img-0", "aW1nLTA="), (b"img-1", "aW1nLTE="),
    ]

    # page artifacts never enter ``_stored`` (which lists image artifacts only)
    files.write_file(b"%PDF-1", f".rabbithole/{sha}.page1.pdf", "agent")
    files.write_file(b'{"count": 1}', f".rabbithole/{sha}.pages.json", "agent")
    assert sorted(chunks._stored(files, "agent", "doc.txt")) == sorted([
        f"agent/.rabbithole/{sha}.img0", f"agent/.rabbithole/{sha}.img1",
    ])

    chunks.delete_all(files, "agent", None, "doc.txt", keep_source=True)
    assert os.listdir(rabbit_hole_dir) == [f"{sha}.source"]
    chunks.delete_all(files, "agent", None, "doc.txt")
    assert os.listdir(rabbit_hole_dir) == []


async def test_characterization_non_pdf_parsing_keeps_reference_entries_in_pending(tmp_path, monkeypatch):
    files = _Files(tmp_path)
    plugin_manager = _PassThroughPluginManager()
    cat = SimpleNamespace(agent_key="agent", file_manager=files, plugin_manager=plugin_manager)
    rabbit_hole = RabbitHole()
    rabbit_hole.cat = cat
    rabbit_hole.stray = None
    source = IngestionSource("agent", None, "doc.md")
    data = b"the same bytes " * 20
    files.write_file(data, "doc.md", "agent")
    rabbit_hole._pending = (source.name, data)

    async def fake_parse(self, source_name, file_bytes, content_type, transaction=None):
        return (
            [Document(page_content="some text content " * 20)],
            [{"image_bytes": b"img", "image_mime_type": "image/png"}],
        )

    async def get_status(agent_id, chat_id, name):
        return {"content_type": "text/markdown", "metadata": {}}

    monkeypatch.setattr(RabbitHole, "_parse_to_docs", fake_parse)
    monkeypatch.setattr(crud_ingestions, "get_status", get_status)

    result = await rabbit_hole._parsing_chunking(source)

    assert result.status == "done"
    pending = rabbit_hole._pending_chunks
    assert pending is not None and pending[0] == "doc.md"
    assert pending[2] == [{"image_mime_type": "image/png"}]
    assert all("image_bytes" not in entry and "image_base64" not in entry for entry in pending[2])
    assert pending[3] is None
    assert chunks.read_page_count(files, "agent", None, "doc.md") is None
    assert chunks.list_page_artifacts(files, "agent", None, "doc.md") == []
    assert files.read_file(f".rabbithole/{chunks.source_id('doc.md')}.img0", "agent") == b"img"

    await rabbit_hole.delete_parsing_chunking(source, cat)

    assert chunks._stored(files, "agent", "doc.md") == []
    assert "rabbithole_deletes_source_images" in plugin_manager.calls
