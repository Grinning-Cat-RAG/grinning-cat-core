"""The files the RabbitHole keeps for a source (``cat.rabbit_hole.chunks``) and their place among the agent's files."""
import json
import os
from types import SimpleNamespace
from typing import List

import pytest
from langchain_core.documents import Document

from cat.core_plugins.base_plugin.file_managers.custom import LocalFileManager
from cat.rabbit_hole import RabbitHole, chunks
from cat.services.factory.file_manager import DummyFileManager, FileResponse


@pytest.fixture
def files():
    return LocalFileManager()


def test_characterization_current_artifacts_layout(files):
    """Characterization: the current chunks, images and source layout before page artifacts exist."""
    docs = [Document(page_content="hello", metadata={"source": "doc.pdf"})]
    images = [
        {"image_bytes": b"img-0", "image_base64": "ignored", "image_mime_type": "image/png"},
        {"image_bytes": b"img-1", "image_mime_type": "image/jpeg"},
    ]
    sha = chunks.source_id("doc.pdf")

    chunks.write_chunks(files, "a1", "c1", "doc.pdf", docs, images)
    chunks.write_source_bytes(files, "a1", "c1", "doc.pdf", b"source-bytes")

    rabbit_hole = os.path.join(files._root_dir, "a1", "c1", ".rabbithole")
    assert sorted(os.listdir(rabbit_hole)) == sorted([
        f"{sha}.json", f"{sha}.img0", f"{sha}.img1", f"{sha}.source",
    ])
    payload = json.loads(files.read_file(f".rabbithole/{sha}.json", "a1/c1"))
    assert set(payload) == {"docs", "images"}
    assert payload["docs"] == [{
        "id": None, "metadata": {"source": "doc.pdf"}, "page_content": "hello", "type": "Document",
    }]
    assert payload["images"] == [{"image_mime_type": "image/png"}, {"image_mime_type": "image/jpeg"}]
    assert sorted(chunks._stored(files, "a1/c1", "doc.pdf")) == sorted([
        f"a1/c1/.rabbithole/{sha}.img0", f"a1/c1/.rabbithole/{sha}.img1",
    ])

    read_docs, read_images = chunks.read_chunks(files, "a1", "c1", "doc.pdf")
    assert [(d.page_content, d.metadata) for d in read_docs] == [("hello", {"source": "doc.pdf"})]
    assert [(i["image_bytes"], i["image_base64"], i["image_mime_type"]) for i in read_images] == [
        (b"img-0", "aW1nLTA=", "image/png"), (b"img-1", "aW1nLTE=", "image/jpeg"),
    ]

    chunks.delete_all(files, "a1", "c1", "doc.pdf", keep_source=True)
    assert sorted(os.listdir(rabbit_hole)) == [f"{sha}.source"]
    chunks.delete_all(files, "a1", "c1", "doc.pdf")
    assert os.listdir(rabbit_hole) == []


def test_chunks_and_images_round_trip(files):
    docs = [Document(page_content="uno", metadata={"page": 1}), Document(page_content="due ü", metadata={})]
    images = [{"image_bytes": b"\x89PNG1", "image_base64": "ignored", "image_mime_type": "image/png"},
              {"image_bytes": b"\xff\xd8JPG", "image_mime_type": "image/jpeg"}]

    chunks.write_chunks(files, "a1", "c1", "doc.pdf", docs, images)
    read_docs, read_images = chunks.read_chunks(files, "a1", "c1", "doc.pdf")

    assert [(d.page_content, d.metadata) for d in read_docs] == [("uno", {"page": 1}), ("due ü", {})]
    assert [(i["image_bytes"], i["image_mime_type"]) for i in read_images] == [
        (b"\x89PNG1", "image/png"), (b"\xff\xd8JPG", "image/jpeg"),
    ]
    assert read_images[0]["image_base64"] == "iVBORzE="


def test_missing_chunks_or_images_are_reported(files):
    with pytest.raises(FileNotFoundError):
        chunks.read_chunks(files, "a1", None, "doc.pdf")

    chunks.write_chunks(files, "a1", None, "doc.pdf", [Document(page_content="x")], [{"image_bytes": b"i"}])
    files.remove_file("a1/.rabbithole/" + chunks.source_id("doc.pdf") + ".img0")
    with pytest.raises(FileNotFoundError, match="image 0"):
        chunks.read_chunks(files, "a1", None, "doc.pdf")


def test_a_file_manager_that_cannot_write_fails_loudly():
    with pytest.raises(IOError):
        chunks.write_chunks(DummyFileManagerFailing(), "a1", None, "doc.pdf", [], [])
    with pytest.raises(IOError):
        chunks.write_chunks(DummyFileManagerFailing(), "a1", None, "doc.pdf", [], [{"image_bytes": b"i"}])
    with pytest.raises(IOError):
        chunks.write_source_bytes(DummyFileManagerFailing(), "a1", None, "https://x.org", b"b")


class DummyFileManagerFailing(DummyFileManager):
    def write_file(self, file_content, remote_filename, remote_root_dir=None) -> bool:
        return False


def test_the_bytes_of_a_source_come_from_the_uploaded_file_or_from_the_kept_copy(files):
    assert chunks.read_source_bytes(files, "a1", None, "doc.pdf") is None

    chunks.write_source_bytes(files, "a1", None, "https://x.org/page", b"html")
    files.write_file(b"pdf", "doc.pdf", "a1")
    chunks.write_source_bytes(files, "a1", None, "doc.pdf", b"copy")

    assert chunks.read_source_bytes(files, "a1", None, "https://x.org/page") == b"html"
    assert chunks.read_source_bytes(files, "a1", None, "doc.pdf") == b"pdf"  # the uploaded file wins
    files.remove_file("a1/doc.pdf")
    assert chunks.read_source_bytes(files, "a1", None, "doc.pdf") == b"copy"


def test_deleting_removes_every_kept_file_or_all_but_the_bytes(files):
    chunks.write_chunks(files, "a1", None, "doc.pdf", [Document(page_content="x")], [{"image_bytes": b"1"}, {"image_bytes": b"2"}])
    chunks.write_source_bytes(files, "a1", None, "doc.pdf", b"copy")

    chunks.delete_all(files, "a1", None, "doc.pdf", keep_source=True)
    assert chunks.read_source_bytes(files, "a1", None, "doc.pdf") == b"copy"
    with pytest.raises(FileNotFoundError):
        chunks.read_chunks(files, "a1", None, "doc.pdf")
    assert not files.file_exists(".rabbithole/" + chunks.source_id("doc.pdf") + ".img1", "a1")

    chunks.delete_all(files, "a1", None, "doc.pdf")
    chunks.delete_all(files, "a1", None, "doc.pdf")  # idempotent
    assert chunks.read_source_bytes(files, "a1", None, "doc.pdf") is None


def test_the_kept_files_are_not_listed_and_hidden_files_hide_only_themselves(files):
    files.write_file(b"x", "doc.pdf", "a1")
    files.write_file(b"x", ".gitignore", "a1")
    chunks.write_chunks(files, "a1", None, "doc.pdf", [Document(page_content="x")], [])

    assert [f.name for f in files.list_files("a1")] == ["doc.pdf"]


class ListingFileManager(DummyFileManager):
    """A file manager of a storage listing every file under a prefix (as an object store does)."""

    def __init__(self, paths: List[str]):
        super().__init__()
        self.paths = paths

    def _list_files(self, remote_root_dir: str) -> List[FileResponse]:
        root = remote_root_dir.rstrip("/") + "/"
        return [
            FileResponse(path=p, name=p.rsplit("/", 1)[-1], hash="", size=0, last_modified="")
            for p in self.paths if p.startswith(root)
        ]


def test_a_listing_storage_hides_the_kept_files_and_finds_files_in_subfolders():
    manager = ListingFileManager([])
    root = manager._root_dir
    manager.paths = [f"{root}/a1/doc.pdf", f"{root}/a1/.rabbithole/abc.json", f"{root}/a1/__pycache__/x.pyc"]

    assert [f.name for f in manager.list_files("a1")] == ["doc.pdf"]
    assert manager.file_exists(".rabbithole/abc.json", "a1")
    assert manager.file_exists("doc.pdf", "a1")
    assert not manager.file_exists(".rabbithole/other.json", "a1")
    assert manager.file_exists(f"{root}/a1/doc.pdf")


def test_moving_the_files_of_an_agent_keeps_its_subfolders(files, tmp_path):
    files.write_file(b"pdf", "doc.pdf", "a1")
    files.write_file(b"chat", "c1/notes.txt", "a1")
    chunks.write_chunks(files, "a1", None, "doc.pdf", [Document(page_content="x")], [{"image_bytes": b"i"}])

    downloaded = files.download_folder(str(tmp_path), "a1")
    files.upload_folder(str(tmp_path), "a2")

    assert len(downloaded) == 4
    assert files.read_file("doc.pdf", "a2") == b"pdf"
    assert files.read_file("notes.txt", "a2/c1") == b"chat"
    docs, images = chunks.read_chunks(files, "a2", None, "doc.pdf")
    assert docs[0].page_content == "x" and images[0]["image_bytes"] == b"i"


def test_images_of_a_source_are_found_without_probing_each_one(files):
    chunks.write_chunks(files, "a1", None, "doc.pdf", [Document(page_content="x")], [{"image_bytes": b"1"}] * 3)
    chunks.write_chunks(files, "a1", None, "other.pdf", [Document(page_content="x")], [{"image_bytes": b"2"}])

    chunks.delete_all(files, "a1", None, "doc.pdf")

    assert chunks.read_chunks(files, "a1", None, "other.pdf")[1][0]["image_bytes"] == b"2"
    assert sorted(f.name for f in files._list_files(files._root_dir + "/a1/.rabbithole")) == sorted([
        chunks.source_id("other.pdf") + ".json", chunks.source_id("other.pdf") + ".img0",
    ])


def _rabbit_hole_names(files, folder="a1"):
    path = os.path.join(files._root_dir, folder, chunks.FOLDER)
    return sorted(os.listdir(path)) if os.path.isdir(path) else []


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


class FailingWriteFileManager(LocalFileManager):
    def __init__(self, fail_remote=None):
        super().__init__()
        self.fail_remote = fail_remote

    def write_file(self, file_content, remote_filename, remote_root_dir=None):
        if remote_filename == self.fail_remote:
            return False
        return super().write_file(file_content, remote_filename, remote_root_dir)


def _commit_artifacts(files, agent_id, chat_id, source, pages, images=(), docs=None, image_entries=None):
    images = list(images)
    docs = docs if docs is not None else [Document(page_content="x")]
    image_entries = image_entries if image_entries is not None else [
        {"image_bytes": data, "image_mime_type": "image/png"} for data in images
    ]
    with chunks.ArtifactTransaction(files, agent_id, chat_id, source) as tx:
        for number, data in pages:
            tx.write_page(number, data)
        tx.write_chunks(docs, image_entries)


def test_page_artifact_naming_is_one_based_pdf_and_sidecar():
    sha = chunks.source_id("doc.pdf")

    assert chunks.page_artifact_name("doc.pdf", 1) == f".rabbithole/{sha}.page1.pdf"
    assert chunks.page_artifact_name("doc.pdf", 3) == f".rabbithole/{sha}.page3.pdf"
    assert chunks.pages_metadata_name("doc.pdf") == f".rabbithole/{sha}.pages.json"
    with pytest.raises(ValueError):
        chunks.page_artifact_name("doc.pdf", 0)
    with pytest.raises(ValueError):
        chunks.page_artifact_name("doc.pdf", True)


def test_page_artifacts_round_trip_count_read_list_and_sidecar_payload(files):
    _commit_artifacts(
        files, "a1", "c1", "doc.pdf", [(1, b"%PDF-1"), (2, b"%PDF-2")],
        images=[b"img"], docs=[Document(page_content="x", metadata={"page": 1})],
    )
    sha = chunks.source_id("doc.pdf")

    assert chunks.read_page_count(files, "a1", "c1", "doc.pdf") == 2
    assert json.loads(files.read_file(f".rabbithole/{sha}.pages.json", "a1/c1")) == {"count": 2}
    assert chunks.read_page(files, "a1", "c1", "doc.pdf", 1) == b"%PDF-1"
    assert chunks.read_page(files, "a1", "c1", "doc.pdf", 2) == b"%PDF-2"
    assert chunks.read_page(files, "a1", "c1", "doc.pdf", 0) is None
    assert chunks.read_page(files, "a1", "c1", "doc.pdf", 3) is None
    assert chunks.list_page_artifacts(files, "a1", "c1", "doc.pdf") == [
        f"a1/c1/.rabbithole/{sha}.page1.pdf",
        f"a1/c1/.rabbithole/{sha}.page2.pdf",
    ]
    assert _rabbit_hole_names(files, "a1/c1") == sorted([
        f"{sha}.json", f"{sha}.img0", f"{sha}.page1.pdf", f"{sha}.page2.pdf", f"{sha}.pages.json",
    ])
    assert files.list_files("a1/c1") == []


def test_stored_lists_only_images_with_page_artifacts_present(files):
    _commit_artifacts(
        files, "a1", None, "doc.pdf", [(1, b"%PDF-1"), (2, b"%PDF-2")], images=[b"i0", b"i1"],
    )
    sha = chunks.source_id("doc.pdf")
    files.write_file(b"stale", f".rabbithole/{sha}.staging.page9.pdf", "a1")

    stored = chunks._stored(files, "a1", "doc.pdf")
    assert sorted(stored) == sorted([
        f"a1/.rabbithole/{sha}.img0", f"a1/.rabbithole/{sha}.img1",
    ])
    assert len(stored) == 2


def test_delete_page_artifacts_removes_pages_and_sidecar_only(files):
    _commit_artifacts(files, "a1", None, "doc.pdf", [(1, b"%PDF-1"), (2, b"%PDF-2")], images=[b"img"])
    sha = chunks.source_id("doc.pdf")

    chunks.delete_page_artifacts(files, "a1", None, "doc.pdf")
    chunks.delete_page_artifacts(files, "a1", None, "doc.pdf")  # idempotent

    assert chunks.read_page_count(files, "a1", None, "doc.pdf") is None
    assert chunks.list_page_artifacts(files, "a1", None, "doc.pdf") == []
    assert chunks.read_page(files, "a1", None, "doc.pdf", 1) is None
    assert _rabbit_hole_names(files) == sorted([f"{sha}.img0", f"{sha}.json"])
    docs, images = chunks.read_chunks(files, "a1", None, "doc.pdf")
    assert [d.page_content for d in docs] == ["x"] and images[0]["image_bytes"] == b"img"


def test_delete_all_removes_pages_sidecar_images_chunks_and_source(files):
    _commit_artifacts(files, "a1", None, "doc.pdf", [(1, b"%PDF-1"), (2, b"%PDF-2")], images=[b"i0", b"i1"])
    chunks.write_source_bytes(files, "a1", None, "doc.pdf", b"source")
    sha = chunks.source_id("doc.pdf")
    files.write_file(b"stale", f".rabbithole/{sha}.staging.page1.pdf", "a1")

    chunks.delete_all(files, "a1", None, "doc.pdf", keep_source=True)

    assert _rabbit_hole_names(files) == [f"{sha}.source"]
    assert chunks.read_page_count(files, "a1", None, "doc.pdf") is None
    assert chunks.list_page_artifacts(files, "a1", None, "doc.pdf") == []
    assert chunks._stored(files, "a1", "doc.pdf") == []
    with pytest.raises(FileNotFoundError):
        chunks.read_chunks(files, "a1", None, "doc.pdf")

    chunks.delete_all(files, "a1", None, "doc.pdf")
    assert _rabbit_hole_names(files) == []


def test_page_count_is_unavailable_for_missing_or_corrupt_sidecar(files):
    assert chunks.read_page_count(files, "a1", None, "doc.pdf") is None
    sha = chunks.source_id("doc.pdf")
    files.write_file(b"%PDF-1", f".rabbithole/{sha}.page1.pdf", "a1")

    assert chunks.read_page_count(files, "a1", None, "doc.pdf") is None
    assert chunks.read_page(files, "a1", None, "doc.pdf", 1) == b"%PDF-1"
    for payload in (b"not json", b"[]", b"null", b"{}", b'{"count": "2"}', b'{"count": -1}', b'{"count": true}'):
        files.write_file(payload, f".rabbithole/{sha}.pages.json", "a1")
        assert chunks.read_page_count(files, "a1", None, "doc.pdf") is None

    files.write_file(b'{"count": 0}', f".rabbithole/{sha}.pages.json", "a1")
    assert chunks.read_page_count(files, "a1", None, "doc.pdf") == 0
    files.write_file(b'{"count": 12}', f".rabbithole/{sha}.pages.json", "a1")
    assert chunks.read_page_count(files, "a1", None, "doc.pdf") == 12


def test_copy_page_artifacts_streams_pages_and_replaces_target():
    manager = RecordingFileManager()
    _commit_artifacts(manager, "a1", "c1", "source.pdf", [(1, b"%PDF-s1"), (2, b"%PDF-s2"), (3, b"%PDF-s3")])
    _commit_artifacts(manager, "a2", None, "target.pdf", [(1, b"%PDF-old1"), (2, b"%PDF-old2"), (3, b"%PDF-old3"),
                                                          (4, b"%PDF-old4")])
    chunks.write_chunks(manager, "a2", None, "target.pdf", [Document(page_content="old")], [{"image_bytes": b"oldimg"}])
    manager.calls.clear()
    source_sha = chunks.source_id("source.pdf")
    target_sha = chunks.source_id("target.pdf")

    count = chunks.copy_page_artifacts(
        manager, "a1", "c1", "source.pdf", manager, "a2", None, "target.pdf",
    )

    assert count == 3
    assert chunks.read_page_count(manager, "a2", None, "target.pdf") == 3
    assert [chunks.read_page(manager, "a2", None, "target.pdf", page) for page in (1, 2, 3)] == [
        b"%PDF-s1", b"%PDF-s2", b"%PDF-s3",
    ]
    assert chunks.read_page(manager, "a2", None, "target.pdf", 4) is None
    assert not any(".staging." in name for name in _rabbit_hole_names(manager, "a2"))
    docs, images = chunks.read_chunks(manager, "a2", None, "target.pdf")
    assert docs[0].page_content == "old" and images[0]["image_bytes"] == b"oldimg"

    def call_index(op, path):
        return manager.calls.index((op, path))

    read1 = call_index("read", f"a1/c1/.rabbithole/{source_sha}.page1.pdf")
    stage1 = call_index("write", f"a2/.rabbithole/{target_sha}.staging.page1.pdf")
    read2 = call_index("read", f"a1/c1/.rabbithole/{source_sha}.page2.pdf")
    stage2 = call_index("write", f"a2/.rabbithole/{target_sha}.staging.page2.pdf")
    read3 = call_index("read", f"a1/c1/.rabbithole/{source_sha}.page3.pdf")
    stage3 = call_index("write", f"a2/.rabbithole/{target_sha}.staging.page3.pdf")
    assert read1 < stage1 < read2 < stage2 < read3 < stage3


def test_copy_page_artifacts_refuses_missing_sidecar_or_page_and_keeps_target(files):
    _commit_artifacts(files, "a2", None, "target.pdf", [(1, b"%PDF-old1")])
    source_sha = chunks.source_id("source.pdf")

    with pytest.raises(FileNotFoundError, match="No page artifacts"):
        chunks.copy_page_artifacts(files, "a1", None, "source.pdf", files, "a2", None, "target.pdf")

    files.write_file(b"%PDF-s1", f".rabbithole/{source_sha}.page1.pdf", "a1")
    files.write_file(b'{"count": 2}', f".rabbithole/{source_sha}.pages.json", "a1")
    with pytest.raises(FileNotFoundError, match="Page 2"):
        chunks.copy_page_artifacts(files, "a1", None, "source.pdf", files, "a2", None, "target.pdf")

    assert chunks.read_page_count(files, "a2", None, "target.pdf") == 1
    assert chunks.read_page(files, "a2", None, "target.pdf", 1) == b"%PDF-old1"
    assert not any(".staging." in name for name in _rabbit_hole_names(files, "a2"))
    files.remove_file(f"a1/.rabbithole/{source_sha}.pages.json")
    with pytest.raises(FileNotFoundError, match="No page artifacts"):
        chunks.copy_page_artifacts(files, "a1", None, "source.pdf", files, "a2", None, "target.pdf")
    assert not any(".staging." in name for name in _rabbit_hole_names(files, "a2"))


def test_staged_transaction_abort_preserves_old_artifacts(files):
    _commit_artifacts(
        files, "a1", None, "doc.pdf", [(1, b"%PDF-old")],
        images=[b"old-img"], docs=[Document(page_content="old")],
    )
    sha = chunks.source_id("doc.pdf")
    old_names = _rabbit_hole_names(files)

    tx = chunks.ArtifactTransaction(files, "a1", None, "doc.pdf")
    tx.write_page(1, b"%PDF-new1")
    tx.write_page(2, b"%PDF-new2")
    tx.write_chunks([Document(page_content="new")], [{"image_bytes": b"new-img"}])
    assert set(_rabbit_hole_names(files)) - set(old_names) == {
        f"{sha}.staging.page1.pdf", f"{sha}.staging.page2.pdf", f"{sha}.staging.img0", f"{sha}.staging.json",
    }
    assert chunks.read_page(files, "a1", None, "doc.pdf", 1) == b"%PDF-old"

    tx.abort()

    assert _rabbit_hole_names(files) == old_names
    assert chunks.read_page_count(files, "a1", None, "doc.pdf") == 1
    assert chunks.read_page(files, "a1", None, "doc.pdf", 1) == b"%PDF-old"
    assert chunks.read_page(files, "a1", None, "doc.pdf", 2) is None
    docs, images = chunks.read_chunks(files, "a1", None, "doc.pdf")
    assert docs[0].page_content == "old" and images[0]["image_bytes"] == b"old-img"


def test_staged_transaction_commits_on_success_and_aborts_on_exception(files):
    with pytest.raises(RuntimeError):
        with chunks.ArtifactTransaction(files, "a1", None, "doc.pdf") as tx:
            tx.write_page(1, b"%PDF-aborted")
            tx.write_chunks([Document(page_content="aborted")], [{"image_bytes": b"aborted-img"}])
            assert chunks.read_page_count(files, "a1", None, "doc.pdf") is None
            raise RuntimeError("split failed")

    assert _rabbit_hole_names(files) == []
    assert chunks.read_page_count(files, "a1", None, "doc.pdf") is None

    with chunks.ArtifactTransaction(files, "a1", None, "doc.pdf") as tx:
        tx.write_page(1, b"%PDF-committed")
        tx.write_chunks([Document(page_content="committed")], [{"image_bytes": b"committed-img"}])

    assert chunks.read_page_count(files, "a1", None, "doc.pdf") == 1
    assert chunks.read_page(files, "a1", None, "doc.pdf", 1) == b"%PDF-committed"
    docs, images = chunks.read_chunks(files, "a1", None, "doc.pdf")
    assert docs[0].page_content == "committed" and images[0]["image_bytes"] == b"committed-img"


def test_staged_transaction_commit_replaces_old_and_removes_stale_pages_and_images(files):
    _commit_artifacts(files, "a1", None, "doc.pdf", [(1, b"old1"), (2, b"old2")], images=[b"oi0", b"oi1"])
    sha = chunks.source_id("doc.pdf")

    with chunks.ArtifactTransaction(files, "a1", None, "doc.pdf") as tx:
        tx.write_page(1, b"new1")
        tx.write_chunks([Document(page_content="new")], [{"image_bytes": b"ni0"}])

    assert _rabbit_hole_names(files) == sorted([
        f"{sha}.json", f"{sha}.img0", f"{sha}.page1.pdf", f"{sha}.pages.json",
    ])
    assert chunks.read_page_count(files, "a1", None, "doc.pdf") == 1
    assert chunks.read_page(files, "a1", None, "doc.pdf", 1) == b"new1"
    assert chunks.read_page(files, "a1", None, "doc.pdf", 2) is None
    docs, images = chunks.read_chunks(files, "a1", None, "doc.pdf")
    assert docs[0].page_content == "new" and [i["image_bytes"] for i in images] == [b"ni0"]
    assert chunks._stored(files, "a1", "doc.pdf") == [f"a1/.rabbithole/{sha}.img0"]


def test_staged_transaction_write_failure_cleans_staging_and_preserves_old_artifacts(files):
    files = FailingWriteFileManager()
    _commit_artifacts(
        files, "a1", None, "doc.pdf", [(1, b"%PDF-old")],
        images=[b"old-img"], docs=[Document(page_content="old")],
    )
    sha = chunks.source_id("doc.pdf")
    old_names = _rabbit_hole_names(files)
    files.fail_remote = f".rabbithole/{sha}.staging.page2.pdf"

    tx = chunks.ArtifactTransaction(files, "a1", None, "doc.pdf")
    tx.write_page(1, b"%PDF-new1")
    with pytest.raises(IOError):
        tx.write_page(2, b"%PDF-new2")

    assert _rabbit_hole_names(files) == old_names
    assert chunks.read_page_count(files, "a1", None, "doc.pdf") == 1
    assert chunks.read_page(files, "a1", None, "doc.pdf", 1) == b"%PDF-old"
    docs, images = chunks.read_chunks(files, "a1", None, "doc.pdf")
    assert docs[0].page_content == "old" and images[0]["image_bytes"] == b"old-img"


def test_staged_transaction_write_failure_with_dummy_file_manager_fails_loudly():
    tx = chunks.ArtifactTransaction(DummyFileManagerFailing(), "a1", None, "doc.pdf")
    with pytest.raises(IOError):
        tx.write_page(1, b"%PDF")
    tx = chunks.ArtifactTransaction(DummyFileManagerFailing(), "a1", None, "doc.pdf")
    with pytest.raises(IOError):
        tx.write_chunks([], [])


def test_staged_transaction_commit_failure_rolls_back_old_artifacts(files):
    files = FailingWriteFileManager()
    _commit_artifacts(
        files, "a1", None, "doc.pdf", [(1, b"%PDF-old")],
        images=[b"old-img"], docs=[Document(page_content="old")],
    )
    sha = chunks.source_id("doc.pdf")
    old_names = _rabbit_hole_names(files)
    files.fail_remote = f".rabbithole/{sha}.page2.pdf"

    tx = chunks.ArtifactTransaction(files, "a1", None, "doc.pdf")
    tx.write_page(1, b"%PDF-new1")
    tx.write_page(2, b"%PDF-new2")
    tx.write_chunks([Document(page_content="new")], [{"image_bytes": b"new-img"}])
    with pytest.raises(IOError):
        tx.commit()

    assert _rabbit_hole_names(files) == old_names
    assert chunks.read_page_count(files, "a1", None, "doc.pdf") == 1
    assert chunks.read_page(files, "a1", None, "doc.pdf", 1) == b"%PDF-old"
    assert chunks.read_page(files, "a1", None, "doc.pdf", 2) is None
    docs, images = chunks.read_chunks(files, "a1", None, "doc.pdf")
    assert docs[0].page_content == "old" and images[0]["image_bytes"] == b"old-img"


def test_clean_stale_staging_recovers_and_preserves_final_artifacts(files):
    _commit_artifacts(files, "a1", None, "doc.pdf", [(1, b"%PDF-old")], images=[b"old-img"])
    sha = chunks.source_id("doc.pdf")
    other_sha = chunks.source_id("other.pdf")
    final_names = _rabbit_hole_names(files)
    stale_doc = [
        f"{sha}.staging.page1.pdf", f"{sha}.staging.pages.json", f"{sha}.staging.img0",
        f"{sha}.staging.json", f"{sha}.staging.bak.page1.pdf",
    ]
    for name in stale_doc:
        files.write_file(b"stale", f".rabbithole/{name}", "a1")
    files.write_file(b"stale", f".rabbithole/{other_sha}.staging.page1.pdf", "a1")

    removed = chunks.clean_stale_staging(files, "a1", None, "doc.pdf")

    assert sorted(os.path.basename(path) for path in removed) == sorted(stale_doc)
    assert set(_rabbit_hole_names(files)) - {f"{other_sha}.staging.page1.pdf"} == set(final_names)
    assert chunks.read_page_count(files, "a1", None, "doc.pdf") == 1
    assert chunks.read_page(files, "a1", None, "doc.pdf", 1) == b"%PDF-old"

    removed_all = chunks.clean_stale_staging(files, "a1", None)
    assert [os.path.basename(path) for path in removed_all] == [f"{other_sha}.staging.page1.pdf"]
    assert _rabbit_hole_names(files) == final_names

    files.write_file(b"stale", f".rabbithole/{sha}.staging.page2.pdf", "a1")
    tx = chunks.ArtifactTransaction(files, "a1", None, "doc.pdf")
    assert _rabbit_hole_names(files) == final_names
    tx.abort()


class _NoopHookManager:
    async def execute_hook(self, name, value, *args, caller=None):
        return value


async def _prepared_metadata(metadata, custom=None):
    rabbit_hole = RabbitHole()
    rabbit_hole.cat = SimpleNamespace(plugin_manager=_NoopHookManager())
    rabbit_hole.stray = None
    docs = [Document(page_content="text", metadata=dict(metadata))]
    result = await rabbit_hole._prepare_documents(docs, "doc.pdf", "hash-1", custom or {}, None)
    prepared = dict(result[0].metadata)
    prepared.pop("when")
    return prepared


async def test_prepare_documents_normalizes_page_metadata():
    base = {"source": "doc.pdf", "hash": "hash-1"}
    custom = {"author": "alice"}

    # 0-based page -> 1-based range
    assert await _prepared_metadata({"page": 0}, custom) == {
        **base, **custom, "page": 0, "page_start": 1, "page_end": 1,
    }
    # 1-based page_number -> range
    assert await _prepared_metadata({"page_number": 3}, custom) == {
        **base, **custom, "page_number": 3, "page_start": 3, "page_end": 3,
    }
    # valid range is kept
    assert await _prepared_metadata({"page_start": 2, "page_end": 5}, custom) == {
        **base, **custom, "page_start": 2, "page_end": 5,
    }
    # invalid range is removed, then derived from 0-based page (2 -> 3)
    assert await _prepared_metadata({"page_start": 5, "page_end": 2, "page": 2}) == {
        **base, "page": 2, "page_start": 3, "page_end": 3,
    }
    # invalid range without a page: removed, nothing invented
    assert await _prepared_metadata({"page_start": 0, "page_end": 0}) == base
    # no page info: no range, custom metadata preserved
    assert await _prepared_metadata({"topic": "math"}, custom) == {
        **base, **custom, "topic": "math",
    }
