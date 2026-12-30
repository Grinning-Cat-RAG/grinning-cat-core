"""The files the RabbitHole keeps for a source next to the uploaded files, under a ``.rabbithole`` folder.

For the source ``name`` of an agent (``<agent>/``) or of a chat (``<agent>/<chat_id>/``), named by ``sha256(name)``:

- ``<sha>.json``: the chunks produced by the ``parsing_chunking`` phase (documents with their metadata, after the
  ``before_rabbithole_stores_documents`` hook) and the images extracted by the parser: the ``embedding`` phase computes
  the vectors from them, so a change of embedder does not parse the sources again;
- ``<sha>.img<n>``: the bytes of the n-th extracted image;
- ``<sha>.page<n>.pdf``: the one-page PDF artifact of the n-th page (1-based), so a cited page is served without
  parsing or rendering the source PDF at request time;
- ``<sha>.pages.json``: the page sidecar, ``{"count": <number of pages>}``;
- ``<sha>.source``: the bytes of a source not kept among the uploaded files (a URL, or a file whose storing among them
  did not land), so that it can be processed again without downloading it. A file ingested without storing it is not
  kept at all: a later run needing its bytes fails.

``ArtifactTransaction`` stages page PDFs, the sidecar, images and chunks JSON under deterministic ``<sha>.staging.*``
names and swaps them in only after success (restoring the old artifacts on failure); ``clean_stale_staging`` removes
staging files left by a crashed run.

The folder lives inside the folder of the agent or of the chat, so removing them removes it too; the file listings
skip it.
"""
import json
import os
import re
from typing import Dict, List, Tuple

from langchain_core.documents import Document

from cat.db.cruds.ingestions import source_id
from cat.utils import is_url

FOLDER = ".rabbithole"
_PAGES_SUFFIX = ".pages.json"
_STAGING = ".staging"
_STAGING_NAME = re.compile(r"^[0-9a-f]{64}\.staging\.")


def owner_folder(agent_id: str, chat_id: str | None) -> str:
    """The folder of the uploaded files of the agent (``chat_id=None``) or of a chat."""
    return agent_id if chat_id is None else os.path.join(agent_id, chat_id)


def _is_json(value) -> bool:
    try:
        json.dumps(value)
        return True
    except (TypeError, ValueError):
        return False


def _name(source: str, suffix: str) -> str:
    return os.path.join(FOLDER, f"{source_id(source)}{suffix}")


def _final_filename(source: str, suffix: str) -> str:
    """The basename inside ``.rabbithole`` of a final artifact."""
    return f"{source_id(source)}{suffix}"


def _staging_filename(source: str, suffix: str) -> str:
    """The deterministic basename inside ``.rabbithole`` of an artifact being staged."""
    return f"{source_id(source)}{_STAGING}{suffix}"


def _backup_filename(source: str, final_name: str) -> str:
    """The staging basename used to keep an old artifact until a swap commits."""
    sha = source_id(source)
    return f"{sha}{_STAGING}.bak{final_name[len(sha):]}"


def _page_suffix(page: int) -> str:
    return f".page{page}.pdf"


def _image_suffix(index: int) -> str:
    return f".img{index}"


def page_artifact_name(source: str, page: int) -> str:
    """The path (inside the owner folder) of the one-page PDF artifact of a 1-based ``page``."""
    if not isinstance(page, int) or isinstance(page, bool) or page < 1:
        raise ValueError("Page numbers are 1-based positive integers")
    return _name(source, _page_suffix(page))


def pages_metadata_name(source: str) -> str:
    """The path (inside the owner folder) of the page count sidecar."""
    return _name(source, _PAGES_SUFFIX)


def _image_entries(images: List[Dict]) -> List[Dict]:
    return [
        {k: v for k, v in image.items() if k not in ("image_bytes", "image_base64") and _is_json(v)}
        for image in images
    ]


def image_entries(images: List[Dict]) -> List[Dict]:
    """The image entries without their bytes/base64 payloads (metadata only, JSON-serializable values)."""
    return _image_entries(images)


def _chunks_payload(docs: List[Document], images: List[Dict]) -> str:
    return json.dumps(
        {"docs": [doc.model_dump(mode="json") for doc in docs], "images": _image_entries(images)},
        ensure_ascii=False, default=str,
    )


def write_chunks(file_manager, agent_id: str, chat_id: str | None, source: str, docs: List[Document], images: List[Dict]):
    """Store the chunks and the extracted images of a source (each image dict carries ``image_bytes``)."""
    folder = owner_folder(agent_id, chat_id)
    for index, image in enumerate(images):
        if not file_manager.write_file(image["image_bytes"], _name(source, _image_suffix(index)), folder):
            raise IOError(f"Cannot store the image {index} of {source}")
    if not file_manager.write_file(_chunks_payload(docs, images), _name(source, ".json"), folder):
        raise IOError(f"Cannot store the chunks of {source}")


def read_chunks_payload(
    file_manager, agent_id: str, chat_id: str | None, source: str,
) -> Tuple[List[Document], List[Dict]]:
    """The stored chunks and image entries (without image bytes) of a source; ``FileNotFoundError`` when none."""
    folder = owner_folder(agent_id, chat_id)
    raw = file_manager.read_file(_name(source, ".json"), folder)
    if raw is None:
        raise FileNotFoundError(f"No chunks stored for {source}")
    payload = json.loads(raw)
    del raw
    return [Document(**doc) for doc in payload["docs"]], list(payload.get("images", []))


def read_image_bytes(
    file_manager, agent_id: str, chat_id: str | None, source: str, index: int,
) -> bytes | None:
    """The stored bytes of the 0-based extracted image ``index`` of a source, or None when missing or invalid.

    Reference-based entry points (embedding, image-point building and embedding dedup copy) read one image at a time
    with this helper instead of loading every image through ``read_chunks``."""
    if not isinstance(index, int) or isinstance(index, bool) or index < 0:
        return None
    folder = owner_folder(agent_id, chat_id)
    return file_manager.read_file(_name(source, _image_suffix(index)), folder)


def read_chunks(file_manager, agent_id: str, chat_id: str | None, source: str) -> Tuple[List[Document], List[Dict]]:
    """The chunks and the images stored for a source; ``FileNotFoundError`` when there are none."""
    import base64

    folder = owner_folder(agent_id, chat_id)
    raw = file_manager.read_file(_name(source, ".json"), folder)
    if raw is None:
        raise FileNotFoundError(f"No chunks stored for {source}")
    payload = json.loads(raw)
    images = []
    for index, entry in enumerate(payload.get("images", [])):
        data = file_manager.read_file(_name(source, _image_suffix(index)), folder)
        if data is None:
            raise FileNotFoundError(f"The image {index} of {source} is missing")
        images.append({**entry, "image_bytes": data, "image_base64": base64.b64encode(data).decode()})
    return [Document(**doc) for doc in payload["docs"]], images


def _list_names(file_manager, folder: str) -> List[str]:
    root = os.path.join(file_manager._root_dir, folder, FOLDER)
    return [file.name for file in file_manager._list_files(root)]


def _artifact_remote(name: str) -> str:
    return os.path.join(FOLDER, name)


def _artifact_path(folder: str, name: str) -> str:
    return os.path.join(folder, FOLDER, name)


def _read_artifact(file_manager, folder: str, name: str) -> bytes | None:
    return file_manager.read_file(_artifact_remote(name), folder)


def _write_artifact(file_manager, folder: str, name: str, data: bytes | str) -> bool:
    return file_manager.write_file(data, _artifact_remote(name), folder)


def _remove_artifact(file_manager, folder: str, name: str) -> bool:
    return file_manager.remove_file(_artifact_path(folder, name))


def _page_files(file_manager, folder: str, source: str) -> List[Tuple[int, str]]:
    """The stored page PDFs of a source as ``(page_number, basename)`` sorted by page number."""
    prefix = f"{source_id(source)}.page"
    suffix = ".pdf"
    files = []
    for name in _list_names(file_manager, folder):
        if name.startswith(prefix) and name.endswith(suffix):
            number = name[len(prefix):-len(suffix)]
            if number.isdigit() and str(int(number)) == number and int(number) >= 1:
                files.append((int(number), name))
    return sorted(files)


def _stored_image_files(file_manager, folder: str, source: str) -> List[Tuple[int, str]]:
    """The stored image files of a source as ``(image_index, basename)`` sorted by index."""
    prefix = f"{source_id(source)}.img"
    files = []
    for name in _list_names(file_manager, folder):
        if name.startswith(prefix) and name[len(prefix):].isdigit():
            files.append((int(name[len(prefix):]), name))
    return sorted(files)


def list_page_artifacts(file_manager, agent_id: str, chat_id: str | None, source: str) -> List[str]:
    """The stored page PDF paths of a source, sorted by 1-based page number."""
    folder = owner_folder(agent_id, chat_id)
    return [os.path.join(folder, FOLDER, name) for _, name in _page_files(file_manager, folder, source)]


def read_page_count(file_manager, agent_id: str, chat_id: str | None, source: str) -> int | None:
    """The stored page count of a source, or None when the sidecar is missing or corrupt."""
    folder = owner_folder(agent_id, chat_id)
    raw = file_manager.read_file(_name(source, _PAGES_SUFFIX), folder)
    if raw is None:
        return None
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    count = payload.get("count")
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        return None
    return count


def read_page(file_manager, agent_id: str, chat_id: str | None, source: str, page: int) -> bytes | None:
    """The stored PDF bytes of a 1-based page, or None when the page is missing or invalid."""
    if not isinstance(page, int) or isinstance(page, bool) or page < 1:
        return None
    folder = owner_folder(agent_id, chat_id)
    return file_manager.read_file(_name(source, _page_suffix(page)), folder)


def delete_page_artifacts(file_manager, agent_id: str, chat_id: str | None, source: str):
    """Remove the stored page PDFs and the page count sidecar of a source (idempotent)."""
    folder = owner_folder(agent_id, chat_id)
    for path in list_page_artifacts(file_manager, agent_id, chat_id, source):
        file_manager.remove_file(path)
    file_manager.remove_file(os.path.join(folder, FOLDER, _final_filename(source, _PAGES_SUFFIX)))


def clean_stale_staging(file_manager, agent_id: str, chat_id: str | None, source: str | None = None) -> List[str]:
    """Remove staging files left under ``.rabbithole`` by a failed or crashed transaction.

    With ``source`` only that source's staging files are removed; without it every source's staging file is removed.
    Final artifacts are never touched. Returns the removed paths (relative to the agent root)."""
    folder = owner_folder(agent_id, chat_id)
    prefix = f"{source_id(source)}{_STAGING}." if source is not None else None
    removed = []
    for name in _list_names(file_manager, folder):
        matches = name.startswith(prefix) if prefix is not None else bool(_STAGING_NAME.match(name))
        if matches:
            path = os.path.join(folder, FOLDER, name)
            if file_manager.remove_file(path):
                removed.append(path)
    return removed


def _swap_names(file_manager, folder: str, source: str, files: List[Tuple[str, str]], removals: List[str]) -> None:
    """Swap staged files into final names, restoring old artifacts on failure.

    ``files`` holds ``(staged_basename, final_basename)`` pairs inside ``.rabbithole``; ``removals`` are old final
    basenames to delete. Old files are backed up under staging names first and restored if any write or removal fails.
    """
    backups: Dict[str, str] = {}
    affected = list(dict.fromkeys([final for _, final in files] + list(removals)))

    def discard(names: Dict[str, str]):
        for backup_name in names.values():
            _remove_artifact(file_manager, folder, backup_name)

    def rollback():
        for old_name, backup_name in backups.items():
            data = _read_artifact(file_manager, folder, backup_name)
            if data is not None:
                _write_artifact(file_manager, folder, old_name, data)
        for _, final_name in files:
            if final_name not in backups:
                _remove_artifact(file_manager, folder, final_name)
        discard(backups)

    for old_name in affected:
        data = _read_artifact(file_manager, folder, old_name)
        if data is None:
            continue
        backup_name = _backup_filename(source, old_name)
        if not _write_artifact(file_manager, folder, backup_name, data):
            discard(backups)
            raise IOError(f"Cannot stage the old file {old_name} of {source}")
        backups[old_name] = backup_name

    for staged_name, final_name in files:
        data = _read_artifact(file_manager, folder, staged_name)
        if data is None:
            rollback()
            raise IOError(f"The staged file {staged_name} of {source} is missing")
        if not _write_artifact(file_manager, folder, final_name, data):
            rollback()
            raise IOError(f"Cannot store {final_name} of {source}")

    for old_name in removals:
        if old_name in backups and not _remove_artifact(file_manager, folder, old_name):
            rollback()
            raise IOError(f"Cannot remove the old file {old_name} of {source}")

    discard(backups)


def copy_page_artifacts(
    source_file_manager,
    source_agent_id: str,
    source_chat_id: str | None,
    source_name: str,
    target_file_manager,
    target_agent_id: str,
    target_chat_id: str | None,
    target_name: str,
) -> int:
    """Stream-copy the page PDFs and sidecar of a source to another source, one page at a time.

    Raises ``FileNotFoundError`` when the donor sidecar is missing/corrupt or a page is missing, keeping the target's
    old artifacts intact. Returns the copied page count."""
    source_folder = owner_folder(source_agent_id, source_chat_id)
    target_folder = owner_folder(target_agent_id, target_chat_id)
    count = read_page_count(source_file_manager, source_agent_id, source_chat_id, source_name)
    if count is None:
        raise FileNotFoundError(f"No page artifacts stored for {source_name}")
    clean_stale_staging(target_file_manager, target_agent_id, target_chat_id, target_name)
    try:
        files = []
        for page in range(1, count + 1):
            data = source_file_manager.read_file(_name(source_name, _page_suffix(page)), source_folder)
            if data is None:
                raise FileNotFoundError(f"Page {page} of {source_name} is missing")
            staged_name = _staging_filename(target_name, _page_suffix(page))
            if not _write_artifact(target_file_manager, target_folder, staged_name, data):
                raise IOError(f"Cannot stage the page {page} of {target_name}")
            files.append((staged_name, _final_filename(target_name, _page_suffix(page))))
            data = None
        sidecar_staged = _staging_filename(target_name, _PAGES_SUFFIX)
        if not _write_artifact(
            target_file_manager, target_folder, sidecar_staged, json.dumps({"count": count}),
        ):
            raise IOError(f"Cannot stage the page count of {target_name}")
        files.append((sidecar_staged, _final_filename(target_name, _PAGES_SUFFIX)))
        new_finals = {final_name for _, final_name in files}
        old_pages = {name for _, name in _page_files(target_file_manager, target_folder, target_name)}
        _swap_names(target_file_manager, target_folder, target_name, files, sorted(old_pages - new_finals))
        clean_stale_staging(target_file_manager, target_agent_id, target_chat_id, target_name)
    except Exception:
        clean_stale_staging(target_file_manager, target_agent_id, target_chat_id, target_name)
        raise
    return count


def copy_pages_into_transaction(
    source_file_manager,
    source_agent_id: str,
    source_chat_id: str | None,
    source_name: str,
    transaction: "ArtifactTransaction",
) -> int:
    """Stream-copy the page PDFs of a source into a target transaction, one page at a time.

    Raises ``FileNotFoundError`` when the donor sidecar is missing/corrupt or a page is missing."""
    source_folder = owner_folder(source_agent_id, source_chat_id)
    count = read_page_count(source_file_manager, source_agent_id, source_chat_id, source_name)
    if count is None:
        raise FileNotFoundError(f"No page artifacts stored for {source_name}")
    for page in range(1, count + 1):
        data = source_file_manager.read_file(_name(source_name, _page_suffix(page)), source_folder)
        if data is None:
            raise FileNotFoundError(f"Page {page} of {source_name} is missing")
        transaction.write_page(page, data)
        data = None
    return count


def copy_images_into_transaction(
    source_file_manager,
    source_agent_id: str,
    source_chat_id: str | None,
    source_name: str,
    image_entries: List[Dict],
    transaction: "ArtifactTransaction",
) -> List[Dict]:
    """Stream-copy the stored images of a source into a target transaction, one image at a time.

    ``image_entries`` are the stored image entries (without bytes); they are returned unchanged.
    Raises ``FileNotFoundError`` when a referenced image file is missing."""
    source_folder = owner_folder(source_agent_id, source_chat_id)
    for index in range(len(image_entries)):
        data = source_file_manager.read_file(_name(source_name, _image_suffix(index)), source_folder)
        if data is None:
            raise FileNotFoundError(f"The image {index} of {source_name} is missing")
        transaction.write_image(index, data)
        data = None
    return image_entries


class ArtifactTransaction:
    """Stage page PDFs, the page sidecar, images and chunks JSON, then swap them in only after success.

    Every write goes to a deterministic ``<sha>.staging.*`` name under ``.rabbithole``; the final artifacts are never
    touched until ``commit()``. ``abort()`` (or a write failure) removes the staging files and leaves the old artifacts
    intact. Used as a context manager it commits on success and aborts on an exception. Creating a transaction first
    cleans stale staging files of the same source left by a crashed run.

    With ``page_artifacts=False`` (non-PDF sources) no page sidecar is written and old page artifacts are removed on
    commit; with ``page_artifacts=True`` (the default) the sidecar is always written, including ``{"count": 0}`` for a
    zero-page PDF.
    """

    def __init__(
        self, file_manager, agent_id: str, chat_id: str | None, source: str, *, page_artifacts: bool = True,
        on_progress=None,
    ):
        self._file_manager = file_manager
        self._agent_id = agent_id
        self._chat_id = chat_id
        self._source = source
        self._folder = owner_folder(agent_id, chat_id)
        self._page_artifacts = page_artifacts
        self.on_progress = on_progress
        self._state = "open"
        self._pages: set[int] = set()
        self._images: set[int] = set()
        self._chunks_staged = False
        clean_stale_staging(file_manager, agent_id, chat_id, source)

    def __enter__(self) -> "ArtifactTransaction":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is not None:
            self.abort()
            return False
        self.commit()
        return False

    def _require_open(self):
        if self._state != "open":
            raise RuntimeError(f"The artifact transaction for {self._source} is {self._state}")

    def _stage_write(self, name: str, data: bytes | str, label: str) -> None:
        try:
            written = _write_artifact(self._file_manager, self._folder, name, data)
        except Exception:
            self.abort()
            raise
        if not written:
            self.abort()
            raise IOError(f"Cannot stage the {label} of {self._source}")

    def write_page(self, page: int, data: bytes) -> None:
        """Stage the PDF bytes of a 1-based page."""
        self._require_open()
        if not self._page_artifacts:
            raise RuntimeError(f"Page artifacts are disabled for the transaction of {self._source}")
        if not isinstance(page, int) or isinstance(page, bool) or page < 1:
            raise ValueError("Page numbers are 1-based positive integers")
        self._stage_write(_staging_filename(self._source, _page_suffix(page)), data, f"page {page}")
        self._pages.add(page)

    def write_image(self, index: int, data: bytes) -> None:
        """Stage the bytes of the 0-based extracted image ``index``."""
        self._require_open()
        if not isinstance(index, int) or isinstance(index, bool) or index < 0:
            raise ValueError("Image indexes are non-negative integers")
        self._stage_write(_staging_filename(self._source, _image_suffix(index)), data, f"image {index}")
        self._images.add(index)

    def write_chunks(self, docs: List[Document], images: List[Dict]) -> None:
        """Stage the chunks JSON and the images (entries carry ``image_bytes``, or were staged via ``write_image``)."""
        self._require_open()
        wanted = set(range(len(images)))
        for index in sorted(self._images - wanted):
            _remove_artifact(
                self._file_manager, self._folder, _staging_filename(self._source, _image_suffix(index)),
            )
        self._images &= wanted
        for index, image in enumerate(images):
            if "image_bytes" in image:
                self.write_image(index, image["image_bytes"])
            elif index not in self._images:
                self.abort()
                raise ValueError(f"The image {index} of {self._source} has no bytes to stage")
        self._stage_write(_staging_filename(self._source, ".json"), _chunks_payload(docs, images), "chunks")
        self._chunks_staged = True

    def commit(self) -> None:
        """Swap the staged page PDFs, sidecar, images and chunks JSON in, restoring old artifacts on failure."""
        if self._state == "committed":
            return
        if self._state == "aborted":
            raise RuntimeError(f"The artifact transaction for {self._source} was aborted")
        try:
            if not self._chunks_staged:
                raise RuntimeError(f"No chunks staged for {self._source}")
            pages = sorted(self._pages)
            if pages != list(range(1, len(pages) + 1)):
                raise ValueError(f"The staged pages of {self._source} are not contiguous from 1")
            images = sorted(self._images)
            if images != list(range(len(images))):
                raise ValueError(f"The staged images of {self._source} are not contiguous from 0")
            staged_chunks = _staging_filename(self._source, ".json")
            if _read_artifact(self._file_manager, self._folder, staged_chunks) is None:
                # A file manager that keeps no files (e.g. DummyFileManager) accepts writes but stores nothing:
                # there is nothing to swap, and the embedding reads the chunks from memory.
                self._state = "committed"
                return
            files = []
            if self._page_artifacts:
                sidecar_staged = _staging_filename(self._source, _PAGES_SUFFIX)
                if not _write_artifact(
                    self._file_manager, self._folder, sidecar_staged, json.dumps({"count": len(pages)}),
                ):
                    raise IOError(f"Cannot stage the page count of {self._source}")
                files += [
                    (
                        _staging_filename(self._source, _page_suffix(page)),
                        _final_filename(self._source, _page_suffix(page)),
                    )
                    for page in pages
                ]
                files.append((sidecar_staged, _final_filename(self._source, _PAGES_SUFFIX)))
            files += [
                (
                    _staging_filename(self._source, _image_suffix(index)),
                    _final_filename(self._source, _image_suffix(index)),
                )
                for index in images
            ]
            files.append((_staging_filename(self._source, ".json"), _final_filename(self._source, ".json")))
            new_finals = {final_name for _, final_name in files}
            old_pages = {name for _, name in _page_files(self._file_manager, self._folder, self._source)}
            old_images = {name for _, name in _stored_image_files(self._file_manager, self._folder, self._source)}
            old_sidecar = (
                set() if self._page_artifacts else {_final_filename(self._source, _PAGES_SUFFIX)}
            )
            removals = sorted((old_pages | old_images | old_sidecar) - new_finals)
            _swap_names(self._file_manager, self._folder, self._source, files, removals)
            clean_stale_staging(self._file_manager, self._agent_id, self._chat_id, self._source)
            self._state = "committed"
        except Exception:
            self.abort()
            raise

    def abort(self) -> None:
        """Remove the staging files of this transaction, leaving the final artifacts untouched (idempotent)."""
        if self._state == "committed":
            return
        try:
            clean_stale_staging(self._file_manager, self._agent_id, self._chat_id, self._source)
        except Exception:  # noqa: BLE001 - cleanup must not hide the original failure
            pass
        self._state = "aborted"


def write_source_bytes(file_manager, agent_id: str, chat_id: str | None, source: str, data: bytes):
    if not file_manager.write_file(data, _name(source, ".source"), owner_folder(agent_id, chat_id)):
        raise IOError(f"Cannot store the bytes of {source}")


def read_source_bytes(file_manager, agent_id: str, chat_id: str | None, source: str) -> bytes | None:
    """The bytes of the source: the uploaded file if stored, else the copy kept by the RabbitHole, else None."""
    folder = owner_folder(agent_id, chat_id)
    if not is_url(source):
        data = file_manager.read_file(source, folder)
        if data is not None:
            return data
    return file_manager.read_file(_name(source, ".source"), folder)


def source_bytes_kept(file_manager, agent_id: str, chat_id: str | None, source: str) -> bool:
    """Whether the bytes of the source are kept: the uploaded file if stored, else the copy kept by the RabbitHole.

    Checks existence only (no byte read): the same files ``read_source_bytes`` would read."""
    folder = owner_folder(agent_id, chat_id)
    if not is_url(source) and file_manager.file_exists(source, folder):
        return True
    return file_manager.file_exists(_name(source, ".source"), folder)


def delete_all(file_manager, agent_id: str, chat_id: str | None, source: str, keep_source: bool = False):
    """Remove the files the RabbitHole keeps for the source, but its bytes when ``keep_source`` (idempotent)."""
    folder = owner_folder(agent_id, chat_id)
    prefix = os.path.join(folder, FOLDER, source_id(source))
    for path in _stored(file_manager, folder, source):
        file_manager.remove_file(path)
    delete_page_artifacts(file_manager, agent_id, chat_id, source)
    clean_stale_staging(file_manager, agent_id, chat_id, source)
    file_manager.remove_file(f"{prefix}.json")
    if not keep_source:
        file_manager.remove_file(f"{prefix}.source")


def _stored(file_manager, folder: str, source: str) -> List[str]:
    """The image files stored for the source (``<sha>.img<n>``), from one listing of the folder of the kept files."""
    return [os.path.join(folder, FOLDER, name) for _, name in _stored_image_files(file_manager, folder, source)]
