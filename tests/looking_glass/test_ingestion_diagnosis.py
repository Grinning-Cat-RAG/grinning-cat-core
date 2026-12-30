"""The phase-diagnosis contract and the parsing/chunking diagnostics of the ingestion doctor.

Pure fakes only: no Redis, no network, no real file manager."""
import hashlib
import importlib
import json
import os
from contextlib import contextmanager
from types import SimpleNamespace

import pymupdf
import pytest

from cat.db.cruds import ingestions as crud_ingestions
from cat.rabbit_hole import chunks
from cat.rabbit_hole import core as rabbit_core
from cat.rabbit_hole import diagnosis as diagnosis_module
from cat.rabbit_hole.core import RabbitHole
from cat.rabbit_hole.diagnosis import DOCTOR_MAX_POINTS, Finding, PhaseDiagnosis
from cat.rabbit_hole.phases import (
    EmbeddingPhase,
    IngestionPhase,
    IngestionSource,
    ParsingChunkingPhase,
    PhaseResult,
    run_diagnosis_hook,
)
from cat.services.memory.models import Record

SOURCE = IngestionSource(agent_id="agent1", chat_id=None, name="doc.md")


@pytest.fixture(autouse=True)
def _fake_ingestion_row(monkeypatch):
    """Keep the parsing diagnostics off Redis: the row is absent unless a test provides one."""
    async def get_status(agent_id, chat_id, name):
        return None

    monkeypatch.setattr(crud_ingestions, "get_status", get_status)


class FakeFileManager:
    """An in-memory file manager with the subset of the interface the diagnosis reads."""

    def __init__(self):
        self._root_dir = "/fake-root"
        self.files = {}

    def _path(self, remote_filename, remote_root_dir=None):
        root = os.path.join(self._root_dir, remote_root_dir) if remote_root_dir else self._root_dir
        return os.path.join(root, remote_filename)

    def read_file(self, remote_filename, remote_root_dir=None):
        return self.files.get(self._path(remote_filename, remote_root_dir))

    def write_file(self, file_content, remote_filename, remote_root_dir=None):
        self.files[self._path(remote_filename, remote_root_dir)] = file_content
        return True

    def _list_files(self, remote_root_dir):
        return [
            SimpleNamespace(name=os.path.basename(path))
            for path in self.files
            if os.path.dirname(path) == remote_root_dir
        ]


class FakeEmbedder:
    def __init__(self, max_input_tokens=1000, size=1024, name="fake-embedder"):
        self.max_input_tokens = max_input_tokens
        self.size = size
        self.name = name

    def _estimate_tokens(self, text):
        return len(text.split())


class FakeLizard:
    def __init__(self, embedder):
        self._embedder = embedder

    async def embedder(self):
        return self._embedder


class FakePluginManager:
    def __init__(self, extra=None, error=None):
        self.extra = extra
        self.error = error
        self.calls = []

    async def execute_hook(self, name, *args, caller):
        self.calls.append((name, args, caller))
        if self.error is not None:
            raise self.error
        findings = args[0]
        return list(findings) + ([self.extra] if self.extra is not None else [])


class FakeVectorHandler:
    """The fallback vector store: only ``get_all_tenant_points``, recording every read."""

    def __init__(self, points=(), next_offset=None, error=None):
        self.points = list(points)
        self.next_offset = next_offset
        self.error = error
        self.calls = []

    async def get_all_tenant_points(self, collection_name, metadata=None, with_vectors=False, limit=None):
        self.calls.append({
            "collection_name": collection_name,
            "metadata": metadata,
            "with_vectors": with_vectors,
            "limit": limit,
        })
        if self.error is not None:
            raise self.error
        return list(self.points), self.next_offset


class FakeProviderHandler(FakeVectorHandler):
    """A vector store exposing the optional ``diagnose_source_points`` provider hook."""

    def __init__(self, findings=(), error=None):
        super().__init__()
        self.provider_findings = list(findings)
        self.provider_error = error
        self.provider_calls = []

    async def diagnose_source_points(self, collection_name, source, chat_id):
        self.provider_calls.append((collection_name, source, chat_id))
        if self.provider_error is not None:
            raise self.provider_error
        return list(self.provider_findings)


class FakeCat:
    def __init__(self, files, embedder=None, plugin_manager=None, vector_memory_handler=None):
        self.file_manager = files
        self.lizard = FakeLizard(embedder or FakeEmbedder())
        self.plugin_manager = plugin_manager or FakePluginManager()
        self.vector_memory_handler = vector_memory_handler or FakeVectorHandler()


def _metadata(data=b"source bytes", source_name="doc.md"):
    return {"source": source_name, "hash": hashlib.sha256(data).hexdigest()}


def _doc(text="hello world", metadata=None):
    return {"page_content": text, "metadata": metadata if metadata is not None else _metadata()}


def _store_chunks(files, source, docs, images=(), data=b"source bytes", store_source=True):
    folder = chunks.owner_folder(source.agent_id, source.chat_id)
    sha = chunks.source_id(source.name)
    if store_source:
        files.write_file(data, source.name, folder)
    payload = json.dumps({"docs": list(docs), "images": list(images)})
    files.write_file(payload, os.path.join(chunks.FOLDER, f"{sha}.json"), folder)


def _store_image(files, source, index, data=b"img"):
    folder = chunks.owner_folder(source.agent_id, source.chat_id)
    sha = chunks.source_id(source.name)
    files.write_file(data, os.path.join(chunks.FOLDER, f"{sha}.img{index}"), folder)


_CLEAN_TEXT_A = (
    "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike "
    "november oscar papa quebec romeo sierra tango uniform victor whiskey xray yankee zulu "
    "amber bronze copper diamond emerald feldspar garnet hematite ivory jade kyanite lapis "
    "marble nephrite onyx pearl quartz ruby sapphire topaz umber violet wulfenite xenotime "
    "yellow zircon"
)
_CLEAN_TEXT_B = (
    "acorn birch cedar dogwood elm fir ginkgo hazel ironwood juniper kauri larch maple "
    "nutmeg oak pine quince redwood spruce teak ulmus viburnum willow xylem yew zelkova "
    "aster bluebell crocus daffodil edelweiss foxglove geranium hyacinth iris jasmine "
    "lavender marigold narcissus orchid peony queen anne rose snowdrop tulip violet "
    "wisteria yarrow zinnia"
)


def _clean_fixture(embedder=None, plugin_manager=None):
    files = FakeFileManager()
    _store_chunks(
        files,
        SOURCE,
        [
            _doc(_CLEAN_TEXT_A),
            _doc(_CLEAN_TEXT_B),
        ],
        images=[{"image_mime_type": "image/png"}],
    )
    _store_image(files, SOURCE, 0)
    return FakeCat(files, embedder=embedder, plugin_manager=plugin_manager)


async def _diagnose(cat, source=SOURCE):
    return await ParsingChunkingPhase(RabbitHole()).diagnose(source, cat)


def _codes(diagnosis):
    return {finding.code for finding in diagnosis.findings}


def _finding(diagnosis, code):
    matches = [finding for finding in diagnosis.findings if finding.code == code]
    assert len(matches) == 1, f"expected one {code}, got {diagnosis.findings}"
    return matches[0]


# --- the phase-diagnosis contract -------------------------------------------------------------------------------

class _NoDiagnosisPhase(IngestionPhase):
    id = "custom_phase"

    async def process(self, source, cat):
        return PhaseResult(status="done")

    async def delete(self, source, cat):
        return None


async def test_default_diagnose_reports_not_covered():
    diagnosis = await _NoDiagnosisPhase().diagnose(SOURCE, None)

    assert diagnosis == PhaseDiagnosis(phase_id="custom_phase", status="not_covered")


async def test_run_diagnosis_hook_returns_the_carrier_plus_plugin_findings():
    extra = Finding(code="multimodal.image_points_missing", severity="warning", detail="missing image point")
    manager = FakePluginManager(extra=extra)
    cat = FakeCat(FakeFileManager(), plugin_manager=manager)
    original = Finding(code="parsing.no_documents", severity="error", detail="no documents")

    result = await run_diagnosis_hook(cat, "parsing_chunking", SOURCE, [original])

    assert result == [original, extra]
    assert manager.calls[0][0] == "rabbithole_diagnoses_ingestion"
    assert manager.calls[0][1][1:] == (SOURCE, "parsing_chunking")
    assert manager.calls[0][2] is cat


async def test_run_diagnosis_hook_reports_a_failing_hook_and_keeps_the_findings():
    manager = FakePluginManager(error=RuntimeError("hook exploded"))
    cat = FakeCat(FakeFileManager(), plugin_manager=manager)
    original = Finding(code="parsing.no_documents", severity="error", detail="no documents")

    result = await run_diagnosis_hook(cat, "parsing_chunking", SOURCE, [original])

    assert original in result
    failed = [finding for finding in result if finding.code == "diagnostic.hook_failed"]
    assert len(failed) == 1
    assert failed[0].severity == "error"
    assert "hook exploded" in failed[0].detail


class _ExplodingRabbitHole:
    async def diagnose_parsing_chunking(self, source, cat):
        raise RuntimeError("diagnosis exploded")


async def test_a_phase_that_raises_reports_failed():
    diagnosis = await ParsingChunkingPhase(_ExplodingRabbitHole()).diagnose(SOURCE, None)

    assert diagnosis.status == "failed"
    assert diagnosis.phase_id == "parsing_chunking"
    assert diagnosis.reason is not None and "diagnosis exploded" in diagnosis.reason


# --- parsing and chunking diagnostics ---------------------------------------------------------------------------

async def test_a_clean_source_is_ok():
    diagnosis = await _diagnose(_clean_fixture())

    assert diagnosis.findings == ()
    assert diagnosis.status == "ok"
    assert diagnosis.phase_id == "parsing_chunking"


async def test_missing_source_bytes_are_reported():
    files = FakeFileManager()
    _store_chunks(files, SOURCE, [_doc()], store_source=False)

    diagnosis = await _diagnose(FakeCat(files))

    assert diagnosis.status == "findings"
    assert _finding(diagnosis, "parsing.bytes_missing").severity == "error"


async def test_empty_source_bytes_are_reported():
    files = FakeFileManager()
    _store_chunks(files, SOURCE, [_doc(metadata=_metadata(b""))], data=b"")

    diagnosis = await _diagnose(FakeCat(files))

    assert diagnosis.status == "findings"
    assert _finding(diagnosis, "parsing.source_empty").severity == "error"


async def test_missing_chunks_file_is_reported():
    files = FakeFileManager()
    files.write_file(b"source bytes", SOURCE.name, chunks.owner_folder(SOURCE.agent_id, SOURCE.chat_id))

    diagnosis = await _diagnose(FakeCat(files))

    assert diagnosis.status == "findings"
    assert _finding(diagnosis, "parsing.chunks_missing").severity == "error"


async def test_no_documents_is_reported():
    files = FakeFileManager()
    _store_chunks(files, SOURCE, [])

    diagnosis = await _diagnose(FakeCat(files))

    assert diagnosis.status == "findings"
    assert _finding(diagnosis, "parsing.no_documents").severity == "error"


async def test_all_empty_chunks_are_an_error():
    files = FakeFileManager()
    _store_chunks(files, SOURCE, [_doc("   "), _doc("")])

    diagnosis = await _diagnose(FakeCat(files))

    finding = _finding(diagnosis, "parsing.empty_chunks")
    assert finding.severity == "error"
    assert (finding.count, finding.expected) == (2, 2)


async def test_some_empty_chunks_are_a_warning():
    files = FakeFileManager()
    _store_chunks(files, SOURCE, [_doc("   "), _doc("real text")])

    diagnosis = await _diagnose(FakeCat(files))

    finding = _finding(diagnosis, "parsing.empty_chunks")
    assert finding.severity == "warning"
    assert (finding.count, finding.expected) == (1, 2)


async def test_oversized_chunks_are_reported_against_the_embedder_budget():
    files = FakeFileManager()
    _store_chunks(files, SOURCE, [_doc("one two three four five six")])

    diagnosis = await _diagnose(FakeCat(files, embedder=FakeEmbedder(max_input_tokens=5)))

    finding = _finding(diagnosis, "parsing.chunk_oversized")
    assert finding.severity == "warning"
    assert (finding.count, finding.expected) == (1, 5)


async def test_missing_source_or_hash_metadata_is_reported():
    files = FakeFileManager()
    _store_chunks(files, SOURCE, [_doc(metadata={"source": SOURCE.name})])

    diagnosis = await _diagnose(FakeCat(files))

    finding = _finding(diagnosis, "parsing.metadata_missing")
    assert finding.severity == "error"
    assert (finding.count, finding.expected) == (1, 1)


async def test_image_count_mismatch_is_reported():
    files = FakeFileManager()
    _store_chunks(files, SOURCE, [_doc()], images=[{"image_mime_type": "image/png"}])
    _store_image(files, SOURCE, 0)
    _store_image(files, SOURCE, 1)

    diagnosis = await _diagnose(FakeCat(files))

    finding = _finding(diagnosis, "parsing.image_count_mismatch")
    assert finding.severity == "error"
    assert (finding.count, finding.expected) == (1, 2)
    assert "parsing.image_file_missing" not in _codes(diagnosis)


async def test_missing_image_file_is_reported():
    files = FakeFileManager()
    _store_chunks(files, SOURCE, [_doc()], images=[{"image_mime_type": "image/png"}])

    diagnosis = await _diagnose(FakeCat(files))

    finding = _finding(diagnosis, "parsing.image_file_missing")
    assert finding.severity == "error"
    assert (finding.count, finding.expected) == (1, 1)


async def test_image_payload_leak_in_metadata_is_reported():
    files = FakeFileManager()
    metadata = {**_metadata(), "nested": {"image_base64": "aGVsbG8="}}
    _store_chunks(files, SOURCE, [_doc(metadata=metadata)])

    diagnosis = await _diagnose(FakeCat(files))

    finding = _finding(diagnosis, "parsing.image_payload_leak")
    assert finding.severity == "error"
    assert finding.count == 1


async def test_hash_drift_is_reported():
    files = FakeFileManager()
    stale = {"source": SOURCE.name, "hash": hashlib.sha256(b"other bytes").hexdigest()}
    _store_chunks(files, SOURCE, [_doc(metadata=stale)], data=b"source bytes")

    diagnosis = await _diagnose(FakeCat(files))

    finding = _finding(diagnosis, "parsing.hash_drift")
    assert finding.severity == "warning"


# --- embedding diagnostics --------------------------------------------------------------------------------------

def _vector(size=1024, value=0.1):
    return [value] * size


def _point(point_id="p1", vector=None, text="hello world", metadata=None):
    meta = {"source": SOURCE.name} if metadata is None else metadata
    return Record(id=point_id, payload={"page_content": text, "metadata": meta}, vector=vector)


def _embedding_cat(points=(), docs=None, embedder=None, handler=None, plugin_manager=None):
    files = FakeFileManager()
    _store_chunks(files, SOURCE, docs if docs is not None else [_doc("first chunk"), _doc("second chunk")])
    if handler is None:
        handler = FakeVectorHandler(points=points)
    return FakeCat(files, embedder=embedder, plugin_manager=plugin_manager, vector_memory_handler=handler)


async def _diagnose_embedding(cat, monkeypatch, row=None, source=SOURCE):
    async def get_status(agent_id, chat_id, name):
        return row

    monkeypatch.setattr(crud_ingestions, "get_status", get_status)
    return await EmbeddingPhase(RabbitHole()).diagnose(source, cat)


async def test_a_clean_embedding_is_ok(monkeypatch):
    handler = FakeVectorHandler(points=[_point("p1", _vector(value=0.1)), _point("p2", _vector(value=0.2))])
    cat = _embedding_cat(handler=handler)

    diagnosis = await _diagnose_embedding(cat, monkeypatch, row={"embedder_name": "fake-embedder"})

    assert diagnosis.findings == ()
    assert diagnosis.status == "ok"
    assert diagnosis.phase_id == "embedding"


async def test_vector_dimension_mismatch_is_reported(monkeypatch):
    handler = FakeVectorHandler(points=[_point("p1", _vector(2367))])
    cat = _embedding_cat(docs=[_doc("first chunk")], handler=handler)

    diagnosis = await _diagnose_embedding(cat, monkeypatch)

    finding = _finding(diagnosis, "embedding.vector_dim_mismatch")
    assert finding.severity == "error"
    assert (finding.count, finding.expected) == (1, 1024)


async def test_missing_vectors_are_reported(monkeypatch):
    handler = FakeVectorHandler(points=[_point("p1", None), _point("p2", [])])
    cat = _embedding_cat(handler=handler)

    diagnosis = await _diagnose_embedding(cat, monkeypatch)

    finding = _finding(diagnosis, "embedding.vector_missing")
    assert finding.severity == "error"
    assert (finding.count, finding.expected) == (2, 2)


async def test_invalid_vectors_are_reported(monkeypatch):
    zero = [0.0] * 1024
    nan = [float("nan")] + [0.1] * 1023
    inf = [float("inf")] + [0.1] * 1023
    handler = FakeVectorHandler(points=[
        _point("p1", zero),
        _point("p2", nan),
        _point("p3", inf),
    ])
    cat = _embedding_cat(docs=[_doc("first chunk"), _doc("second chunk"), _doc("third chunk")], handler=handler)

    diagnosis = await _diagnose_embedding(cat, monkeypatch)

    finding = _finding(diagnosis, "embedding.vector_invalid")
    assert finding.severity == "error"
    assert (finding.count, finding.expected) == (3, 3)
    assert "embedding.vector_dim_mismatch" not in _codes(diagnosis)


async def test_duplicate_point_ids_are_reported(monkeypatch):
    handler = FakeVectorHandler(points=[_point("dup", _vector()), _point("dup", _vector())])
    cat = _embedding_cat(handler=handler)

    diagnosis = await _diagnose_embedding(cat, monkeypatch)

    finding = _finding(diagnosis, "embedding.duplicate_point_ids")
    assert finding.severity == "error"
    assert (finding.count, finding.expected) == (1, 2)


async def test_text_points_count_mismatch_is_reported(monkeypatch):
    handler = FakeVectorHandler(points=[_point("p1", _vector())])
    cat = _embedding_cat(handler=handler)

    diagnosis = await _diagnose_embedding(cat, monkeypatch)

    finding = _finding(diagnosis, "embedding.text_points_count_mismatch")
    assert finding.severity == "warning"
    assert (finding.count, finding.expected) == (1, 2)


async def test_missing_points_are_reported(monkeypatch):
    handler = FakeVectorHandler(points=[])
    cat = _embedding_cat(handler=handler)

    diagnosis = await _diagnose_embedding(cat, monkeypatch)

    finding = _finding(diagnosis, "embedding.points_missing")
    assert finding.severity == "error"


async def test_points_over_the_token_budget_are_reported(monkeypatch):
    text = "one two three four five six"
    handler = FakeVectorHandler(points=[_point("p1", _vector(), text=text)])
    cat = _embedding_cat(docs=[_doc(text)], embedder=FakeEmbedder(max_input_tokens=5), handler=handler)

    diagnosis = await _diagnose_embedding(cat, monkeypatch)

    finding = _finding(diagnosis, "embedding.chunk_over_budget")
    assert finding.severity == "warning"
    assert (finding.count, finding.expected) == (1, 5)


async def test_embedder_drift_is_reported(monkeypatch):
    handler = FakeVectorHandler(points=[_point("p1", _vector()), _point("p2", _vector())])
    cat = _embedding_cat(handler=handler)

    diagnosis = await _diagnose_embedding(cat, monkeypatch, row={"embedder_name": "old-embedder"})

    finding = _finding(diagnosis, "embedding.embedder_drift")
    assert finding.severity == "warning"
    assert "old-embedder" in finding.detail and "fake-embedder" in finding.detail


async def test_a_failing_store_is_reported_as_unavailable(monkeypatch):
    handler = FakeVectorHandler(error=ConnectionError("vector db down"))
    cat = _embedding_cat(handler=handler)

    diagnosis = await _diagnose_embedding(cat, monkeypatch)

    assert diagnosis.status == "findings"
    finding = _finding(diagnosis, "embedding.store_unavailable")
    assert finding.severity == "error"
    assert "vector db down" in finding.detail


async def test_a_failing_provider_is_reported_as_unavailable(monkeypatch):
    handler = FakeProviderHandler(error=RuntimeError("graph store down"))
    cat = _embedding_cat(handler=handler)

    diagnosis = await _diagnose_embedding(cat, monkeypatch)

    finding = _finding(diagnosis, "embedding.store_unavailable")
    assert finding.severity == "error"
    assert "graph store down" in finding.detail
    assert handler.calls == []


async def test_provider_findings_are_converted_and_the_fallback_read_is_skipped(monkeypatch):
    raw = {
        "code": "embedding.vector_dim_mismatch",
        "severity": "error",
        "detail": "provider saw a bad dimension",
        "count": 1,
        "expected": 1024,
    }
    handler = FakeProviderHandler(findings=[raw])
    cat = _embedding_cat(handler=handler)

    diagnosis = await _diagnose_embedding(cat, monkeypatch)

    assert handler.provider_calls == [("declarative", SOURCE.name, SOURCE.chat_id)]
    assert handler.calls == []
    finding = _finding(diagnosis, "embedding.vector_dim_mismatch")
    assert finding == Finding(
        code="embedding.vector_dim_mismatch",
        severity="error",
        detail="provider saw a bad dimension",
        count=1,
        expected=1024,
    )


async def test_a_truncated_point_read_is_reported(monkeypatch):
    handler = FakeVectorHandler(points=[_point("p1", _vector())], next_offset=DOCTOR_MAX_POINTS)
    cat = _embedding_cat(docs=[_doc("first chunk")], handler=handler)

    diagnosis = await _diagnose_embedding(cat, monkeypatch)

    finding = _finding(diagnosis, "diagnostic.points_truncated")
    assert finding.severity == "info"
    assert finding.count == DOCTOR_MAX_POINTS
    assert handler.calls == [{
        "collection_name": "declarative",
        "metadata": {"source": SOURCE.name},
        "with_vectors": True,
        "limit": DOCTOR_MAX_POINTS,
    }]


async def test_non_chunk_points_are_ignored(monkeypatch):
    handler = FakeVectorHandler(points=[
        _point("p1", _vector()),
        _point("img", None, metadata={"source": SOURCE.name, "image": True}),
        _point("card", None, metadata={"source": SOURCE.name, "is_catalogue_card": True}),
    ])
    cat = _embedding_cat(docs=[_doc("first chunk")], handler=handler)

    diagnosis = await _diagnose_embedding(cat, monkeypatch)

    assert diagnosis.findings == ()
    assert diagnosis.status == "ok"


async def test_embedding_diagnosis_fires_the_hook_with_the_embedding_phase(monkeypatch):
    extra = Finding(code="multimodal.image_vector_deferred", severity="warning", detail="image vector deferred")
    manager = FakePluginManager(extra=extra)
    handler = FakeVectorHandler(points=[_point("p1", _vector()), _point("p2", _vector())])
    cat = _embedding_cat(handler=handler, plugin_manager=manager)

    diagnosis = await _diagnose_embedding(cat, monkeypatch)

    assert extra in diagnosis.findings
    assert manager.calls[0][0] == "rabbithole_diagnoses_ingestion"
    assert manager.calls[0][1][1:] == (SOURCE, "embedding")


# --- extended source, text and chunk-quality diagnostics (v1.1) -------------------------------------------------

def _doc_for(text, *, data=b"source bytes", source_name="doc.md", **extra):
    metadata = {**_metadata(data, source_name), **extra}
    return {"page_content": text, "metadata": metadata}


def _parsing_cat(docs, *, source=SOURCE, images=(), data=b"source bytes", embedder=None, chunker=None,
                 plugin_manager=None):
    files = FakeFileManager()
    _store_chunks(files, source, list(docs), images=list(images), data=data)
    for index in range(len(images)):
        _store_image(files, source, index)
    cat = FakeCat(files, embedder=embedder, plugin_manager=plugin_manager)
    if chunker is not None:
        cat.chunker = chunker
    return cat


def _set_row(monkeypatch, row):
    async def get_status(agent_id, chat_id, name):
        return row

    monkeypatch.setattr(crud_ingestions, "get_status", get_status)


def _assert_finding(diagnosis, code, severity):
    finding = _finding(diagnosis, code)
    assert finding.severity == severity
    return finding


@contextmanager
def _env_thresholds(monkeypatch, **env):
    previous = {key: os.environ.get(key) for key in env}
    for key, value in env.items():
        monkeypatch.setenv(key, str(value))
    importlib.reload(diagnosis_module)
    importlib.reload(rabbit_core)
    try:
        yield
    finally:
        for key, old in previous.items():
            if old is None:
                monkeypatch.delenv(key, raising=False)
            else:
                monkeypatch.setenv(key, old)
        importlib.reload(diagnosis_module)
        importlib.reload(rabbit_core)


class _FailingFileManager(FakeFileManager):
    def read_file(self, remote_filename, remote_root_dir=None):
        raise OSError("disk failure")


def _chunker(overlap):
    return SimpleNamespace(splitter=SimpleNamespace(chunk_overlap=overlap))


# --- source and text integrity ----------------------------------------------------------------------------------

async def test_io_error_is_reported():
    files = _FailingFileManager()
    _store_chunks(files, SOURCE, [_doc_for(_CLEAN_TEXT_A)])

    diagnosis = await _diagnose(FakeCat(files))

    finding = _assert_finding(diagnosis, "parsing.io_error", "error")
    assert "disk failure" in finding.detail
    assert finding.count == 2


async def test_io_error_is_absent_for_a_clean_source():
    diagnosis = await _diagnose(_clean_fixture())

    assert "parsing.io_error" not in _codes(diagnosis)


@pytest.mark.parametrize("content_type", [None, "application/octet-stream"])
async def test_content_type_missing_is_reported(monkeypatch, content_type):
    _set_row(monkeypatch, {"type": "file", "content_type": content_type})
    data = b"\x00\x01\x02\xff\xfe"
    cat = _parsing_cat(
        [_doc_for(_CLEAN_TEXT_A, data=data), _doc_for(_CLEAN_TEXT_B, data=data)], data=data,
    )

    diagnosis = await _diagnose(cat)

    _assert_finding(diagnosis, "parsing.content_type_missing", "warning")


@pytest.mark.parametrize("content_type", [None, "application/octet-stream"])
async def test_content_type_missing_is_absent_when_magic_sniffs_a_type(monkeypatch, content_type):
    _set_row(monkeypatch, {"type": "file", "content_type": content_type})
    data = b"%PDF-1.4\nhello"
    cat = _parsing_cat(
        [_doc_for(_CLEAN_TEXT_A, data=data), _doc_for(_CLEAN_TEXT_B, data=data)], data=data,
    )

    diagnosis = await _diagnose(cat)

    assert "parsing.content_type_missing" not in _codes(diagnosis)


async def test_content_type_missing_is_absent_with_a_usable_content_type(monkeypatch):
    _set_row(monkeypatch, {"type": "file", "content_type": "text/plain"})

    diagnosis = await _diagnose(_clean_fixture())

    assert "parsing.content_type_missing" not in _codes(diagnosis)


async def test_magic_mismatch_is_reported(monkeypatch):
    source = IngestionSource(agent_id="agent1", chat_id=None, name="doc.pdf")
    data = b"not a pdf"
    _set_row(monkeypatch, {"type": "file", "content_type": "application/pdf"})
    cat = _parsing_cat(
        [_doc_for(_CLEAN_TEXT_A, data=data, source_name=source.name)], source=source, data=data,
    )

    diagnosis = await _diagnose(cat, source)

    _assert_finding(diagnosis, "parsing.magic_mismatch", "warning")


async def test_magic_mismatch_is_absent_for_a_matching_signature(monkeypatch):
    source = IngestionSource(agent_id="agent1", chat_id=None, name="doc.pdf")
    data = b"%PDF-1.4\nhello"
    _set_row(monkeypatch, {"type": "file", "content_type": "application/pdf"})
    cat = _parsing_cat(
        [_doc_for(_CLEAN_TEXT_A, data=data, source_name=source.name)], source=source, data=data,
    )

    diagnosis = await _diagnose(cat, source)

    assert "parsing.magic_mismatch" not in _codes(diagnosis)


async def test_magic_mismatch_is_absent_for_an_unknown_extension():
    diagnosis = await _diagnose(_clean_fixture())

    assert "parsing.magic_mismatch" not in _codes(diagnosis)


def _pdf_bytes(*, user_pw="", owner_pw=""):
    """A real one-page PDF generated in memory; encrypted only when a password is given."""
    doc = pymupdf.open()
    try:
        doc.new_page().insert_text((72, 72), "hello")
        if user_pw or owner_pw:
            return doc.tobytes(
                encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw=owner_pw, user_pw=user_pw,
            )
        return doc.tobytes()
    finally:
        doc.close()


async def test_encrypted_pdf_is_reported(monkeypatch):
    source = IngestionSource(agent_id="agent1", chat_id=None, name="doc.pdf")
    data = _pdf_bytes(user_pw="user", owner_pw="owner")
    _set_row(monkeypatch, {"type": "file", "content_type": "application/pdf"})
    cat = _parsing_cat(
        [_doc_for(_CLEAN_TEXT_A, data=data, source_name=source.name)], source=source, data=data,
    )

    diagnosis = await _diagnose(cat, source)

    _assert_finding(diagnosis, "parsing.encrypted", "error")


async def test_encrypted_is_absent_for_an_owner_password_only_pdf(monkeypatch):
    source = IngestionSource(agent_id="agent1", chat_id=None, name="problemi_circonferenza.pdf")
    data = _pdf_bytes(owner_pw="owner", user_pw="")
    assert b"/Encrypt" in data
    _set_row(monkeypatch, {"type": "file", "content_type": "application/pdf"})
    cat = _parsing_cat(
        [_doc_for(_CLEAN_TEXT_A, data=data, source_name=source.name)], source=source, data=data,
    )

    diagnosis = await _diagnose(cat, source)

    assert "parsing.encrypted" not in _codes(diagnosis)


async def test_encrypted_is_absent_for_a_plain_pdf(monkeypatch):
    source = IngestionSource(agent_id="agent1", chat_id=None, name="doc.pdf")
    data = _pdf_bytes()
    _set_row(monkeypatch, {"type": "file", "content_type": "application/pdf"})
    cat = _parsing_cat(
        [_doc_for(_CLEAN_TEXT_A, data=data, source_name=source.name)], source=source, data=data,
    )

    diagnosis = await _diagnose(cat, source)

    assert "parsing.encrypted" not in _codes(diagnosis)


async def test_encrypted_is_absent_for_non_pdf_bytes_containing_encrypt(monkeypatch):
    source = IngestionSource(agent_id="agent1", chat_id=None, name="doc.pdf")
    data = b"not a pdf but mentions /Encrypt in passing"
    _set_row(monkeypatch, {"type": "file", "content_type": "application/pdf"})
    cat = _parsing_cat(
        [_doc_for(_CLEAN_TEXT_A, data=data, source_name=source.name)], source=source, data=data,
    )

    diagnosis = await _diagnose(cat, source)

    assert "parsing.encrypted" not in _codes(diagnosis)


async def test_encrypted_is_absent_for_a_malformed_pdf_containing_encrypt(monkeypatch):
    source = IngestionSource(agent_id="agent1", chat_id=None, name="doc.pdf")
    data = b"%PDF-1.4\n/Encrypt 5 0 R\n"
    _set_row(monkeypatch, {"type": "file", "content_type": "application/pdf"})
    cat = _parsing_cat(
        [_doc_for(_CLEAN_TEXT_A, data=data, source_name=source.name)], source=source, data=data,
    )

    diagnosis = await _diagnose(cat, source)

    assert "parsing.encrypted" not in _codes(diagnosis)


async def test_low_text_yield_is_reported():
    cat = _parsing_cat([_doc_for("short text")], images=[{"image_mime_type": "image/png"}])

    diagnosis = await _diagnose(cat)

    finding = _assert_finding(diagnosis, "parsing.low_text_yield", "warning")
    assert finding.expected == 200


async def test_low_text_yield_is_absent_with_enough_text_or_without_images():
    with_image = _parsing_cat([_doc_for(_CLEAN_TEXT_A)], images=[{"image_mime_type": "image/png"}])
    assert "parsing.low_text_yield" not in _codes(await _diagnose(with_image))

    without_image = _parsing_cat([_doc_for("short text")])
    assert "parsing.low_text_yield" not in _codes(await _diagnose(without_image))


async def test_encoding_damage_is_reported():
    text = "Ã©" * 20 + " " + _CLEAN_TEXT_A

    diagnosis = await _diagnose(_parsing_cat([_doc_for(text)]))

    _assert_finding(diagnosis, "parsing.encoding_damage", "warning")


async def test_encoding_damage_is_absent_for_clean_text():
    diagnosis = await _diagnose(_clean_fixture())

    assert "parsing.encoding_damage" not in _codes(diagnosis)


async def test_markup_residue_is_reported():
    source = IngestionSource(agent_id="agent1", chat_id=None, name="doc.txt")
    text = "<div><p>hello</p></div>" * 5 + " " + _CLEAN_TEXT_A
    cat = _parsing_cat([_doc_for(text, source_name=source.name)], source=source)

    diagnosis = await _diagnose(cat, source)

    _assert_finding(diagnosis, "parsing.markup_residue", "warning")


async def test_markup_residue_is_absent_for_plain_text():
    source = IngestionSource(agent_id="agent1", chat_id=None, name="doc.txt")
    cat = _parsing_cat([_doc_for(_CLEAN_TEXT_A, source_name=source.name)], source=source)

    diagnosis = await _diagnose(cat, source)

    assert "parsing.markup_residue" not in _codes(diagnosis)


async def test_markup_residue_is_absent_for_math_and_code():
    source = IngestionSource(agent_id="agent1", chat_id=None, name="doc.txt")
    text = (
        "The inequality <x2 + y2\n> z2 holds for all values.\n"
        "The function returns <value.\n" + _CLEAN_TEXT_A
    )
    cat = _parsing_cat([_doc_for(text, source_name=source.name)], source=source)

    diagnosis = await _diagnose(cat, source)

    assert "parsing.markup_residue" not in _codes(diagnosis)


@pytest.mark.parametrize("name", ["doc.md", "doc.markdown"])
async def test_markup_residue_is_absent_for_markdown_sources(name):
    source = IngestionSource(agent_id="agent1", chat_id=None, name=name)
    text = "<div><p>hello</p></div>" * 5 + " " + _CLEAN_TEXT_A
    cat = _parsing_cat([_doc_for(text, source_name=name)], source=source)

    diagnosis = await _diagnose(cat, source)

    assert "parsing.markup_residue" not in _codes(diagnosis)


async def test_boilerplate_is_reported():
    docs = [
        _doc_for("Confidential footer line\n" + _CLEAN_TEXT_A),
        _doc_for("Confidential footer line\n" + _CLEAN_TEXT_B),
    ]

    diagnosis = await _diagnose(_parsing_cat(docs))

    finding = _assert_finding(diagnosis, "parsing.boilerplate", "warning")
    assert (finding.count, finding.expected) == (2, 2)


async def test_boilerplate_is_absent_without_a_repeated_line():
    diagnosis = await _diagnose(_clean_fixture())

    assert "parsing.boilerplate" not in _codes(diagnosis)


async def test_truncated_warning_is_reported(monkeypatch):
    _set_row(monkeypatch, {"completed_phases": {"parsing_chunking": {"warnings": [
        {"code": "truncated", "message": "document truncated at page limit"},
    ]}}})

    diagnosis = await _diagnose(_clean_fixture())

    _assert_finding(diagnosis, "parsing.truncated", "warning")


async def test_truncated_is_absent_for_an_unrelated_warning(monkeypatch):
    _set_row(monkeypatch, {"completed_phases": {"parsing_chunking": {"warnings": [
        {"code": "other", "message": "minor issue"},
    ]}}})

    diagnosis = await _diagnose(_clean_fixture())

    assert "parsing.truncated" not in _codes(diagnosis)


async def test_table_flattened_is_reported():
    text = "a | b | c | d\n1 | 2 | 3 | 4\n" + _CLEAN_TEXT_A

    diagnosis = await _diagnose(_parsing_cat([_doc_for(text)]))

    _assert_finding(diagnosis, "parsing.table_flattened", "info")


async def test_table_flattened_is_absent_for_plain_text():
    diagnosis = await _diagnose(_clean_fixture())

    assert "parsing.table_flattened" not in _codes(diagnosis)


async def test_language_mixed_is_reported():
    docs = [
        _doc_for(_CLEAN_TEXT_A, language="en"),
        _doc_for(_CLEAN_TEXT_B, language="it"),
    ]

    diagnosis = await _diagnose(_parsing_cat(docs))

    _assert_finding(diagnosis, "parsing.language_mixed", "info")


async def test_language_mixed_is_absent_for_one_language():
    docs = [
        _doc_for(_CLEAN_TEXT_A, language="en"),
        _doc_for(_CLEAN_TEXT_B, language="en"),
    ]

    diagnosis = await _diagnose(_parsing_cat(docs))

    assert "parsing.language_mixed" not in _codes(diagnosis)


async def test_parser_fallback_warning_is_reported(monkeypatch):
    _set_row(monkeypatch, {"completed_phases": {"parsing_chunking": {"warnings": [
        {"code": "parser_fallback", "message": "used fallback parser"},
    ]}}})

    diagnosis = await _diagnose(_clean_fixture())

    _assert_finding(diagnosis, "parsing.parser_fallback", "info")


async def test_parser_fallback_is_absent_for_an_unrelated_warning(monkeypatch):
    _set_row(monkeypatch, {"completed_phases": {"parsing_chunking": {"warnings": [
        {"code": "other", "message": "minor issue"},
    ]}}})

    diagnosis = await _diagnose(_clean_fixture())

    assert "parsing.parser_fallback" not in _codes(diagnosis)


# --- chunk quality and content heuristics -----------------------------------------------------------------------

def _small_chunk_docs():
    return [
        _doc_for("one two three"),
        _doc_for("four five six"),
        _doc_for(_CLEAN_TEXT_A),
        _doc_for(_CLEAN_TEXT_B),
        _doc_for(_CLEAN_TEXT_A.replace("alpha", "omega")),
    ]


async def test_chunk_too_small_is_reported():
    diagnosis = await _diagnose(_parsing_cat(_small_chunk_docs()))

    finding = _assert_finding(diagnosis, "parsing.chunk_too_small", "warning")
    assert (finding.count, finding.expected) == (2, 5)


async def test_chunk_too_small_is_absent_for_a_single_tiny_chunk():
    docs = [
        _doc_for("one two three"),
        _doc_for(_CLEAN_TEXT_A),
        _doc_for(_CLEAN_TEXT_B),
        _doc_for(_CLEAN_TEXT_A.replace("alpha", "omega")),
        _doc_for(_CLEAN_TEXT_B.replace("acorn", "birch")),
    ]
    diagnosis = await _diagnose(_parsing_cat(docs))

    assert "parsing.chunk_too_small" not in _codes(diagnosis)


async def test_chunk_too_small_is_absent_below_the_ratio():
    docs = [_doc_for("one two three"), _doc_for("four five six")] + [
        _doc_for(_CLEAN_TEXT_A if index % 2 == 0 else _CLEAN_TEXT_B)
        for index in range(23)
    ]
    diagnosis = await _diagnose(_parsing_cat(docs))

    assert "parsing.chunk_too_small" not in _codes(diagnosis)


async def test_chunk_too_small_is_absent_for_long_chunks():
    diagnosis = await _diagnose(_clean_fixture())

    assert "parsing.chunk_too_small" not in _codes(diagnosis)


async def test_chunk_duplicates_are_reported():
    docs = [_doc_for(_CLEAN_TEXT_A), _doc_for(_CLEAN_TEXT_A)]

    diagnosis = await _diagnose(_parsing_cat(docs))

    finding = _assert_finding(diagnosis, "parsing.chunk_duplicates", "warning")
    assert (finding.count, finding.expected) == (1, 2)


async def test_chunk_duplicates_are_absent_for_distinct_chunks():
    diagnosis = await _diagnose(_clean_fixture())

    assert "parsing.chunk_duplicates" not in _codes(diagnosis)


async def test_chunk_near_duplicates_are_reported():
    near = _CLEAN_TEXT_A.rsplit(" ", 1)[0] + " omega"
    docs = [_doc_for(_CLEAN_TEXT_A), _doc_for(near)]

    diagnosis = await _diagnose(_parsing_cat(docs))

    _assert_finding(diagnosis, "parsing.chunk_near_duplicates", "warning")


async def test_chunk_near_duplicates_are_absent_for_distinct_chunks():
    diagnosis = await _diagnose(_clean_fixture())

    assert "parsing.chunk_near_duplicates" not in _codes(diagnosis)


async def test_chunk_overlap_invalid_is_reported():
    docs = [_doc_for(_CLEAN_TEXT_A), _doc_for(_CLEAN_TEXT_B)]
    cat = _parsing_cat(docs, chunker=_chunker(10))

    diagnosis = await _diagnose(cat)

    finding = _assert_finding(diagnosis, "parsing.chunk_overlap_invalid", "warning")
    assert finding.expected == 10


async def test_chunk_overlap_invalid_is_absent_for_matching_overlap():
    overlap = "one two three four five six seven eight nine ten"
    previous = "alpha bravo charlie delta echo foxtrot golf hotel india juliet " + overlap
    current = overlap + " kilo lima mike november oscar papa quebec romeo sierra tango"
    cat = _parsing_cat([_doc_for(previous), _doc_for(current)], chunker=_chunker(10))

    diagnosis = await _diagnose(cat)

    assert "parsing.chunk_overlap_invalid" not in _codes(diagnosis)


async def test_chunk_overlap_invalid_is_skipped_without_a_chunker():
    diagnosis = await _diagnose(_clean_fixture())

    assert "parsing.chunk_overlap_invalid" not in _codes(diagnosis)


async def test_page_unmapped_is_reported():
    docs = [_doc_for(_CLEAN_TEXT_A, page=1), _doc_for(_CLEAN_TEXT_B)]

    diagnosis = await _diagnose(_parsing_cat(docs))

    finding = _assert_finding(diagnosis, "parsing.page_unmapped", "warning")
    assert (finding.count, finding.expected) == (1, 2)


async def test_page_unmapped_is_absent_when_all_chunks_have_pages():
    docs = [_doc_for(_CLEAN_TEXT_A, page=1), _doc_for(_CLEAN_TEXT_B, page=2)]

    diagnosis = await _diagnose(_parsing_cat(docs))

    assert "parsing.page_unmapped" not in _codes(diagnosis)


async def test_low_lexical_diversity_is_reported():
    diagnosis = await _diagnose(_parsing_cat([_doc_for("word " * 100)]))

    finding = _assert_finding(diagnosis, "content.low_lexical_diversity", "warning")
    assert (finding.count, finding.expected) == (1, 100)


async def test_low_lexical_diversity_is_reported_for_long_repetitive_text():
    diagnosis = await _diagnose(_parsing_cat([_doc_for("word " * 1000)]))

    _assert_finding(diagnosis, "content.low_lexical_diversity", "warning")


async def test_low_lexical_diversity_is_absent_for_varied_text():
    diagnosis = await _diagnose(_clean_fixture())

    assert "content.low_lexical_diversity" not in _codes(diagnosis)


async def test_low_lexical_diversity_is_absent_for_a_long_varied_document():
    vocabulary = [f"word{index}" for index in range(1000)]
    text = " ".join(vocabulary[index % len(vocabulary)] for index in range(20_000))
    diagnosis = await _diagnose(_parsing_cat([_doc_for(text)]))

    assert "content.low_lexical_diversity" not in _codes(diagnosis)


async def test_non_text_ratio_is_reported():
    diagnosis = await _diagnose(_parsing_cat([_doc_for("!@#$%^&*()" * 10)]))

    _assert_finding(diagnosis, "content.non_text_ratio", "warning")


async def test_non_text_ratio_is_absent_for_normal_text():
    diagnosis = await _diagnose(_clean_fixture())

    assert "content.non_text_ratio" not in _codes(diagnosis)


@pytest.mark.parametrize("texts", [
    ["one two three four five"] * 5,
    [" ".join(f"w{i}" for i in range(10))] * 4 + [" ".join(f"w{i}" for i in range(100))],
])
async def test_chunk_distribution_is_reported(texts):
    docs = [_doc_for(text) for text in texts]

    diagnosis = await _diagnose(_parsing_cat(docs))

    _assert_finding(diagnosis, "content.chunk_distribution", "warning")


@pytest.mark.parametrize("texts", [
    ["one two three four five", "one two three four five"],
    [" ".join(f"w{i}" for i in range(10))] * 3 + [" ".join(f"w{i}" for i in range(100))],
])
async def test_chunk_distribution_is_absent_for_small_documents(texts):
    docs = [_doc_for(text) for text in texts]

    diagnosis = await _diagnose(_parsing_cat(docs))

    assert "content.chunk_distribution" not in _codes(diagnosis)


async def test_chunk_distribution_is_absent_for_uniform_chunks():
    docs = [_doc_for(_CLEAN_TEXT_A), _doc_for(_CLEAN_TEXT_B)] * 2 + [_doc_for(_CLEAN_TEXT_A)]
    diagnosis = await _diagnose(_parsing_cat(docs))

    assert "content.chunk_distribution" not in _codes(diagnosis)


@pytest.mark.parametrize("text, secret", [
    ("-----BEGIN RSA PRIVATE KEY-----", "BEGIN RSA PRIVATE KEY"),
    ("AKIAABCDEFGHIJKLMNOP", "AKIAABCDEFGHIJKLMNOP"),
    ("password=hunter2", "hunter2"),
])
async def test_sensitive_pattern_is_reported_without_the_value(text, secret):
    diagnosis = await _diagnose(_parsing_cat([_doc_for(text)]))

    finding = _assert_finding(diagnosis, "content.sensitive_pattern", "warning")
    assert finding.count >= 1
    assert secret not in finding.detail


@pytest.mark.parametrize("text", [
    "contact someone@example.org now",
    "logo@2x.png",
])
async def test_sensitive_pattern_is_absent_for_emails(text):
    diagnosis = await _diagnose(_parsing_cat([_doc_for(text)]))

    assert "content.sensitive_pattern" not in _codes(diagnosis)


async def test_sensitive_pattern_is_absent_for_clean_text():
    diagnosis = await _diagnose(_clean_fixture())

    assert "content.sensitive_pattern" not in _codes(diagnosis)


async def test_pairs_truncated_is_reported_when_the_pairwise_cap_is_hit(monkeypatch):
    docs = [
        _doc_for(_CLEAN_TEXT_A),
        _doc_for(_CLEAN_TEXT_B),
        _doc_for(_CLEAN_TEXT_A.replace("alpha", "omega")),
    ]
    cat = _parsing_cat(docs)

    with _env_thresholds(monkeypatch, CAT_DOCTOR_MAX_PAIRWISE=1):
        diagnosis = await _diagnose(cat)

    finding = _assert_finding(diagnosis, "diagnostic.pairs_truncated", "info")
    assert finding.count == 1


async def test_pairs_truncated_is_absent_below_the_pairwise_cap():
    diagnosis = await _diagnose(_clean_fixture())

    assert "diagnostic.pairs_truncated" not in _codes(diagnosis)


# --- threshold environment overrides ----------------------------------------------------------------------------

_THRESHOLD_ENV = [
    ("CAT_DOCTOR_MIN_CHARS_PER_PAGE", "DOCTOR_MIN_CHARS_PER_PAGE", "50", 50),
    ("CAT_DOCTOR_MOJIBAKE_RATIO", "DOCTOR_MOJIBAKE_RATIO", "0.5", 0.5),
    ("CAT_DOCTOR_MARKUP_RATIO", "DOCTOR_MARKUP_RATIO", "0.5", 0.5),
    ("CAT_DOCTOR_BOILERPLATE_RATIO", "DOCTOR_BOILERPLATE_RATIO", "0.5", 0.5),
    ("CAT_DOCTOR_MIN_CHUNK_TOKENS", "DOCTOR_MIN_CHUNK_TOKENS", "5", 5),
    ("CAT_DOCTOR_CHUNK_TOO_SMALL_MIN_COUNT", "DOCTOR_CHUNK_TOO_SMALL_MIN_COUNT", "3", 3),
    ("CAT_DOCTOR_CHUNK_TOO_SMALL_RATIO", "DOCTOR_CHUNK_TOO_SMALL_RATIO", "0.25", 0.25),
    ("CAT_DOCTOR_NEAR_DUP_JACCARD", "DOCTOR_NEAR_DUP_JACCARD", "0.5", 0.5),
    ("CAT_DOCTOR_MAX_PAIRWISE", "DOCTOR_MAX_PAIRWISE", "10", 10),
    ("CAT_DOCTOR_OVERLAP_TOLERANCE", "DOCTOR_OVERLAP_TOLERANCE", "0.25", 0.25),
    ("CAT_DOCTOR_LEXICAL_DIVERSITY_MIN", "DOCTOR_LEXICAL_DIVERSITY_MIN", "0.5", 0.5),
    ("CAT_DOCTOR_LEXICAL_DIVERSITY_WINDOW", "DOCTOR_LEXICAL_DIVERSITY_WINDOW", "100", 100),
    ("CAT_DOCTOR_NON_TEXT_RATIO_MAX", "DOCTOR_NON_TEXT_RATIO_MAX", "0.5", 0.5),
    ("CAT_DOCTOR_CHUNK_DISTRIBUTION_MIN_CHUNKS", "DOCTOR_CHUNK_DISTRIBUTION_MIN_CHUNKS", "3", 3),
    ("CAT_DOCTOR_CHUNK_DISTRIBUTION_RATIO", "DOCTOR_CHUNK_DISTRIBUTION_RATIO", "3.0", 3.0),
    ("CAT_DOCTOR_DUP_VECTOR_RATIO", "DOCTOR_DUP_VECTOR_RATIO", "0.75", 0.75),
]


@pytest.mark.parametrize("env_name, attr, value, expected", _THRESHOLD_ENV)
def test_thresholds_are_env_overridable(monkeypatch, env_name, attr, value, expected):
    with _env_thresholds(monkeypatch, **{env_name: value}):
        assert getattr(diagnosis_module, attr) == expected


async def test_min_chars_per_page_env_override_suppresses_low_text_yield(monkeypatch):
    cat = _parsing_cat([_doc_for("short text")], images=[{"image_mime_type": "image/png"}])

    with _env_thresholds(monkeypatch, CAT_DOCTOR_MIN_CHARS_PER_PAGE=1):
        diagnosis = await _diagnose(cat)

    assert "parsing.low_text_yield" not in _codes(diagnosis)


async def test_mojibake_ratio_env_override_suppresses_encoding_damage(monkeypatch):
    cat = _parsing_cat([_doc_for("Ã©" * 20 + " " + _CLEAN_TEXT_A)])

    with _env_thresholds(monkeypatch, CAT_DOCTOR_MOJIBAKE_RATIO=1.0):
        diagnosis = await _diagnose(cat)

    assert "parsing.encoding_damage" not in _codes(diagnosis)


async def test_markup_ratio_env_override_suppresses_markup_residue(monkeypatch):
    source = IngestionSource(agent_id="agent1", chat_id=None, name="doc.txt")
    cat = _parsing_cat(
        [_doc_for("<div><p>hello</p></div>" * 5 + " " + _CLEAN_TEXT_A, source_name=source.name)],
        source=source,
    )

    with _env_thresholds(monkeypatch, CAT_DOCTOR_MARKUP_RATIO=1.0):
        diagnosis = await _diagnose(cat, source)

    assert "parsing.markup_residue" not in _codes(diagnosis)


async def test_boilerplate_ratio_env_override_suppresses_boilerplate(monkeypatch):
    docs = [
        _doc_for("Confidential footer line\n" + _CLEAN_TEXT_A),
        _doc_for("Confidential footer line\n" + _CLEAN_TEXT_B),
    ]
    cat = _parsing_cat(docs)

    with _env_thresholds(monkeypatch, CAT_DOCTOR_BOILERPLATE_RATIO=1.0):
        diagnosis = await _diagnose(cat)

    assert "parsing.boilerplate" not in _codes(diagnosis)


async def test_min_chunk_tokens_env_override_suppresses_chunk_too_small(monkeypatch):
    cat = _parsing_cat(_small_chunk_docs())

    with _env_thresholds(monkeypatch, CAT_DOCTOR_MIN_CHUNK_TOKENS=1):
        diagnosis = await _diagnose(cat)

    assert "parsing.chunk_too_small" not in _codes(diagnosis)


async def test_near_dup_jaccard_env_override_suppresses_near_duplicates(monkeypatch):
    near = _CLEAN_TEXT_A.rsplit(" ", 1)[0] + " omega"
    cat = _parsing_cat([_doc_for(_CLEAN_TEXT_A), _doc_for(near)])

    with _env_thresholds(monkeypatch, CAT_DOCTOR_NEAR_DUP_JACCARD=1.0):
        diagnosis = await _diagnose(cat)

    assert "parsing.chunk_near_duplicates" not in _codes(diagnosis)


async def test_overlap_tolerance_env_override_suppresses_overlap_invalid(monkeypatch):
    cat = _parsing_cat([_doc_for(_CLEAN_TEXT_A), _doc_for(_CLEAN_TEXT_B)], chunker=_chunker(10))

    with _env_thresholds(monkeypatch, CAT_DOCTOR_OVERLAP_TOLERANCE=10.0):
        diagnosis = await _diagnose(cat)

    assert "parsing.chunk_overlap_invalid" not in _codes(diagnosis)


async def test_lexical_diversity_min_env_override_suppresses_low_diversity(monkeypatch):
    cat = _parsing_cat([_doc_for("word " * 100)])

    with _env_thresholds(monkeypatch, CAT_DOCTOR_LEXICAL_DIVERSITY_MIN=0.0):
        diagnosis = await _diagnose(cat)

    assert "content.low_lexical_diversity" not in _codes(diagnosis)


async def test_lexical_diversity_window_env_override_changes_the_ratio(monkeypatch):
    cat = _parsing_cat([_doc_for("word " * 100)])

    with _env_thresholds(monkeypatch, CAT_DOCTOR_LEXICAL_DIVERSITY_WINDOW=1):
        diagnosis = await _diagnose(cat)

    assert "content.low_lexical_diversity" not in _codes(diagnosis)


async def test_chunk_distribution_min_chunks_env_override_flags_small_documents(monkeypatch):
    cat = _parsing_cat([_doc_for("one two three four five"), _doc_for("one two three four five")])

    with _env_thresholds(monkeypatch, CAT_DOCTOR_CHUNK_DISTRIBUTION_MIN_CHUNKS=2):
        diagnosis = await _diagnose(cat)

    _assert_finding(diagnosis, "content.chunk_distribution", "warning")


async def test_chunk_distribution_ratio_env_override_suppresses_skew(monkeypatch):
    texts = [" ".join(f"w{i}" for i in range(10))] * 4 + [" ".join(f"w{i}" for i in range(100))]
    cat = _parsing_cat([_doc_for(text) for text in texts])

    with _env_thresholds(monkeypatch, CAT_DOCTOR_CHUNK_DISTRIBUTION_RATIO=100.0):
        diagnosis = await _diagnose(cat)

    assert "content.chunk_distribution" not in _codes(diagnosis)


async def test_chunk_too_small_min_count_env_override_flags_a_single_tiny_chunk(monkeypatch):
    docs = [
        _doc_for("one two three"),
        _doc_for(_CLEAN_TEXT_A),
        _doc_for(_CLEAN_TEXT_B),
        _doc_for(_CLEAN_TEXT_A.replace("alpha", "omega")),
        _doc_for(_CLEAN_TEXT_B.replace("acorn", "birch")),
    ]
    cat = _parsing_cat(docs)

    with _env_thresholds(monkeypatch, CAT_DOCTOR_CHUNK_TOO_SMALL_MIN_COUNT=1):
        diagnosis = await _diagnose(cat)

    _assert_finding(diagnosis, "parsing.chunk_too_small", "warning")


async def test_chunk_too_small_ratio_env_override_flags_below_default_ratio(monkeypatch):
    docs = [_doc_for("one two three"), _doc_for("four five six")] + [
        _doc_for(_CLEAN_TEXT_A if index % 2 == 0 else _CLEAN_TEXT_B)
        for index in range(23)
    ]
    cat = _parsing_cat(docs)

    with _env_thresholds(monkeypatch, CAT_DOCTOR_CHUNK_TOO_SMALL_RATIO=0.05):
        diagnosis = await _diagnose(cat)

    _assert_finding(diagnosis, "parsing.chunk_too_small", "warning")


async def test_non_text_ratio_max_env_override_suppresses_non_text_ratio(monkeypatch):
    cat = _parsing_cat([_doc_for("!@#$%^&*()" * 10)])

    with _env_thresholds(monkeypatch, CAT_DOCTOR_NON_TEXT_RATIO_MAX=1.0):
        diagnosis = await _diagnose(cat)

    assert "content.non_text_ratio" not in _codes(diagnosis)


# --- extended embedding and collection diagnostics (v1.1) -------------------------------------------------------

class FakeCollectionProbeHandler(FakeVectorHandler):
    """A vector store exposing the optional read-only ``diagnose_collection`` probe.

    ``create_collection`` and ``delete_collection`` record and fail if called, proving the diagnosis never writes."""

    def __init__(self, points=(), probe_result=None, probe_error=None, distance=None):
        super().__init__(points=points)
        self.probe_result = probe_result
        self.probe_error = probe_error
        self.probe_calls = []
        self.create_calls = []
        self.delete_calls = []
        if distance is not None:
            self.Distance = distance

    async def diagnose_collection(self, collection_name):
        self.probe_calls.append(collection_name)
        if self.probe_error is not None:
            raise self.probe_error
        return self.probe_result

    async def create_collection(self, *args, **kwargs):
        self.create_calls.append((args, kwargs))
        raise AssertionError("diagnostics must never create a collection")

    async def delete_collection(self, *args, **kwargs):
        self.delete_calls.append((args, kwargs))
        raise AssertionError("diagnostics must never delete a collection")


def _clean_points():
    return [_point("p1", _vector(value=0.1)), _point("p2", _vector(value=0.2))]


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _point_with_hash(point_id, vector, data):
    return _point(point_id, vector, metadata={"source": SOURCE.name, "hash": _hash(data)})


async def test_mixed_dimensions_are_reported(monkeypatch):
    handler = FakeVectorHandler(points=[
        _point("p1", _vector(value=0.1)),
        _point("p2", _vector(value=0.2)),
        _point("p3", _vector(2367, value=0.3)),
    ])
    cat = _embedding_cat(docs=[_doc("first"), _doc("second"), _doc("third")], handler=handler)

    diagnosis = await _diagnose_embedding(cat, monkeypatch)

    finding = _assert_finding(diagnosis, "embedding.mixed_dimensions", "error")
    assert (finding.count, finding.expected) == (1, 3)
    assert "1024" in finding.detail and "2367" in finding.detail


async def test_mixed_dimensions_are_absent_for_uniform_vectors(monkeypatch):
    handler = FakeVectorHandler(points=[
        _point("p1", _vector(value=0.1)),
        _point("p2", _vector(value=0.2)),
        _point("p3", _vector(value=0.3)),
    ])
    cat = _embedding_cat(docs=[_doc("first"), _doc("second"), _doc("third")], handler=handler)

    diagnosis = await _diagnose_embedding(cat, monkeypatch)

    assert "embedding.mixed_dimensions" not in _codes(diagnosis)


async def test_duplicate_vectors_are_reported(monkeypatch):
    handler = FakeVectorHandler(points=[
        _point("p1", _vector(value=0.1)),
        _point("p2", _vector(value=0.1)),
    ])
    cat = _embedding_cat(handler=handler)

    diagnosis = await _diagnose_embedding(cat, monkeypatch)

    finding = _assert_finding(diagnosis, "embedding.duplicate_vectors", "warning")
    assert (finding.count, finding.expected) == (2, 2)


async def test_duplicate_vectors_are_absent_for_distinct_vectors(monkeypatch):
    handler = FakeVectorHandler(points=_clean_points())
    cat = _embedding_cat(handler=handler)

    diagnosis = await _diagnose_embedding(cat, monkeypatch)

    assert "embedding.duplicate_vectors" not in _codes(diagnosis)


async def test_duplicate_vectors_are_absent_at_the_ratio_threshold(monkeypatch):
    handler = FakeVectorHandler(points=[
        _point("p1", _vector(value=0.1)),
        _point("p2", _vector(value=0.1)),
        _point("p3", _vector(value=0.2)),
        _point("p4", _vector(value=0.3)),
    ])
    cat = _embedding_cat(docs=[_doc(f"chunk {i}") for i in range(4)], handler=handler)

    diagnosis = await _diagnose_embedding(cat, monkeypatch)

    assert "embedding.duplicate_vectors" not in _codes(diagnosis)


async def test_duplicate_vector_ratio_env_override_suppresses_duplicate_vectors(monkeypatch):
    handler = FakeVectorHandler(points=[
        _point("p1", _vector(value=0.1)),
        _point("p2", _vector(value=0.1)),
    ])
    cat = _embedding_cat(handler=handler)

    with _env_thresholds(monkeypatch, CAT_DOCTOR_DUP_VECTOR_RATIO=1.0):
        diagnosis = await _diagnose_embedding(cat, monkeypatch)

    assert "embedding.duplicate_vectors" not in _codes(diagnosis)


async def test_stale_points_are_reported(monkeypatch):
    handler = FakeVectorHandler(points=[
        _point_with_hash("p1", _vector(value=0.1), b"source bytes"),
        _point_with_hash("p2", _vector(value=0.2), b"other bytes"),
    ])
    cat = _embedding_cat(handler=handler)

    diagnosis = await _diagnose_embedding(cat, monkeypatch)

    finding = _assert_finding(diagnosis, "embedding.stale_points", "error")
    assert (finding.count, finding.expected) == (1, 2)


async def test_stale_points_are_absent_when_hashes_match(monkeypatch):
    handler = FakeVectorHandler(points=[
        _point_with_hash("p1", _vector(value=0.1), b"source bytes"),
        _point_with_hash("p2", _vector(value=0.2), b"source bytes"),
    ])
    cat = _embedding_cat(handler=handler)

    diagnosis = await _diagnose_embedding(cat, monkeypatch)

    assert "embedding.stale_points" not in _codes(diagnosis)


async def test_stale_points_are_skipped_when_docs_carry_no_hash(monkeypatch):
    docs = [
        _doc("first chunk", metadata={"source": SOURCE.name}),
        _doc("second chunk", metadata={"source": SOURCE.name}),
    ]
    handler = FakeVectorHandler(points=[
        _point_with_hash("p1", _vector(value=0.1), b"other bytes"),
        _point_with_hash("p2", _vector(value=0.2), b"other bytes"),
    ])
    cat = _embedding_cat(docs=docs, handler=handler)

    diagnosis = await _diagnose_embedding(cat, monkeypatch)

    assert "embedding.stale_points" not in _codes(diagnosis)


async def test_stale_points_are_skipped_for_points_without_a_hash(monkeypatch):
    handler = FakeVectorHandler(points=_clean_points())
    cat = _embedding_cat(handler=handler)

    diagnosis = await _diagnose_embedding(cat, monkeypatch)

    assert "embedding.stale_points" not in _codes(diagnosis)


async def test_absent_collection_probe_yields_no_collection_finding(monkeypatch):
    handler = FakeVectorHandler(points=_clean_points())
    cat = _embedding_cat(handler=handler)

    diagnosis = await _diagnose_embedding(cat, monkeypatch)

    assert not hasattr(handler, "diagnose_collection")
    assert "embedding.collection_dim_mismatch" not in _codes(diagnosis)
    assert "embedding.collection_metric" not in _codes(diagnosis)
    assert diagnosis.status == "ok"


async def test_matching_collection_probe_yields_no_finding(monkeypatch):
    handler = FakeCollectionProbeHandler(
        points=_clean_points(),
        probe_result={"points": 2, "dimensions": 1024, "distance": "Cosine", "status": "green"},
    )
    cat = _embedding_cat(handler=handler)

    diagnosis = await _diagnose_embedding(cat, monkeypatch)

    assert diagnosis.findings == ()
    assert diagnosis.status == "ok"
    assert handler.probe_calls == ["declarative"]
    assert handler.create_calls == []
    assert handler.delete_calls == []


async def test_collection_dimension_mismatch_is_reported(monkeypatch):
    handler = FakeCollectionProbeHandler(
        points=_clean_points(),
        probe_result={"points": 2, "dimensions": 2367, "distance": "Cosine", "status": "green"},
    )
    cat = _embedding_cat(handler=handler)

    diagnosis = await _diagnose_embedding(cat, monkeypatch)

    finding = _assert_finding(diagnosis, "embedding.collection_dim_mismatch", "error")
    assert (finding.count, finding.expected) == (2367, 1024)
    assert "embedding.collection_metric" not in _codes(diagnosis)
    assert handler.probe_calls == ["declarative"]
    assert handler.create_calls == []


async def test_collection_metric_mismatch_is_reported(monkeypatch):
    handler = FakeCollectionProbeHandler(
        points=_clean_points(),
        probe_result={"points": 2, "dimensions": 1024, "distance": "Dot", "status": "green"},
    )
    cat = _embedding_cat(handler=handler)

    diagnosis = await _diagnose_embedding(cat, monkeypatch)

    finding = _assert_finding(diagnosis, "embedding.collection_metric", "warning")
    assert "Dot" in finding.detail and "Cosine" in finding.detail
    assert "embedding.collection_dim_mismatch" not in _codes(diagnosis)
    assert handler.create_calls == []


async def test_collection_probe_accepts_enum_distance(monkeypatch):
    distance = SimpleNamespace(COSINE=SimpleNamespace(value="Cosine"), DOT=SimpleNamespace(value="Dot"))
    handler = FakeCollectionProbeHandler(
        points=_clean_points(),
        probe_result={"points": 2, "dimensions": 1024, "distance": SimpleNamespace(value="Cosine")},
        distance=distance,
    )
    cat = _embedding_cat(handler=handler)

    diagnosis = await _diagnose_embedding(cat, monkeypatch)

    assert diagnosis.findings == ()
    assert diagnosis.status == "ok"


async def test_collection_probe_reports_an_enum_distance_mismatch(monkeypatch):
    distance = SimpleNamespace(COSINE=SimpleNamespace(value="Cosine"), DOT=SimpleNamespace(value="Dot"))
    handler = FakeCollectionProbeHandler(
        points=_clean_points(),
        probe_result={"points": 2, "dimensions": 1024, "distance": SimpleNamespace(value="Dot")},
        distance=distance,
    )
    cat = _embedding_cat(handler=handler)

    diagnosis = await _diagnose_embedding(cat, monkeypatch)

    finding = _assert_finding(diagnosis, "embedding.collection_metric", "warning")
    assert "Dot" in finding.detail and "Cosine" in finding.detail


async def test_missing_collection_probe_yields_no_finding(monkeypatch):
    handler = FakeCollectionProbeHandler(points=_clean_points(), probe_result=None)
    cat = _embedding_cat(handler=handler)

    diagnosis = await _diagnose_embedding(cat, monkeypatch)

    assert diagnosis.findings == ()
    assert diagnosis.status == "ok"
    assert handler.probe_calls == ["declarative"]
    assert handler.create_calls == []
    assert handler.delete_calls == []


async def test_raising_collection_probe_is_reported_as_store_unavailable(monkeypatch):
    handler = FakeCollectionProbeHandler(
        points=_clean_points(),
        probe_error=RuntimeError("collection probe down"),
    )
    cat = _embedding_cat(handler=handler)

    diagnosis = await _diagnose_embedding(cat, monkeypatch)

    assert diagnosis.status == "findings"
    finding = _assert_finding(diagnosis, "embedding.store_unavailable", "error")
    assert "collection probe down" in finding.detail
    assert handler.probe_calls == ["declarative"]
    assert handler.create_calls == []
    assert handler.delete_calls == []


async def test_collection_probe_never_creates_a_collection(monkeypatch):
    handler = FakeCollectionProbeHandler(
        points=_clean_points(),
        probe_result={"points": 2, "dimensions": 2367, "distance": "Dot", "status": "green"},
    )
    cat = _embedding_cat(handler=handler)

    diagnosis = await _diagnose_embedding(cat, monkeypatch)

    assert {"embedding.collection_dim_mismatch", "embedding.collection_metric"} <= _codes(diagnosis)
    assert handler.probe_calls == ["declarative"]
    assert handler.create_calls == []
    assert handler.delete_calls == []


async def test_embedding_diagnosis_skips_the_split_above_the_char_threshold(monkeypatch):
    class _ExplodingEmbedder(FakeEmbedder):
        def __init__(self):
            super().__init__(max_input_tokens=None)

        def _estimate_tokens(self, text):
            raise AssertionError("the tokenizer must not be called above the split threshold")

    handler = FakeVectorHandler(points=[])
    cat = _embedding_cat(docs=[_doc("x" * 500)], embedder=_ExplodingEmbedder(), handler=handler)
    with _env_thresholds(
        monkeypatch, CAT_INGESTION_SPLIT_OVERSIZED="true", CAT_DOCTOR_MAX_SPLIT_CHARS=100,
    ):
        diagnosis = await _diagnose_embedding(cat, monkeypatch)

    assert "embedding.text_points_count_mismatch" not in _codes(diagnosis)
    assert "embedding.points_missing" in _codes(diagnosis)


async def test_embedding_diagnosis_splits_below_the_char_threshold(monkeypatch):
    class _CountingEmbedder(FakeEmbedder):
        def __init__(self):
            super().__init__(max_input_tokens=None)
            self.tokenizer_calls = 0

        def _estimate_tokens(self, text):
            self.tokenizer_calls += 1
            return max(1, len(text) // 3)

    embedder = _CountingEmbedder()
    handler = FakeVectorHandler(points=[])
    cat = _embedding_cat(docs=[_doc("word " * 600)], embedder=embedder, handler=handler)
    with _env_thresholds(
        monkeypatch, CAT_INGESTION_SPLIT_OVERSIZED="true", CAT_DOCTOR_MAX_SPLIT_CHARS=10_000,
    ):
        diagnosis = await _diagnose_embedding(cat, monkeypatch)

    assert embedder.tokenizer_calls > 0
    finding = _finding(diagnosis, "embedding.text_points_count_mismatch")
    assert finding.expected > 1
