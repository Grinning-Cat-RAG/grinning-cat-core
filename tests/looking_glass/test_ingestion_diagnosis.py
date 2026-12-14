"""The phase-diagnosis contract and the parsing/chunking diagnostics of the ingestion doctor.

Pure fakes only: no Redis, no network, no real file manager."""
import hashlib
import json
import os
from types import SimpleNamespace

import pytest

from cat.db.cruds import ingestions as crud_ingestions
from cat.rabbit_hole import chunks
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

SOURCE = IngestionSource(agent_id="agent1", chat_id=None, name="doc.txt")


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


def _metadata(data=b"source bytes", source_name="doc.txt"):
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
