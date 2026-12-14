"""The phase-diagnosis contract and the parsing/chunking diagnostics of the ingestion doctor.

Pure fakes only: no Redis, no network, no real file manager."""
import hashlib
import json
import os
from types import SimpleNamespace

from cat.rabbit_hole import chunks
from cat.rabbit_hole.core import RabbitHole
from cat.rabbit_hole.diagnosis import Finding, PhaseDiagnosis
from cat.rabbit_hole.phases import (
    IngestionPhase,
    IngestionSource,
    ParsingChunkingPhase,
    PhaseResult,
    run_diagnosis_hook,
)

SOURCE = IngestionSource(agent_id="agent1", chat_id=None, name="doc.txt")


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
    def __init__(self, max_input_tokens=1000):
        self.max_input_tokens = max_input_tokens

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


class FakeCat:
    def __init__(self, files, embedder=None, plugin_manager=None):
        self.file_manager = files
        self.lizard = FakeLizard(embedder or FakeEmbedder())
        self.plugin_manager = plugin_manager or FakePluginManager()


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


def _clean_fixture(embedder=None, plugin_manager=None):
    files = FakeFileManager()
    _store_chunks(files, SOURCE, [_doc("first chunk"), _doc("second chunk")], images=[{"image_mime_type": "image/png"}])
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
    assert "diagnosis exploded" in diagnosis.reason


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
