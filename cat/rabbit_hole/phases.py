"""The phases of an ingestion: the API the plugins implement to add their own phases, and the two built-in ones.

A source goes through a graph of phases, each one depending on others (``depends_on``). The RabbitHole runs a phase
when it is stale: never completed for the current content, its *tag* changed, or a phase it depends on ran again.
The tag of a phase is the SHA-256 of its id and of its material settings (``settings``), folded with the tags of its
dependencies: a change of the chunker makes ``parsing_chunking`` stale, and so ``embedding`` too; a change of the
embedder makes only ``embedding`` stale, which reuses the stored chunks.

Built-in phases:

- ``parsing_chunking``: parses the source, collects the images, splits the documents in chunks and stores the chunks
  (see ``cat.rabbit_hole.chunks``);
- ``embedding``: embeds the stored chunks (and the images, through the plugins) and replaces the points of the source.

A plugin adds phases by returning ``IngestionPhase`` subclasses from the ``rabbithole_ingestion_phases`` hook: the
RabbitHole instantiates them without arguments, for every run (a phase keeps no state of its own between runs).

A phase can deduplicate its work: ``reuse_key`` returns the key of the artifacts it can copy from another source (the
engine looks the donor up and registers the source after a successful run), and ``copy`` copies them. The key must fold
in the reuse keys of the phases it depends on (``upstream_reuse_keys``), so a change of an upstream setting invalidates
this phase's dedup too. The built-in ``parsing_chunking`` and ``embedding`` do this; a phase that does not implement
them just runs.
"""
import asyncio
import hashlib
import json
import mimetypes
import os
import re
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Literal, Tuple

from cat.db.cruds import ingestions as crud_ingestions
from cat.db.cruds import settings as crud_settings
from cat.db.database import DEFAULT_SYSTEM_KEY
from cat.log import log
from cat.rabbit_hole import chunks
from cat.rabbit_hole.batching import point_batch_size
from cat.rabbit_hole.diagnosis import Finding, PhaseDiagnosis
from cat.services.memory.models import PointStruct
from cat.utils import SUFFIX_TO_CRYPT

PHASE_PARSING_CHUNKING = "parsing_chunking"
PHASE_EMBEDDING = "embedding"

#: MIME types of approved non-PDF sources that are converted to PDF for page streaming.
CONVERTIBLE_DOCUMENT_MIMETYPES = frozenset({
    "application/msword",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/vnd.ms-powerpoint",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "application/vnd.ms-excel",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "application/vnd.oasis.opendocument.text",
    "application/vnd.oasis.opendocument.spreadsheet",
    "application/vnd.oasis.opendocument.presentation",
    "application/rtf",
    "text/rtf",
    "application/x-rtf",
    "text/html",
    "application/xhtml+xml",
    "text/plain",
    "text/csv",
    "application/csv",
    "text/x-csv",
})
IMAGE_MIMETYPES = frozenset({
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/pjpeg",
    "image/gif",
    "image/bmp",
    "image/x-ms-bmp",
    "image/x-bmp",
    "image/tiff",
    "image/tif",
    "image/x-tiff",
    "image/webp",
})
CONVERTIBLE_MIMETYPES = CONVERTIBLE_DOCUMENT_MIMETYPES | IMAGE_MIMETYPES
PRESENTATION_MIMETYPES = frozenset({
    "application/vnd.ms-powerpoint",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "application/vnd.oasis.opendocument.presentation",
})

#: MIME types whose sources must have persisted page artifacts (PDF and every approved converted source).
PAGE_REQUIRED_MIMETYPES = frozenset({"application/pdf"} | CONVERTIBLE_MIMETYPES)

#: Per-MIME fallback: these formats still generate page PDFs from the converted document, but keep their dedicated
#: parser for chunks/images (e.g. a structured format whose converted-PDF retrieval regressed in rag-eval).
#: Empty by default: converted sources are parsed from the converted PDF.
KEEP_ORIGINAL_PARSER_MIME_TYPES: frozenset[str] = frozenset()


def normalize_content_type(content_type: str | None) -> str:
    """The lower-cased MIME type without parameters."""
    return (content_type or "").split(";")[0].strip().lower()


def requires_page_artifacts(content_type: str | None) -> bool:
    """Whether a source of this MIME type must have persisted page artifacts."""
    return normalize_content_type(content_type) in PAGE_REQUIRED_MIMETYPES


def is_convertible_mimetype(content_type: str | None) -> bool:
    """Whether an approved non-PDF source of this MIME type is converted to PDF for page streaming."""
    return normalize_content_type(content_type) in CONVERTIBLE_MIMETYPES


def is_image_mimetype(content_type: str | None) -> bool:
    """Whether the source is an approved image (one-page PDF for the viewer, whole-image parser for chunks)."""
    return normalize_content_type(content_type) in IMAGE_MIMETYPES


def is_presentation_mimetype(content_type: str | None) -> bool:
    """Whether the source is an approved presentation whose pages map to ``slide`` metadata."""
    return normalize_content_type(content_type) in PRESENTATION_MIMETYPES


def keeps_original_parser(content_type: str | None) -> bool:
    """Whether this MIME type keeps its dedicated parser even when a converted PDF generates the page PDFs."""
    normalized = normalize_content_type(content_type)
    return any(normalized == normalize_content_type(item) for item in KEEP_ORIGINAL_PARSER_MIME_TYPES)

#: The metadata of a chunk set by the phases themselves (not the custom metadata of the upload).
PHASE_METADATA = ("source", "when", "hash", "chat_id")

#: Metadata recording which donor reuse key a copied artifact came from and when the donor was produced.
REUSE_ORIGIN_KEY_METADATA = "_reuse_origin_key"
REUSE_ORIGIN_AT_METADATA = "_reuse_origin_at"

#: The metadata of a chunk set by the phases themselves (not the custom metadata of the upload).
CHUNK_METADATA = (
    "page_start", "page_end", "page", "page_number", "slide", "source_chunks",
    "chunk_index", "start_index", "_is_merged", "_merge_count", "has_formula",
    "formula_count", "image", "image_file", "full_card", "is_catalogue_card",
    "oversized_formula", "_reuse_origin_key", "_reuse_origin_at",
)


def reuse_origin_metadata(donor: "ReuseDonor") -> Dict[str, Any]:
    """The metadata to stamp on artifacts copied from ``donor`` (empty when it carries no origin)."""
    metadata: Dict[str, Any] = {}
    if donor.reuse_key is not None:
        metadata[REUSE_ORIGIN_KEY_METADATA] = donor.reuse_key
    if donor.created_at is not None:
        metadata[REUSE_ORIGIN_AT_METADATA] = donor.created_at
    return metadata


def point_id_key(point_id) -> str:
    """Canonical key of a point id for comparisons: Qdrant normalizes UUIDs to their hyphenated form."""
    try:
        return str(uuid.UUID(str(point_id)))
    except (ValueError, AttributeError, TypeError):
        return str(point_id)


@dataclass(frozen=True)
class IngestionSource:
    """A source of an agent: in its knowledge base (``chat_id=None``) or in a chat."""

    agent_id: str
    chat_id: str | None
    name: str
    type: Literal["file", "url"] = "file"


@dataclass(frozen=True)
class PhaseResult:
    """The outcome of a phase.

    - ``done``: completed (``processed``/``expected``/``warnings`` are kept in the diary);
    - ``not_ready``: retriable, not runnable yet: the RabbitHole retries after ``retry_after`` seconds, within the budget
      of the phase (``IngestionPhase.not_ready_budget_env`` when set and present in the environment,
      ``IngestionPhase.not_ready_budget_seconds``, or ``CAT_INGESTION_NOT_READY_MAX_SECONDS``);
    - ``skipped``: nothing to do for this source (its dependents are skipped too);
    - ``busy``: another worker is processing identical content (the source stops and retries later);
    - ``error``: failed (its dependents fail too). An exception raised by the phase is an error.
    """

    status: Literal["done", "not_ready", "skipped", "busy", "error"]
    reason: str | None = None
    retry_after: float | None = None
    processed: int | None = None
    expected: int | None = None
    warnings: List[Dict] | None = field(default=None)


@dataclass(frozen=True)
class ReuseDonor:
    """A source whose artifacts a phase can copy: the agent, the chat and the name of the source."""

    agent_id: str
    chat_id: str | None
    name: str
    created_at: float | None = None
    reuse_key: str | None = None


class ReuseStale(Exception):
    """The artifacts of a reuse donor no longer match the source's inputs: the entry is dropped and the phase runs."""


class IngestionPhase(ABC):
    """A phase of the ingestion of a source. ``id``: lowercase letters, digits and underscores, starting with a letter.

    A plugin phase is instantiated without arguments for every run: what it needs comes from ``cat`` and ``source``."""

    id: str = ""
    label: str = ""
    depends_on: Tuple[str, ...] = ()
    #: Phases that write to the same artifact store: re-running one re-runs the whole group (the delete is shared).
    artifacts_group: str | None = None
    not_ready_budget_seconds: float | None = None
    #: The environment variable that overrides ``not_ready_budget_seconds`` for this phase (when set and present).
    not_ready_budget_env: str | None = None
    #: The reuse keys of the phases in ``depends_on``, set by the engine before ``reuse_key`` is computed: the
    #: artifacts of a phase depend on its upstream phases' settings and inputs, so its key folds theirs in.
    upstream_reuse_keys: Dict[str, str] = {}

    async def settings(self, cat) -> Any:
        """The material settings of the phase: when they change, the phase (and its dependents) run again."""
        return None

    async def reuse_key(self, source: IngestionSource, cat) -> str | None:
        """The key of the artifacts this phase can copy from another source, or None (the phase does not deduplicate).

        It must include the phase id, its material settings and every input its artifacts depend on (the reuse keys
        of the phases in ``depends_on``), so a change of an upstream setting invalidates this phase's dedup too."""
        return None

    async def copy(self, donor: ReuseDonor, source: IngestionSource, cat) -> PhaseResult | None:
        """Copy the artifacts of ``donor`` for ``source``, rewriting what names the source.

        None when the donor is not usable (e.g. another agent, for an artifact that belongs to an agent); raise
        ``ReuseStale`` when its artifacts no longer match the source's inputs, so the stale entry is dropped."""
        return None

    async def copy_guard(self, donor: ReuseDonor, source: IngestionSource, cat) -> None:
        """Check the donor is usable before the engine's origin-fresh shortcut; raise ``ReuseStale`` when not.

        The default accepts every donor; phases whose artifacts require extra files (e.g. page artifacts) override it
        so a donor missing them is refused even when the source already holds a newer copy."""
        return None

    async def copy_origin(self, source: IngestionSource, cat) -> Tuple[str | None, float | None]:
        """The reuse key and donor timestamp stamped on the source's existing copied artifacts, if any.

        Used to avoid replacing a copy newer than the donor with an older one; phases that do not track the origin
        return ``(None, None)``."""
        return None, None

    async def applies_to(self, source: IngestionSource, cat) -> Tuple[bool, str | None]:
        """Whether the phase applies to the source; when it does not, the phase is ``skipped`` with the reason."""
        return True, None

    async def diagnose(self, source: IngestionSource, cat) -> PhaseDiagnosis:
        """Diagnose the artifacts the phase produced for the source (read-only).

        The default reports ``not_covered``: a phase that does not implement its own diagnosis is never reported as
        healthy."""
        return PhaseDiagnosis(phase_id=self.id, status="not_covered")

    @abstractmethod
    async def process(self, source: IngestionSource, cat) -> PhaseResult:
        """Run the phase on the source. ``cat`` is the CheshireCat of the agent.

        The phase may run again on the same source: after a crash of the worker, a new upload of the source, or a
        change of its settings. It replaces what it produced for the source before, never adds to it."""

    @abstractmethod
    async def delete(self, source: IngestionSource, cat) -> None:
        """Remove what the phase produced for the source. Idempotent: it may run again after an interruption."""

    @property
    def display_label(self) -> str:
        """The label shown to the users (the id when the phase has none)."""
        return self.label or self.id.replace("_", " ").capitalize()


async def run_diagnosis_hook(
    cat, phase_id: str, source: IngestionSource, findings: List[Finding]
) -> List[Finding]:
    """Let the plugins add findings for artifacts produced outside the phases (read-only).

    The hook receives the findings collected so far as its carrier; a failing hook never hides them: the error is
    reported as a ``diagnostic.hook_failed`` finding."""
    try:
        result = await cat.plugin_manager.execute_hook(
            "rabbithole_diagnoses_ingestion", findings, source, phase_id, caller=cat,
        )
    except Exception as e:  # noqa: BLE001 - a failing diagnostic hook must not hide the findings
        findings.append(Finding(code="diagnostic.hook_failed", severity="error", detail=str(e)))
        return findings
    return result if result is not None else findings


class PhaseGraphError(ValueError):
    """The phases do not form a graph: a cycle, or a dependency on a phase that does not exist."""


def execution_order(phases: Iterable[IngestionPhase]) -> List[IngestionPhase]:
    """The phases in dependency order (each one after the phases it depends on), stable on the given order."""
    phases = list(phases)
    by_id = {phase.id: phase for phase in phases}
    for phase in phases:
        missing = [dep for dep in phase.depends_on if dep not in by_id]
        if missing:
            raise PhaseGraphError(f"The phase {phase.id!r} depends on unknown phases {missing}")

    ordered: List[IngestionPhase] = []
    visiting: set = set()

    def visit(phase: IngestionPhase, path: List[str]):
        if phase in ordered:
            return
        if phase.id in visiting:
            raise PhaseGraphError(f"The phases form a cycle: {' -> '.join(path + [phase.id])}")
        visiting.add(phase.id)
        for dep in phase.depends_on:
            visit(by_id[dep], path + [phase.id])
        visiting.discard(phase.id)
        ordered.append(phase)

    for phase in phases:
        visit(phase, [])
    return ordered


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str, ensure_ascii=False)


async def _own_tag(phase: IngestionPhase, cat) -> str:
    """The hash of a phase's id and material settings, before its dependencies are folded in."""
    return hashlib.sha256(f"{phase.id}:{_canonical(await phase.settings(cat))}".encode()).hexdigest()


def _tag(own: str, folded: str) -> str:
    """A phase tag from its own hash and the folded tags of its dependencies (empty when it has none)."""
    return hashlib.sha256(f"{own}|{folded}".encode()).hexdigest()


async def compute_tags(ordered: List[IngestionPhase], cat) -> Dict[str, str]:
    """The tag of every phase (``ordered`` as returned by ``execution_order``)."""
    tags: Dict[str, str] = {}
    for phase in ordered:
        own = await _own_tag(phase, cat)
        folded = "|".join(f"{dep}={tags[dep]}" for dep in sorted(phase.depends_on))
        tags[phase.id] = _tag(own, folded)
    return tags


async def phase_tag(phase: IngestionPhase, cat) -> str:
    """The tag of a single phase with no dependencies (e.g. ``parsing_chunking``), with the ``compute_tags`` formula.

    A phase with dependencies needs the tags of the phases it folds in, which ``compute_tags`` provides for the whole
    graph: calling this for it would silently drop them."""
    if phase.depends_on:
        raise ValueError(f"The phase {phase.id!r} has dependencies: use compute_tags for the whole graph")
    return _tag(await _own_tag(phase, cat), "")


async def service_settings(key_id: str, category: str) -> Dict:
    """The material settings of a configured service: its name and its values, without the credentials (they are
    encrypted again on every save, so they would look changed)."""
    setting = await crud_settings.get_settings_by_category(key_id, category)
    if not setting:
        return {"name": None}
    value = setting.get("value") or {}
    return {
        "name": setting.get("name"),
        "value": {k: v for k, v in value.items() if not any(k.endswith(suffix) for suffix in SUFFIX_TO_CRYPT)},
    }


async def parser_settings(cat) -> Any:
    """The material parser settings contributed by plugins (e.g. unstructured languages/strategy).

    These settings affect the parsed chunks, so they are part of the parsing reuse key: a change invalidates the
    parsing donors without needing to delete them. A missing hook or a failing hook never fails the phase."""
    manager = getattr(cat, "plugin_manager", None)
    if manager is None:
        return {}
    try:
        return await manager.execute_hook("rabbithole_parsing_settings", {}, caller=cat) or {}
    except Exception as e:  # noqa: BLE001 - dedup metadata is best effort
        log.warning(f"Agent id: {getattr(cat, 'agent_key', None)}. Parser settings lookup failed: {e}")
        return {}


class ParsingChunkingPhase(IngestionPhase):
    id = PHASE_PARSING_CHUNKING
    label = "Parsing and chunking"

    def __init__(self, rabbit_hole):
        self.rabbit_hole = rabbit_hole

    async def settings(self, cat) -> Any:
        return await service_settings(cat.agent_key, "chunker")

    async def process(self, source: IngestionSource, cat) -> PhaseResult:
        return await self.rabbit_hole.run_parsing_chunking(source, cat)

    async def delete(self, source: IngestionSource, cat) -> None:
        await self.rabbit_hole.delete_parsing_chunking(source, cat)

    async def _identity(self, source: IngestionSource) -> Tuple[str | None, str, bytes] | None:
        """The content type, content hash and bytes of the source, or None when its bytes are not available."""
        file_bytes = await self.rabbit_hole._read_kept_bytes(source)
        if file_bytes is None:
            return None
        row = await crud_ingestions.get_status(source.agent_id, source.chat_id, source.name) or {}
        content_type = row.get("content_type") or mimetypes.guess_type(source.name)[0]
        return content_type, hashlib.sha256(file_bytes).hexdigest(), file_bytes

    async def reuse_key(self, source: IngestionSource, cat) -> str | None:
        """The chunks depend on the bytes, their content type and the chunker settings (no upstream phase)."""
        identity = await self._identity(source)
        if identity is None:
            return None
        content_type, file_hash, _ = identity
        settings = await self.settings(cat)
        parser = await parser_settings(cat)
        material = {"chunker": settings, "parser": parser}
        return hashlib.sha256(
            f"{self.id}:{_canonical(material)}:{content_type}:{file_hash}".encode()
        ).hexdigest()

    async def _content_type(self, source: IngestionSource) -> str | None:
        row = await crud_ingestions.get_status(source.agent_id, source.chat_id, source.name) or {}
        return row.get("content_type") or mimetypes.guess_type(source.name)[0]

    async def _require_donor_pages(self, donor: ReuseDonor, content_type: str | None, file_manager) -> None:
        if not requires_page_artifacts(content_type):
            return
        count = await asyncio.to_thread(
            chunks.read_page_count, file_manager, donor.agent_id, donor.chat_id, donor.name,
        )
        if count is None:
            raise ReuseStale(f"the parse donor {donor.name} has no page artifacts")
        pages = await asyncio.to_thread(
            chunks.list_page_artifacts, file_manager, donor.agent_id, donor.chat_id, donor.name,
        )
        if len(pages) != count:
            raise ReuseStale(f"the parse donor {donor.name} is missing page artifacts")

    async def copy_guard(self, donor: ReuseDonor, source: IngestionSource, cat) -> None:
        content_type = await self._content_type(source)
        await self._require_donor_pages(donor, content_type, cat.file_manager)

    async def copy(self, donor: ReuseDonor, source: IngestionSource, cat) -> PhaseResult | None:
        identity = await self._identity(source)
        if identity is None:
            return None
        content_type, file_hash, _ = identity
        del identity, _
        file_manager = cat.file_manager
        page_required = requires_page_artifacts(content_type)
        await self._require_donor_pages(donor, content_type, file_manager)
        try:
            docs, image_entries = await asyncio.to_thread(
                chunks.read_chunks_payload, file_manager, donor.agent_id, donor.chat_id, donor.name,
            )
        except Exception as e:  # noqa: BLE001 - a missing or corrupt donor is stale, never a failure of the phase
            raise ReuseStale(f"unreadable parse donor {donor.name}: {e}") from e
        # the donor's artifacts may have been overwritten by a later ingestion of its source (another hash): never copy
        # chunks whose content is not these bytes
        if not docs or any(doc.metadata.get("hash") != file_hash for doc in docs):
            raise ReuseStale(f"the parse donor {donor.name} no longer holds these bytes")
        # the artifacts are the new source's: drop what the donor stamped, keep the rest (e.g. ``source_chunks``)
        for doc in docs:
            for name in PHASE_METADATA:
                doc.metadata.pop(name, None)
        row = await crud_ingestions.get_status(source.agent_id, source.chat_id, source.name) or {}
        docs = await self.rabbit_hole._prepare_documents(
            docs, source.name, file_hash, row.get("metadata") or {}, source.chat_id,
        )
        origin = reuse_origin_metadata(donor)
        for doc in docs:
            doc.metadata.update(origin)
        transaction = chunks.ArtifactTransaction(
            file_manager, source.agent_id, source.chat_id, source.name, page_artifacts=page_required,
        )
        try:
            if page_required:
                try:
                    await asyncio.to_thread(
                        chunks.copy_pages_into_transaction,
                        file_manager, donor.agent_id, donor.chat_id, donor.name, transaction,
                    )
                except FileNotFoundError as e:
                    raise ReuseStale(f"the parse donor {donor.name} is missing artifacts: {e}") from e
            try:
                await asyncio.to_thread(
                    chunks.copy_images_into_transaction,
                    file_manager, donor.agent_id, donor.chat_id, donor.name, image_entries, transaction,
                )
            except FileNotFoundError as e:
                raise ReuseStale(f"the parse donor {donor.name} is missing artifacts: {e}") from e
            await asyncio.to_thread(transaction.write_chunks, docs, image_entries)
            await asyncio.to_thread(transaction.commit)
        except Exception:
            transaction.abort()
            raise
        self.rabbit_hole._pending_chunks = (source.name, docs, image_entries, None)
        log.info(f"Agent id: {source.agent_id}. Reused the parsing of {donor.name} for {source.name}.")
        return PhaseResult(status="done", processed=len(docs))

    async def copy_origin(self, source: IngestionSource, cat) -> Tuple[str | None, float | None]:
        try:
            docs, _ = await asyncio.to_thread(
                chunks.read_chunks_payload, cat.file_manager, source.agent_id, source.chat_id, source.name,
            )
        except Exception:  # noqa: BLE001 - no stored chunks means no known copy origin
            return None, None
        metadata = next((doc.metadata for doc in docs if isinstance(doc.metadata, dict)), {})
        return metadata.get(REUSE_ORIGIN_KEY_METADATA), metadata.get(REUSE_ORIGIN_AT_METADATA)

    async def diagnose(self, source: IngestionSource, cat) -> PhaseDiagnosis:
        """Diagnose the stored chunks, source bytes and extracted images of the source (read-only)."""
        try:
            return await self.rabbit_hole.diagnose_parsing_chunking(source, cat)
        except Exception as e:  # noqa: BLE001 - the orchestrator reports a crashed phase
            return PhaseDiagnosis(phase_id=self.id, status="failed", reason=str(e))


class EmbeddingPhase(IngestionPhase):
    id = PHASE_EMBEDDING
    label = "Computing embeddings"
    depends_on = (PHASE_PARSING_CHUNKING,)

    def __init__(self, rabbit_hole):
        self.rabbit_hole = rabbit_hole

    async def settings(self, cat) -> Any:
        return await service_settings(DEFAULT_SYSTEM_KEY, "embedder")

    async def process(self, source: IngestionSource, cat) -> PhaseResult:
        return await self.rabbit_hole.run_embedding(source, cat)

    async def delete(self, source: IngestionSource, cat) -> None:
        await self.rabbit_hole.delete_embedding(source, cat)

    async def reuse_key(self, source: IngestionSource, cat) -> str | None:
        """The vectors depend on the embedder settings and on the parsed chunks (the parsing reuse key)."""
        parsing_key = self.upstream_reuse_keys.get(PHASE_PARSING_CHUNKING)
        if not parsing_key:
            return None
        settings = await self.settings(cat)
        return hashlib.sha256(f"{self.id}:{_canonical(settings)}:{parsing_key}".encode()).hexdigest()

    async def _donor_vector_handler(self, donor: ReuseDonor, source: IngestionSource, cat):
        """The donor cat and the vector handler that can read its tenant: the source's own or the donor agent's.

        The reuse key already folds the embedder settings and the parsing key (chunks, parser and chunker settings),
        so an aligned donor's vectors are exactly the vectors the source would compute. When the donor belongs to
        another agent, its points are read through that agent's tenant-scoped handler (the current agent's handler
        filters by its own ``tenant_id``). The donor cat is returned together with its handler so the caller keeps it
        alive: dropping it runs ``CheshireCat.__del__`` -> ``shutdown()``, which closes the handler (and its driver)
        while the copy is still reading the donor's points."""
        if donor.agent_id == source.agent_id:
            handler = cat.vector_memory_handler
            if handler is None:
                return None
            return cat, handler
        lizard = getattr(cat, "lizard", None)
        if lizard is None:
            return None
        try:
            donor_cat = await lizard.get_cheshire_cat(donor.agent_id)
        except Exception as e:  # noqa: BLE001 - a missing donor agent is a dedup miss, never a failure of the phase
            log.warning(
                f"Agent id: {source.agent_id}. Cannot load the embedding donor agent {donor.agent_id} "
                f"for {source.name}: {e}"
            )
            return None
        handler = getattr(donor_cat, "vector_memory_handler", None)
        if handler is None:
            return None
        return donor_cat, handler

    async def copy(self, donor: ReuseDonor, source: IngestionSource, cat) -> PhaseResult | None:
        file_hash = await self._source_hash(source)
        if file_hash is None:
            return None
        handler = cat.vector_memory_handler
        donor_ref = await self._donor_vector_handler(donor, source, cat)
        if donor_ref is None:
            return None
        # keep the donor cat alive for the whole copy: its finalizer shuts down the handler (closing the driver)
        _donor_cat, donor_handler = donor_ref
        donor_source = IngestionSource(donor.agent_id, donor.chat_id, donor.name)
        donor_collection = self.rabbit_hole._collection(donor.chat_id)
        donor_filter = self.rabbit_hole._source_filter(donor_source)
        page_size = point_batch_size()

        # pass 1: validate the donor without loading vectors (non-empty and every point carries the source hash)
        hashes = set()
        has_images = False
        donor_count = 0
        offset = None
        try:
            while True:
                page, next_offset = await donor_handler.get_all_tenant_points(
                    donor_collection, metadata=donor_filter, with_vectors=False,
                    limit=page_size, offset=offset,
                )
                for point in page or []:
                    donor_count += 1
                    metadata = (point.payload or {}).get("metadata") or {}
                    point_hash = metadata.get("hash")
                    if point_hash is not None:
                        hashes.add(point_hash)
                    if metadata.get("image"):
                        has_images = True
                if next_offset is None:
                    break
                offset = next_offset
        except Exception as e:  # noqa: BLE001 - a read failure is a miss, never a failure of the phase
            log.warning(
                f"Agent id: {source.agent_id}. Cannot read the embedding donor {donor.name} for {source.name}: {e}"
            )
            return None
        # the donor's points may have been replaced by a later ingestion of its source (another hash): never copy
        # vectors whose content is not these bytes
        if not donor_count or hashes != {file_hash}:
            raise ReuseStale(f"the embedding donor {donor.name} no longer holds these bytes")
        images = await self._source_images(source, cat) if has_images else []

        # pass 2: copy the donor points page by page, writing each page before reading the next
        collection = self.rabbit_hole._collection(source.chat_id)
        new_ids: set = set()
        hook_points: List[PointStruct] = []
        processed = 0
        offset = None
        while True:
            page, next_offset = await donor_handler.get_all_tenant_points(
                donor_collection, metadata=donor_filter, with_vectors=True,
                limit=page_size, offset=offset,
            )
            new_points = [await self._copy_point(point, donor, source, images, cat) for point in page or []]
            if new_points:
                await handler.add_points_to_tenant(collection_name=collection, points=new_points)
                processed += len(new_points)
                for point in new_points:
                    new_ids.add(point_id_key(point.id))
                    hook_points.append(PointStruct(id=point.id, payload=point.payload, vector=[]))
            if next_offset is None:
                break
            offset = next_offset

        # Page the source's old points and collect the stale ids BEFORE deleting: the GraphRAG handler's offset is a
        # numeric skip, so deleting while paging would shift the rows and skip points.
        stale_ids: List = []
        offset = None
        while True:
            old, next_offset = await handler.get_all_tenant_points(
                collection, metadata=self.rabbit_hole._source_filter(source), with_vectors=False,
                limit=page_size, offset=offset,
            )
            stale_ids.extend(p.id for p in old or [] if point_id_key(p.id) not in new_ids)
            if next_offset is None:
                break
            offset = next_offset
        for start in range(0, len(stale_ids), page_size):
            await handler.delete_tenant_points_by_ids(collection, stale_ids[start:start + page_size])

        # The optional finalizer of the vector handler (GraphRAG): build the derived structure graph ONCE after every
        # donor page is copied and the stale points are gone.
        finalize: Any = getattr(handler, "finalize_source_graph", None)
        if callable(finalize):
            await finalize(collection_name=collection, source=source.name, chat_id=source.chat_id)

        await self.rabbit_hole._stored_points_hook(source.name, hook_points)
        log.info(f"Agent id: {source.agent_id}. Reused the embeddings of {donor.name} for {source.name}.")
        return PhaseResult(status="done", processed=processed)

    async def _source_hash(self, source: IngestionSource) -> str | None:
        """The content hash of the source's stored chunks (the inputs the vectors must match), or None without them."""
        pending = getattr(self.rabbit_hole, "_pending_chunks", None)
        if pending and pending[0] == source.name:
            docs = pending[1]
        else:
            try:
                docs, _ = await asyncio.to_thread(
                    chunks.read_chunks_payload, self.rabbit_hole.cat.file_manager,
                    source.agent_id, source.chat_id, source.name,
                )
            except Exception:  # noqa: BLE001 - no stored chunks: no dedup, the phase decides
                return None
        return next((doc.metadata.get("hash") for doc in docs if doc.metadata.get("hash")), None)

    async def _source_images(self, source: IngestionSource, cat) -> List[Dict]:
        """The extracted image reference entries of the source: from the pending chunks of this run, else stored."""
        pending = getattr(self.rabbit_hole, "_pending_chunks", None)
        if pending and pending[0] == source.name:
            return list(pending[2] or [])
        try:
            _, images = await asyncio.to_thread(
                chunks.read_chunks_payload, cat.file_manager, source.agent_id, source.chat_id, source.name,
            )
        except Exception as e:  # noqa: BLE001 - no stored images: leave the donor's image_file
            log.warning(
                f"Agent id: {source.agent_id}. Cannot read the extracted images of {source.name}: {e}"
            )
            return []
        return list(images or [])

    async def _copy_point(
        self, point, donor: ReuseDonor, source: IngestionSource, images: List[Dict], cat,
    ) -> PointStruct:
        """A new point with the donor's vector and payload, renamed for the source (a fresh id, source and chat)."""
        data = point.model_dump(exclude={"shard_key", "order_value"})
        new_id = uuid.uuid4().hex
        data["id"] = new_id
        payload = dict(data.get("payload") or {})
        payload["id"] = new_id
        metadata = dict(payload.get("metadata") or {})
        metadata["source"] = source.name
        if source.chat_id is not None:
            metadata["chat_id"] = source.chat_id
        else:
            metadata.pop("chat_id", None)
        metadata.update(reuse_origin_metadata(donor))
        payload["metadata"] = metadata
        data["payload"] = payload
        new_point = PointStruct(**data)
        if metadata.get("image"):
            await self._copy_image_file(new_point, donor, source, images, cat)
        return new_point

    async def _copy_image_file(
        self, point: PointStruct, donor: ReuseDonor, source: IngestionSource, images: List[Dict], cat,
    ) -> None:
        """Point the copied image point at the source's own image file, saving it when it is a derived file."""
        payload = point.payload or {}
        metadata = payload.get("metadata") or {}
        donor_image_file = metadata.get("image_file")
        match = (
            re.search(r"_img_(\d+)_([0-9a-f]{8})(\.[A-Za-z0-9]+)$", donor_image_file)
            if isinstance(donor_image_file, str) else None
        )
        if not isinstance(donor_image_file, str) or donor_image_file == donor.name or match is None:
            # an uploaded image source (or a URL): the source file itself is the image, no derived file to save
            metadata["image_file"] = source.name
        else:
            new_image_file = self._derived_image_file_name(donor, source, donor_image_file, match)
            image, data = await self._image_for(match, images, source, cat)
            if image is None or data is None:
                log.warning(
                    f"Agent id: {source.agent_id}. Cannot find the extracted image for {donor_image_file} "
                    f"of {source.name}: keeping the donor image_file"
                )
            else:
                mime_type = image.get("image_mime_type") or mimetypes.guess_type(new_image_file)[0] or "image/jpeg"
                await cat.save_file(data, mime_type, new_image_file, source.chat_id)
                metadata["image_file"] = new_image_file
                data = None
        page_content = payload.get("page_content")
        if isinstance(page_content, str) and page_content.startswith("[Image] "):
            payload["page_content"] = f"[Image] {source.name}"

    @staticmethod
    def _image_stem(name: str) -> str:
        """The sanitized stem of a source name, as the multimodal plugin names its extracted image files."""
        stem = os.path.splitext(os.path.basename(name))[0]
        return re.sub(r"[^a-zA-Z0-9._-]", "_", stem).strip("._") or "image"

    @classmethod
    def _derived_image_file_name(cls, donor: ReuseDonor, source: IngestionSource, donor_image_file: str, match) -> str:
        """The donor's derived image file name with the donor's sanitized stem replaced by the source's."""
        donor_stem = cls._image_stem(donor.name)
        new_stem = cls._image_stem(source.name)
        suffix = (
            donor_image_file[len(donor_stem):]
            if donor_image_file.startswith(donor_stem)
            else donor_image_file[match.start():]
        )
        return f"{new_stem}{suffix}"

    @staticmethod
    async def _read_image_entry(index: int, images: List[Dict], source: IngestionSource, cat) -> Tuple[Dict, bytes | None]:
        """The image entry at ``index`` and its bytes, read from the entry or one image at a time from ``.rabbithole``."""
        if not 0 <= index < len(images):
            return {}, None
        entry = images[index] if isinstance(images[index], dict) else {}
        data = entry.get("image_bytes")
        if data is None:
            data = await asyncio.to_thread(
                chunks.read_image_bytes, cat.file_manager, source.agent_id, source.chat_id, source.name, index,
            )
        return entry, data

    async def _image_for(self, match, images: List[Dict], source: IngestionSource, cat) -> Tuple[Dict, bytes | None]:
        """The extracted image at the index in the donor file name, else the one matching its digest.

        Reads one image at a time (entry bytes when present, else ``.rabbithole``); never loads every image at once."""
        index = int(match.group(1))
        digest = match.group(2)
        if 0 <= index < len(images) and isinstance(images[index], dict) and images[index].get("image_bytes"):
            return images[index], images[index]["image_bytes"]
        entry, data = await self._read_image_entry(index, images, source, cat)
        if data is not None and hashlib.sha256(data).hexdigest()[:8] != digest:
            entry, data = {}, None
        if data is None:
            for other in range(len(images)):
                if other == index:
                    continue
                candidate_entry, candidate_data = await self._read_image_entry(other, images, source, cat)
                if candidate_data is not None and hashlib.sha256(candidate_data).hexdigest()[:8] == digest:
                    entry, data = candidate_entry, candidate_data
                    break
        return entry, data

    async def copy_origin(self, source: IngestionSource, cat) -> Tuple[str | None, float | None]:
        handler = cat.vector_memory_handler
        page_size = point_batch_size()
        offset = None
        try:
            while True:
                points, next_offset = await handler.get_all_tenant_points(
                    self.rabbit_hole._collection(source.chat_id),
                    metadata=self.rabbit_hole._source_filter(source), with_vectors=False,
                    limit=page_size, offset=offset,
                )
                for point in points or []:
                    metadata = (getattr(point, "payload", None) or {}).get("metadata") or {}
                    if REUSE_ORIGIN_AT_METADATA in metadata:
                        return metadata.get(REUSE_ORIGIN_KEY_METADATA), metadata.get(REUSE_ORIGIN_AT_METADATA)
                if next_offset is None:
                    break
                offset = next_offset
        except Exception:  # noqa: BLE001 - no stored points means no known copy origin
            return None, None
        return None, None

    async def diagnose(self, source: IngestionSource, cat) -> PhaseDiagnosis:
        """Diagnose the stored chunks' embeddings and points of the source (read-only)."""
        try:
            return await self.rabbit_hole.diagnose_embedding(source, cat)
        except Exception as e:  # noqa: BLE001 - the orchestrator reports a crashed phase
            return PhaseDiagnosis(phase_id=self.id, status="failed", reason=str(e))
