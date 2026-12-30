import copy
import asyncio
import functools
import hashlib
import json
import math
import mimetypes
import os
import re
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, Iterable, List, Tuple

from httpx import AsyncClient
from langchain_core.documents.base import Blob, Document

from cat.db.cruds import ingestions as crud_ingestions
from cat.db.cruds.ingestions import IngestionStatus
from cat.page_metadata import normalize_page_metadata, page_range_from_metadata
from cat.rabbit_hole import chunks, engine
from cat.rabbit_hole.batching import embed_batch_size, point_batch_size
from cat.rabbit_hole.diagnosis import (
    DOCTOR_BOILERPLATE_RATIO,
    DOCTOR_CHUNK_DISTRIBUTION_MIN_CHUNKS,
    DOCTOR_CHUNK_DISTRIBUTION_RATIO,
    DOCTOR_CHUNK_TOO_SMALL_MIN_COUNT,
    DOCTOR_CHUNK_TOO_SMALL_RATIO,
    DOCTOR_DUP_VECTOR_RATIO,
    DOCTOR_LEXICAL_DIVERSITY_MIN,
    DOCTOR_LEXICAL_DIVERSITY_WINDOW,
    DOCTOR_MARKUP_RATIO,
    DOCTOR_MAX_PAIRWISE,
    DOCTOR_MAX_POINTS,
    DOCTOR_MAX_SPLIT_CHARS,
    DOCTOR_MIN_CHARS_PER_PAGE,
    DOCTOR_MIN_CHUNK_TOKENS,
    DOCTOR_MOJIBAKE_RATIO,
    DOCTOR_NEAR_DUP_JACCARD,
    DOCTOR_NON_TEXT_RATIO_MAX,
    DOCTOR_OVERLAP_TOLERANCE,
    Finding,
    PhaseDiagnosis,
    is_chunk_point,
)
from cat.rabbit_hole.phases import (
    CHUNK_METADATA,
    PHASE_EMBEDDING,
    PHASE_METADATA,
    PHASE_PARSING_CHUNKING,
    IngestionSource,
    PhaseGraphError,
    PhaseResult,
    is_convertible_mimetype,
    is_image_mimetype,
    is_presentation_mimetype,
    keeps_original_parser,
    normalize_content_type,
    point_id_key,
    requires_page_artifacts,
    run_diagnosis_hook,
)
from cat.rabbit_hole.split import default_tokenizer, embedder_token_budget, split_oversized
from cat.services.factory.embedder import embedding_size
from cat.core_plugins.base_plugin.parsers import MimeTypeBasedParser
from cat.core_plugins.base_plugin.parsers.pdf_streaming import (
    PDF_MIMETYPE,
    PdfStreamingOptions,
    pdf_requires_password,
    reconstruct_pdf_documents,
    resolve_pdf_page_provider,
    stream_pdf_pages,
)
from cat.env import get_env_bool, get_env_int
from cat.log import log
from cat.services.factory.chunker import BaseChunker
from cat.services.memory.models import PointStruct, Record, VectorMemoryType
from cat.utils import guess_file_type, is_url as fnc_is_url

# Process-wide semaphore bounding the parsing and embedding phases running at the same time.
# Created lazily on first use; the size is read at runtime from
# ``CAT_INGESTION_MAX_CONCURRENCY`` (``None`` or ``<= 0`` means unlimited).
_ingestion_semaphore: asyncio.Semaphore | None = None

# Process-wide pool of de-prioritized threads running the heavy ingestion callables (parse, embed).
# Created lazily on first use; the size is read at runtime from ``CAT_INGESTION_WORKERS`` and the
# niceness of its threads from ``CAT_INGESTION_NICENESS``.
_pool: ThreadPoolExecutor | None = None


def _get_ingestion_semaphore() -> asyncio.Semaphore | None:
    """Return the process-wide ingestion semaphore, creating it on first use.

    The concurrency limit is read at runtime from ``CAT_INGESTION_MAX_CONCURRENCY``
    and the semaphore is then cached for the process lifetime. ``None`` or
    ``<= 0`` means unlimited: no semaphore is created and callers must NOT
    acquire (previous behavior is preserved).
    """
    global _ingestion_semaphore
    if _ingestion_semaphore is None:
        max_concurrency = get_env_int("CAT_INGESTION_MAX_CONCURRENCY")
        if max_concurrency is None or max_concurrency <= 0:
            return None
        _ingestion_semaphore = asyncio.Semaphore(max_concurrency)
    return _ingestion_semaphore


def _set_worker_niceness(niceness: int) -> None:
    """Lower the priority of the current worker thread.

    Sets an absolute nicer value for the *current thread* on Linux
    (``PRIO_PROCESS`` with ``who=0`` is implemented per-thread in the kernel
    ``task_struct``). Raising niceness (de-prioritizing) is always permitted;
    only lowering (negative values) would require privileges.
    """
    if niceness > 0:
        os.setpriority(os.PRIO_PROCESS, 0, niceness)


def _get_ingestion_pool() -> ThreadPoolExecutor | None:
    """Return the process-wide ingestion pool, creating it on first use.

    The worker count is read at runtime from ``CAT_INGESTION_WORKERS`` (default 2) and the
    pool is then cached for the process lifetime. ``<= 0`` means the lane is disabled: no
    pool is created and callers fall back to the default executor.
    """
    global _pool
    if _pool is None:
        max_workers = get_env_int("CAT_INGESTION_WORKERS")
        if max_workers is None or max_workers <= 0:
            return None
        niceness = get_env_int("CAT_INGESTION_NICENESS") or 0
        # ``initializer`` runs in each worker thread; ``_set_worker_niceness``
        # is a no-op when ``niceness <= 0`` (de-prioritization disabled).
        _pool = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="cat-ingestion",
            initializer=_set_worker_niceness,
            initargs=(niceness,),
        )
    return _pool


async def run_in_ingestion_executor(func, *args, **kwargs):
    """Run ``func(*args, **kwargs)`` on the dedicated ingestion pool, off the event loop.

    Used by the RabbitHole for the heavy ingestion steps (parse, embed) and available to the plugins doing heavy
    ingestion work of their own (e.g. embedding the images of a source). If the ingestion lane is disabled
    (``CAT_INGESTION_WORKERS <= 0``), the call is dispatched to the default executor.
    """
    return await asyncio.get_running_loop().run_in_executor(
        _get_ingestion_pool(), functools.partial(func, *args, **kwargs)
    )


def _strip_image_payload(docs) -> None:
    """Remove every ``image_base64`` key from each document metadata, at any depth."""
    def walk(value) -> None:
        if isinstance(value, dict):
            value.pop("image_base64", None)
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
    for doc in docs:
        if isinstance(getattr(doc, "metadata", None), dict):
            walk(doc.metadata)


def _has_image_payload(value: Any) -> bool:
    """Whether ``value`` contains an ``image_base64`` key at any depth (dicts and lists)."""
    if isinstance(value, dict):
        if "image_base64" in value:
            return True
        return any(_has_image_payload(item) for item in value.values())
    if isinstance(value, list):
        return any(_has_image_payload(item) for item in value)
    return False


class _NullPageSink:
    """A page sink that discards the one-page PDFs (direct ``_parse_to_docs`` calls without a transaction)."""

    def write_page(self, page: int, data: bytes) -> None:
        return None


class _NoopPdfProvider:
    """A page provider that classifies pages without parsing them (page artifacts only: image/fallback paths)."""

    def pdf_streaming_options(self) -> PdfStreamingOptions:
        return PdfStreamingOptions(mode="page")

    def parse_pdf_page(self, page_pdf: bytes, page_index: int, metadata: dict[str, Any]):
        return [], []


def _converted_pdf_path(converted: Any, workdir: Path, source: str) -> Path | None:
    """Validate the conversion hook result: ``None``, or a PDF file inside the caller-owned ``workdir``.

    The hook dispatcher treats the first argument as the chain carrier, so a no-op/conversion-unsupported hook returns
    the input ``Blob`` (or another non-path value) rather than ``None``: only a path-like result means a conversion.
    """
    if converted is None or not isinstance(converted, (str, os.PathLike)) or not str(converted):
        return None
    path = Path(converted)
    if not path.is_absolute():
        path = workdir / path
    resolved = path.resolve()
    if not resolved.is_relative_to(workdir.resolve()):
        raise ValueError(
            f"The conversion hook returned a path outside the conversion workdir for {source}: {path}"
        )
    if not resolved.is_file():
        raise FileNotFoundError(f"The conversion hook did not produce a PDF for {source}: {path}")
    return resolved


def _slide_number(metadata: Any) -> int | None:
    """The 1-based slide number of a converted presentation Document (``page_number`` or 0-based ``page``)."""
    if not isinstance(metadata, dict):
        return None
    page_number = metadata.get("page_number")
    if isinstance(page_number, int) and not isinstance(page_number, bool) and page_number >= 1:
        return page_number
    page = metadata.get("page")
    if isinstance(page, int) and not isinstance(page, bool) and page >= 0:
        return page + 1
    return None


def _apply_slide_metadata(documents: List[Document]) -> None:
    """Set ``slide`` from the page number on converted presentation Documents (preserving per-slide chunking)."""
    for doc in documents:
        metadata = getattr(doc, "metadata", None)
        if not isinstance(metadata, dict):
            continue
        slide = _slide_number(metadata)
        if slide is not None:
            metadata["slide"] = slide


def _page_progress_reporter(source: IngestionSource) -> Callable[[int, int], None]:
    """Build the ``on_progress`` callback writing the ephemeral parsing progress of ``source``.

    Writes only when the integer percent changes; best-effort, never raises."""
    last_percent: int | None = None

    def report(done: int, total: int) -> None:
        nonlocal last_percent
        payload = crud_ingestions.progress_payload(done, total)
        if payload is None or payload["percent"] == last_percent:
            return
        last_percent = payload["percent"]
        try:
            crud_ingestions.set_progress(source.agent_id, source.chat_id, source.name, payload)
        except Exception as e:  # noqa: BLE001 - progress is best effort and must never break ingestion
            log.debug(f"Ingestion progress update failed for {source.name}: {e}")

    return report


def _stream_pdf_documents(
    source: str,
    pdf_source: bytes | str | os.PathLike[str],
    provider,
    transaction: chunks.ArtifactTransaction | None,
) -> Tuple[List[Document], List[Dict]]:
    """Stream a PDF page by page, staging pages/images and collecting only text Documents and image entries.

    Runs synchronously (off the event loop via ``run_in_ingestion_executor``). Each image is staged immediately via
    ``transaction.write_image`` and the returned entries carry no bytes/base64."""
    sink = transaction if transaction is not None else _NullPageSink()
    on_progress = getattr(transaction, "on_progress", None) if transaction is not None else None
    page_docs: List[Document] = []
    image_entries: List[Dict] = []
    image_index = 0
    for output in stream_pdf_pages(
        pdf_source, provider, sink, metadata={"source": source}, on_progress=on_progress,
    ):
        page_docs.extend(output.documents)
        for image in output.images:
            data = image.get("image_bytes")
            if transaction is not None:
                if data is None:
                    raise ValueError(f"The image {image_index} of {source} has no bytes")
                transaction.write_image(image_index, data)
            image_entries.append({
                key: value for key, value in image.items() if key not in ("image_bytes", "image_base64")
            })
            image_index += 1
    return page_docs, image_entries


def _is_text_document(doc: Document) -> bool:
    """Whether a parsed Document carries text (image-only/empty elements are dropped before chunking)."""
    content = getattr(doc, "page_content", None)
    return isinstance(content, str) and bool(content.strip())


def _sniff_content_type(content_type: str | None, file_bytes: bytes) -> str | None:
    """Return a type sniffed from the bytes only when the current one is missing or generic ``text/plain``.

    A specific content type is kept as-is (never downgraded); when the bytes only look like text, an existing
    ``text/plain`` is kept with its parameters and a missing type becomes ``text/plain``. Unknown binary bytes
    leave the content type unchanged."""
    normalized = normalize_content_type(content_type)
    if normalized not in ("", "text/plain"):
        return content_type
    sniffed = guess_file_type(BytesIO(file_bytes))[0]
    if not sniffed:
        return content_type
    if normalized == "text/plain" and normalize_content_type(sniffed) == "text/plain":
        return content_type
    if normalize_content_type(sniffed) != normalized:
        log.debug(f"Sniffed content type {sniffed!r} from bytes (was {content_type!r})")
    return sniffed


#: The leading bytes expected for the file extensions the doctor can verify.
_MAGIC_SIGNATURES: Dict[str, bytes] = {
    ".pdf": b"%PDF",
    ".zip": b"PK\x03\x04",
    ".docx": b"PK\x03\x04",
    ".xlsx": b"PK\x03\x04",
    ".pptx": b"PK\x03\x04",
    ".odt": b"PK\x03\x04",
    ".ods": b"PK\x03\x04",
    ".odp": b"PK\x03\x04",
    ".epub": b"PK\x03\x04",
    ".doc": b"\xd0\xcf\x11\xe0",
    ".xls": b"\xd0\xcf\x11\xe0",
    ".ppt": b"\xd0\xcf\x11\xe0",
    ".png": b"\x89PNG",
    ".jpg": b"\xff\xd8\xff",
    ".jpeg": b"\xff\xd8\xff",
}
#: Replacement characters and common UTF-8-decoded-as-Latin-1 mojibake sequences.
_MOJIBAKE_RE = re.compile(r"\ufffd|Ã[\x80-\xbf]|â€[\x80-\xbf]?|Â[\x80-\xbf]|ðŸ[\x80-\xbf]")
#: HTML/XML tags and character entities (a tag never spans a newline or another tag).
_MARKUP_RE = re.compile(r"</?[A-Za-z][^<>\n]*>|&(?:[A-Za-z][A-Za-z0-9]+|#[0-9]+|#x[0-9A-Fa-f]+);")
#: Diary warnings that report truncation, a page/size limit or a timeout.
_TRUNCATED_RE = re.compile(
    r"truncat|page[\s_-]*limit|size[\s_-]*limit|max[\s_-]*(?:pages?|size)|timeout|timed[\s_-]*out|time[\s_-]*limit",
    re.IGNORECASE,
)
#: Diary warnings that report a parser fallback.
_FALLBACK_RE = re.compile(r"fallback", re.IGNORECASE)
#: Sensitive patterns reported by code and count only, never the matched value.
_SENSITIVE_PATTERNS = (
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"(?:AKIA|ASIA)[0-9A-Z]{16}"),
    re.compile(r"\bpassword\s*=\s*\S+", re.IGNORECASE),
)
#: Alphanumeric word tokens (Unicode letters and digits, excluding underscores).
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


def _normalized_lines(text: str) -> set[str]:
    """The non-empty lines of ``text``, whitespace-collapsed and lowercased."""
    return {
        re.sub(r"\s+", " ", line).strip().lower()
        for line in text.splitlines()
        if line.strip()
    }


def _is_table_like_line(line: str) -> bool:
    """Whether ``line`` looks like a flattened table row (pipes, tabs or aligned columns)."""
    if line.count("|") >= 3 or line.count("\t") >= 3:
        return True
    return len(re.findall(r"(?<=\S) {2,}(?=\S)", line)) >= 3


def _diagnose_source_integrity(
    source: IngestionSource,
    source_bytes: bytes | None,
    row: Dict[str, Any],
    findings: List[Finding],
) -> None:
    """Append the content-type, magic and encryption findings of the source to ``findings``."""
    content_type = row.get("content_type")
    if row.get("type") == "file":
        normalized = normalize_content_type(content_type)
        if not normalized or normalized == "application/octet-stream":
            sniffed = _sniff_content_type(None, source_bytes) if source_bytes else None
            if not sniffed:
                findings.append(Finding(
                    code="parsing.content_type_missing", severity="warning",
                    detail=f"The file source {source.name} has no usable content type ({content_type!r})",
                ))
    if not source_bytes:
        return
    head = source_bytes[:4096]
    extension = os.path.splitext(source.name)[1].lower()
    expected = _MAGIC_SIGNATURES.get(extension)
    if expected is not None and not head.startswith(expected):
        findings.append(Finding(
            code="parsing.magic_mismatch", severity="warning",
            detail=f"The bytes of {source.name} do not match the {extension} signature",
        ))
    if (head.startswith(b"%PDF") or extension == ".pdf") and b"/Encrypt" in source_bytes:
        if pdf_requires_password(source_bytes):
            findings.append(Finding(
                code="parsing.encrypted", severity="error",
                detail=f"The PDF source {source.name} is encrypted",
            ))


def _diagnose_page_artifacts(
    source: IngestionSource,
    row: Dict[str, Any],
    file_manager,
    folder: str,
    findings: List[Finding],
    io_errors: List[str],
) -> None:
    """Append page-artifact findings for page-required sources (legacy sources are reported, never reparsed)."""
    content_type = row.get("content_type") or mimetypes.guess_type(source.name)[0]
    if not requires_page_artifacts(content_type):
        return
    try:
        count = chunks.read_page_count(file_manager, source.agent_id, source.chat_id, source.name)
        page_files = chunks._page_files(file_manager, folder, source.name)
    except OSError as e:
        io_errors.append(f"reading the page artifacts: {e}")
        return
    if count is None:
        if page_files:
            findings.append(Finding(
                code="parsing.pages_metadata_missing", severity="warning",
                detail=(
                    f"The source {source.name} has {len(page_files)} page files but its page count "
                    f"sidecar is missing or corrupt"
                ),
                count=len(page_files),
            ))
        else:
            findings.append(Finding(
                code="parsing.pages_missing", severity="info",
                detail=(
                    f"No page artifacts stored for the source {source.name} "
                    f"(legacy source; no backfill, reingest to create them)"
                ),
            ))
        return
    present = {number for number, _ in page_files}
    missing = [number for number in range(1, count + 1) if number not in present]
    if missing:
        findings.append(Finding(
            code="parsing.page_file_missing", severity="error",
            detail=f"{len(missing)} of {count} page files are missing for the source {source.name}",
            count=len(missing), expected=count,
        ))
    extra = sorted(number for number in present if number > count)
    if extra:
        findings.append(Finding(
            code="parsing.page_count_mismatch", severity="warning",
            detail=(
                f"The source {source.name} has {len(extra)} page files beyond its page count {count}"
            ),
            count=len(extra), expected=count,
        ))


def _diagnose_text_integrity(
    source: IngestionSource,
    docs: List[Dict[str, Any]],
    images: List[Dict[str, Any]],
    row: Dict[str, Any],
    findings: List[Finding],
) -> None:
    """Append the text-integrity and diary-warning findings of the source to ``findings``."""
    texts = [str(doc.get("page_content") or "") for doc in docs]
    total_chars = sum(len(text) for text in texts)

    if docs and images and total_chars / len(docs) < DOCTOR_MIN_CHARS_PER_PAGE:
        findings.append(Finding(
            code="parsing.low_text_yield", severity="warning",
            detail=(
                f"The source {source.name} yields {total_chars / len(docs):.1f} chars per document "
                f"(below {DOCTOR_MIN_CHARS_PER_PAGE}) with {len(images)} extracted images"
            ),
            count=int(total_chars / len(docs)), expected=DOCTOR_MIN_CHARS_PER_PAGE,
        ))

    if total_chars:
        joined = "".join(texts)
        damaged = sum(len(match.group(0)) for match in _MOJIBAKE_RE.finditer(joined))
        ratio = damaged / total_chars
        if ratio > DOCTOR_MOJIBAKE_RATIO:
            findings.append(Finding(
                code="parsing.encoding_damage", severity="warning",
                detail=f"The source {source.name} has an encoding damage ratio of {ratio:.4f}",
                count=damaged, expected=total_chars,
            ))
        markup = sum(len(match.group(0)) for match in _MARKUP_RE.finditer(joined))
        ratio = markup / total_chars
        is_markdown = os.path.splitext(source.name)[1].lower() in (".md", ".markdown")
        if not is_markdown and ratio > DOCTOR_MARKUP_RATIO:
            findings.append(Finding(
                code="parsing.markup_residue", severity="warning",
                detail=f"The source {source.name} has a markup residue ratio of {ratio:.4f}",
                count=markup, expected=total_chars,
            ))

    if len(docs) >= 2:
        line_chunks: Dict[str, int] = {}
        for text in texts:
            for line in _normalized_lines(text):
                line_chunks[line] = line_chunks.get(line, 0) + 1
        repeated_line, repeated_count = max(line_chunks.items(), key=lambda item: item[1], default=("", 0))
        if repeated_count >= 2 and repeated_count > DOCTOR_BOILERPLATE_RATIO * len(docs):
            findings.append(Finding(
                code="parsing.boilerplate", severity="warning",
                detail=(
                    f"A line is repeated in {repeated_count} of {len(docs)} chunks of {source.name}: "
                    f"{repeated_line[:80]!r}"
                ),
                count=repeated_count, expected=len(docs),
            ))

    table_lines = sum(
        1 for text in texts for line in text.splitlines() if _is_table_like_line(line)
    )
    if table_lines >= 2:
        findings.append(Finding(
            code="parsing.table_flattened", severity="info",
            detail=f"The source {source.name} has {table_lines} table-like lines",
            count=table_lines,
        ))

    languages = set()
    for doc in docs:
        metadata = doc.get("metadata")
        if isinstance(metadata, dict) and metadata.get("language"):
            languages.add(str(metadata["language"]))
    if len(languages) > 1:
        findings.append(Finding(
            code="parsing.language_mixed", severity="info",
            detail=f"The source {source.name} carries multiple parser languages: {', '.join(sorted(languages))}",
        ))

    warnings = crud_ingestions.source_warnings(row) if row else []
    truncated = []
    fallback = []
    for warning in warnings:
        text = " ".join(str(value) for value in warning.values())
        if _TRUNCATED_RE.search(text):
            truncated.append(warning)
        if _FALLBACK_RE.search(text):
            fallback.append(warning)
    if truncated:
        findings.append(Finding(
            code="parsing.truncated", severity="warning",
            detail=f"A diary warning of {source.name} reports truncation or a limit: {truncated[0]}",
            count=len(truncated),
        ))
    if fallback:
        findings.append(Finding(
            code="parsing.parser_fallback", severity="info",
            detail=f"A diary warning of {source.name} reports a parser fallback: {fallback[0]}",
            count=len(fallback),
        ))


def _page_value(doc: Dict[str, Any]) -> Any:
    """The page number of a chunk (``page`` or ``page_number`` metadata), or ``None`` when absent."""
    metadata = doc.get("metadata")
    if not isinstance(metadata, dict):
        return None
    page = metadata.get("page")
    if page is not None:
        return page
    return metadata.get("page_number")


def _normalized_chunk_text(text: str) -> str:
    """Whitespace-collapsed, lowercased chunk text used for duplicate detection."""
    return re.sub(r"\s+", " ", text).strip().lower()


def _word_tokens(text: str) -> List[str]:
    """The lowercase alphanumeric word tokens of ``text``."""
    return [token.lower() for token in _WORD_RE.findall(text)]


def _windowed_lexical_diversity(tokens: List[str], window: int) -> float:
    """The mean type-token ratio over non-overlapping token windows of ``window`` tokens."""
    if not tokens:
        return 0.0
    size = max(1, window)
    ratios = []
    for index in range(0, len(tokens), size):
        chunk = tokens[index:index + size]
        ratios.append(len(set(chunk)) / len(chunk))
    return sum(ratios) / len(ratios)


def _shingles(text: str) -> set[tuple[str, ...]]:
    """The 5-gram token shingles of ``text`` (the whole token tuple when shorter than 5 tokens)."""
    tokens = _word_tokens(text)
    if not tokens:
        return set()
    if len(tokens) < 5:
        return {tuple(tokens)}
    return {tuple(tokens[index:index + 5]) for index in range(len(tokens) - 4)}


def _longest_suffix_prefix(previous: str, current: str) -> str:
    """The longest suffix of ``previous`` that is also a prefix of ``current``."""
    if not previous or not current:
        return ""
    separator = "\x00" if "\x00" not in previous and "\x00" not in current else "\x01"
    combined = current + separator + previous
    prefix = [0] * len(combined)
    for index in range(1, len(combined)):
        matched = prefix[index - 1]
        while matched > 0 and combined[index] != combined[matched]:
            matched = prefix[matched - 1]
        if combined[index] == combined[matched]:
            matched += 1
        prefix[index] = matched
    length = prefix[-1]
    return previous[-length:] if length else ""


def _percentile(sorted_values: List[int], fraction: float) -> float:
    """The nearest-rank percentile of a non-empty sorted list of integers."""
    if not sorted_values:
        return 0.0
    index = max(0, min(len(sorted_values) - 1, math.ceil(fraction * len(sorted_values)) - 1))
    return float(sorted_values[index])


def _active_chunk_overlap(cat) -> int | None:
    """The configured ``chunk_overlap`` of the active chunker, or ``None`` when unavailable."""
    chunker = getattr(cat, "chunker", None)
    if chunker is None:
        return None
    try:
        splitter = getattr(chunker, "splitter", None)
    except Exception:  # noqa: BLE001 - an unavailable chunker disables the overlap check
        return None
    overlap = getattr(splitter, "chunk_overlap", None)
    if isinstance(overlap, bool) or not isinstance(overlap, (int, float)):
        return None
    return int(overlap)


def _diagnose_chunk_quality(
    source: IngestionSource,
    docs: List[Dict[str, Any]],
    tokenizer: Callable[[str], int],
    configured_overlap: int | None,
    findings: List[Finding],
) -> None:
    """Append the chunk-quality findings (size, duplicates, near-duplicates, overlap, page mapping)."""
    texts = [str(doc.get("page_content") or "") for doc in docs]
    token_counts = [tokenizer(text) for text in texts]
    pages = [_page_value(doc) for doc in docs]

    small = sum(1 for count in token_counts if count < DOCTOR_MIN_CHUNK_TOKENS)
    if (
        docs
        and small >= DOCTOR_CHUNK_TOO_SMALL_MIN_COUNT
        and small / len(docs) >= DOCTOR_CHUNK_TOO_SMALL_RATIO
    ):
        findings.append(Finding(
            code="parsing.chunk_too_small", severity="warning",
            detail=(
                f"{small} of {len(docs)} chunks of {source.name} have fewer than "
                f"{DOCTOR_MIN_CHUNK_TOKENS} tokens"
            ),
            count=small, expected=len(docs),
        ))

    normalized = [_normalized_chunk_text(text) for text in texts]
    seen: set[str] = set()
    duplicates = 0
    for text in normalized:
        if not text:
            continue
        if text in seen:
            duplicates += 1
        else:
            seen.add(text)
    if duplicates:
        findings.append(Finding(
            code="parsing.chunk_duplicates", severity="warning",
            detail=f"{duplicates} duplicate chunks found in {source.name}",
            count=duplicates, expected=len(docs),
        ))

    shingles = [_shingles(text) for text in texts]
    pairs = 0
    near = 0
    truncated = False
    for left in range(len(docs)):
        if not shingles[left]:
            continue
        for right in range(left + 1, len(docs)):
            if not shingles[right]:
                continue
            if pairs >= DOCTOR_MAX_PAIRWISE:
                truncated = True
                break
            pairs += 1
            union = shingles[left] | shingles[right]
            if union and len(shingles[left] & shingles[right]) / len(union) >= DOCTOR_NEAR_DUP_JACCARD:
                near += 1
        if truncated:
            break
    if near:
        findings.append(Finding(
            code="parsing.chunk_near_duplicates", severity="warning",
            detail=f"{near} near-duplicate chunk pairs found in {source.name}",
            count=near, expected=pairs,
        ))
    if truncated:
        findings.append(Finding(
            code="diagnostic.pairs_truncated", severity="info",
            detail=(
                f"The near-duplicate comparison of {source.name} hit the pairwise cap "
                f"{DOCTOR_MAX_PAIRWISE}"
            ),
            count=DOCTOR_MAX_PAIRWISE,
        ))

    if configured_overlap is not None and len(docs) >= 2:
        invalid = 0
        for index in range(1, len(docs)):
            previous_text = texts[index - 1].strip()
            current_text = texts[index].strip()
            if not previous_text or not current_text:
                continue
            if normalized[index - 1] == normalized[index]:
                continue
            if pages[index - 1] is not None and pages[index] is not None and pages[index - 1] != pages[index]:
                continue
            overlap_text = _longest_suffix_prefix(previous_text, current_text)
            measured = tokenizer(overlap_text) if overlap_text else 0
            if configured_overlap > 0:
                differs = (
                    abs(measured - configured_overlap) / configured_overlap > DOCTOR_OVERLAP_TOLERANCE
                )
            else:
                differs = measured > DOCTOR_OVERLAP_TOLERANCE
            if differs:
                invalid += 1
        if invalid:
            findings.append(Finding(
                code="parsing.chunk_overlap_invalid", severity="warning",
                detail=(
                    f"{invalid} adjacent chunk pairs of {source.name} have an overlap differing from "
                    f"the configured {configured_overlap} tokens by more than {DOCTOR_OVERLAP_TOLERANCE}"
                ),
                count=invalid, expected=int(configured_overlap),
            ))

    if any(page is not None for page in pages):
        unmapped = sum(1 for page in pages if page is None)
        if unmapped:
            findings.append(Finding(
                code="parsing.page_unmapped", severity="warning",
                detail=f"{unmapped} of {len(docs)} chunks of {source.name} lack page metadata",
                count=unmapped, expected=len(docs),
            ))


def _diagnose_content_quality(
    source: IngestionSource,
    docs: List[Dict[str, Any]],
    tokenizer: Callable[[str], int],
    findings: List[Finding],
) -> None:
    """Append the content heuristics (lexical diversity, non-text ratio, distribution, sensitive patterns)."""
    texts = [str(doc.get("page_content") or "") for doc in docs]

    tokens: List[str] = []
    total_chars = 0
    non_text_chars = 0
    sensitive = 0
    for text in texts:
        tokens.extend(_word_tokens(text))
        total_chars += len(text)
        non_text_chars += sum(1 for char in text if not char.isalnum())
        for pattern in _SENSITIVE_PATTERNS:
            sensitive += sum(1 for _ in pattern.finditer(text))

    if tokens:
        diversity = _windowed_lexical_diversity(tokens, DOCTOR_LEXICAL_DIVERSITY_WINDOW)
        if diversity < DOCTOR_LEXICAL_DIVERSITY_MIN:
            findings.append(Finding(
                code="content.low_lexical_diversity", severity="warning",
                detail=(
                    f"The source {source.name} has a lexical diversity of {diversity:.4f} "
                    f"(below {DOCTOR_LEXICAL_DIVERSITY_MIN})"
                ),
                count=len(set(tokens)), expected=len(tokens),
            ))

    if total_chars and non_text_chars / total_chars > DOCTOR_NON_TEXT_RATIO_MAX:
        ratio = non_text_chars / total_chars
        findings.append(Finding(
            code="content.non_text_ratio", severity="warning",
            detail=(
                f"The source {source.name} has a non-text ratio of {ratio:.4f} "
                f"(above {DOCTOR_NON_TEXT_RATIO_MAX})"
            ),
            count=non_text_chars, expected=total_chars,
        ))

    token_counts = sorted(tokenizer(text) for text in texts)
    if token_counts and len(token_counts) >= DOCTOR_CHUNK_DISTRIBUTION_MIN_CHUNKS:
        p50 = _percentile(token_counts, 0.50)
        p95 = _percentile(token_counts, 0.95)
        if p50 < 10 or p95 > DOCTOR_CHUNK_DISTRIBUTION_RATIO * p50:
            findings.append(Finding(
                code="content.chunk_distribution", severity="warning",
                detail=(
                    f"The chunk token distribution of {source.name} is skewed: "
                    f"p50={p50:.1f}, p95={p95:.1f}"
                ),
                count=len(token_counts),
            ))

    if sensitive:
        findings.append(Finding(
            code="content.sensitive_pattern", severity="warning",
            detail=f"{sensitive} sensitive pattern matches found in the source {source.name}",
            count=sensitive,
        ))


#: Seconds an HTTP deletion waits for an ingestion of the same source to end, before answering 409 (retry later)
DELETE_WAIT_SECONDS = 5


#: Sentinel for "the key is absent" when intersecting the metadata shared by the points of a source.
_MISSING = object()


class SourceBusy(Exception):
    """The source is being processed (e.g. ingested) by a worker: retry later."""


class SourceNotKept(Exception):
    """The bytes of the source were not kept (a file ingested without storing it): it cannot be processed again."""


def _sanitize_filename(file_name: str) -> str:
    """The name of an uploaded file as a source: dots and spaces of the base name become underscores."""
    if "." not in file_name:
        return file_name
    # Split on the LAST dot only (if any)
    base, ext = file_name.rsplit(".", 1)
    # Replace any sequence of dots or spaces in the base name only
    return re.sub(r"[.\s]+", "_", base) + "." + ext


@asynccontextmanager
async def _ingestion_guard(semaphore: asyncio.Semaphore | None):
    """Async context manager bounding a body to ``semaphore``; no-op when unlimited.

    Using ``async with`` guarantees the semaphore is released on every exit path
    (success, exception, and the enclosing ``finally``). When ``semaphore`` is
    ``None`` the body runs unconstrained (no acquire).
    """
    if semaphore is None:
        yield
    else:
        async with semaphore:
            yield


class RabbitHole:
    def __init__(self):
        self.cat = None
        self.stray = None
        self.embedder = None

    async def setup(self, _cat: "BotMixin"):  # type: ignore[name-defined]
        from cat.looking_glass import CheshireCat, StrayCat

        if isinstance(_cat, CheshireCat):
            self.cat = _cat
            self.stray = None
            return

        if isinstance(_cat, StrayCat):
            self.stray = _cat
            self.cat = await _cat.lizard.get_cheshire_cat(_cat.agent_key)
            return

        raise ValueError("RabbitHole can only be setup with CheshireCat or StrayCat instances.")

    """Manages content ingestion. I'm late... I'm late!"""

    async def ingest_memory(self, cat: "CheshireCat", file: BytesIO, filename: str):  # type: ignore[name-defined]
        """Upload memories to the declarative memory from a JSON file (see ``_ingest_memory``).

        The rabbit hole of the instance serves every agent at the same time: every ingestion runs on a copy of its own,
        which keeps the cat (and the chat) of that ingestion only. A memory file is not a source: it has no ingestion
        state.
        """
        return await copy.copy(self)._ingest_memory(cat, file, filename)

    def _resolve_caller(self, on_cat: bool):
        """The caller of the plugin hooks: the agent (``on_cat``), or the chat of the ingestion when there is one."""
        if on_cat:
            return self.cat
        return self.stray or self.cat

    def _collection(self, chat_id: str | None) -> str:
        return str(VectorMemoryType.DECLARATIVE if chat_id is None else VectorMemoryType.EPISODIC)

    @staticmethod
    def _source_filter(source: IngestionSource) -> Dict:
        return {"source": source.name} | ({"chat_id": source.chat_id} if source.chat_id is not None else {})

    async def _ingestion_url_downloading(self, url: str):
        """The download of ``url`` is about to start: the state of the upload says so (a download inside a phase, e.g.
        a resume, leaves the state to the phase)."""
        if (source := getattr(self, "_uploading", None)) is not None:
            await crud_ingestions.update_status(source.agent_id, source.chat_id, url, status=IngestionStatus.DOWNLOADING)

    async def _ingestion_url_downloaded(self, url: str):
        """The download of ``url`` completed successfully (see ``_ingestion_url_downloading``)."""
        if (source := getattr(self, "_uploading", None)) is not None:
            await crud_ingestions.update_status(source.agent_id, source.chat_id, url, status=IngestionStatus.DOWNLOADED)

    async def _ingest_memory(self, cat: "CheshireCat", file: BytesIO, filename: str):  # type: ignore[name-defined]
        """Upload memories to the declarative memory from a JSON file.

        Args:
            cat (CheshireCat): Cheshire Cat instance.
            file (BytesIO): JSON file containing vector and content memories.
            filename (str): Filename of the uploaded file.

        Notes
        -----
        This method allows uploading a JSON file containing vector and content memories directly to the declarative
        memory.
        When doing this, please, make sure the embedder used to export the memories is the same as the one used
        when uploading.
        The method also performs a check on the dimensionality of the embeddings (i.e. length of each vector).
        """
        try:
            await self.setup(cat)
            lizard = self.cat.lizard

            # Load fyle byte in a dict
            memories = json.loads(file.read().decode("utf-8"))

            # Check the embedder used for the uploaded memories is the same the Cat is using now
            upload_embedder = memories["embedder"]
            embedder = await lizard.embedder()
            cat_embedder = str(embedder.__class__.__name__)
            if upload_embedder != cat_embedder:
                raise Exception(f"Embedder mismatch for file '{filename}': file embedder {upload_embedder} is different from {cat_embedder}")

            # Get Declarative memories in file
            declarative_memories = memories["collections"][str(VectorMemoryType.DECLARATIVE)]
            if not declarative_memories:
                raise Exception(f"No Declarative memories found in the uploaded file '{filename}'.")

            # Store data to upload the memories in batch
            points = [PointStruct(
                id=m["id"],
                payload={"page_content": m["page_content"], "metadata": m["metadata"]},
                vector=m["vector"],
            ) for m in declarative_memories]

            log.info(f"Agent id: {self.cat.agent_key}. Preparing to load {len(points)} vector memories")

            # Check embedding size is correct
            embedder = await lizard.embedder()
            embedder_size = await embedding_size(embedder)
            len_mismatch = [len(p.vector) == embedder_size for p in points]  # type: ignore[union-attr]

            if not any(len_mismatch):
                raise Exception(f"Embedding size mismatch for file '{filename}': vectors length should be {embedder_size}")

            # Upsert memories in batch mode
            await cat.vector_memory_handler.add_points_to_tenant(
                collection_name=str(VectorMemoryType.DECLARATIVE), points=points,
            )
        except Exception as e:
            log.error(f"Error uploading memories from file '{filename}': {e}")

    async def ingest_file(
        self,
        cat: "BotMixin",  # type: ignore[name-defined]
        file: str | BytesIO,
        metadata: Dict,
        filename: str | None = None,
        store_file: bool = True,
        content_type: str | None = None,
    ) -> Dict | None:
        """Load a file in the Cat's memory (see ``_ingest_file``).

        The rabbit hole of the instance serves every agent at the same time: every ingestion runs on a copy of its own,
        which keeps the cat (and the chat) of that ingestion only.
        """
        return await copy.copy(self)._ingest_file(cat, file, metadata, filename, store_file, content_type)

    async def _ingest_file(
        self,
        cat: "BotMixin",  # type: ignore[name-defined]
        file: str | BytesIO,
        metadata: Dict,
        filename: str | None = None,
        store_file: bool = True,
        content_type: str | None = None,
    ) -> Dict | None:
        """
        Load a file in the Cat's memory: in the declarative memory, or in the episodic memory of the chat when ``cat`` is
        a StrayCat.

        The source gets a row in the registry of the ingestion states (``cat.db.cruds.ingestions``) and goes through
        its phases (``cat.rabbit_hole.phases``), holding the lock of the source: ``uploaded`` (``downloading`` and
        ``downloaded`` for a URL), then ``processing``, then ``completed`` or ``error``. A new upload of the same source
        starts its lifecycle again. The call returns when the source is done; errors are not raised (the ingestion runs
        in background tasks): they are logged, notified to the chat and written in the row.

        Args:
            cat (CheshireCat | StrayCat): Cheshire Cat or Stray Cat instance.
            file (str | BytesIO): The file can be a path passed as a string or a `BytesIO` object if the document is ingested using the `rabbithole` endpoint.
            metadata (Dict): Metadata to be stored with each chunk.
            filename (str): The filename of the file to be ingested, if coming from the `/rabbithole/` endpoint.
            store_file (bool): Whether to store the file in the Cat's file storage.
            content_type (str): The content type of the file. If not provided, it will be guessed based on the file extension.

        Returns:
            The final row of the source (None if it could not even be named).

        See Also:
            before_rabbithole_stores_documents
        """
        row = None
        source = None
        try:
            await self.setup(cat)

            filename = filename or (file if isinstance(file, str) else None)
            if not filename:
                raise ValueError("No filename provided.")
            if not isinstance(file, (str, BytesIO)):
                raise ValueError(f"{type(file)} is not a valid type.")
            is_url = isinstance(file, str) and fnc_is_url(file)
            name = file if is_url else _sanitize_filename(filename if isinstance(file, BytesIO) else os.path.basename(file))
            source = IngestionSource(
                self.cat.agent_key, self.stray.id if self.stray else None, name, "url" if is_url else "file",
            )

            async with engine.source_lock(source):
                # a new upload starts the lifecycle of the source again (empty diary: every phase runs)
                await crud_ingestions.create_status(
                    source.agent_id, source.chat_id, name, type_=source.type, metadata=metadata or {},
                    content_type=content_type,
                )
                try:
                    self._uploading = source
                    _, file_bytes, content_type, _ = await self._resolve_source_bytes(
                        file=file, filename=filename, content_type=content_type
                    )
                    self._uploading = None
                    await self._check_still_wanted(source)  # e.g. the chat was deleted during the download
                    if not file_bytes:
                        raise ValueError(f"Something went wrong with the source '{name}'")
                    await self._keep_source_bytes(source, file_bytes, content_type, store_file)
                    if not await self._is_still_wanted(source):
                        await self._drop_kept_bytes(source, store_file)
                        raise engine.IngestionCanceled(name)
                    self._pending = (name, file_bytes)  # the first parse reads the bytes from memory
                    row = await engine.run_phases(self, self.cat, source)
                except (engine.IngestionCanceled, engine.LockLost):
                    raise
                except Exception as e:
                    await crud_ingestions.update_status(
                        source.agent_id, source.chat_id, name,
                        status=IngestionStatus.ERROR, phase=None, owner=None, error=str(e),
                    )
                    raise
        except engine.IngestionCanceled:
            log.warning(f"Ingestion of {filename} stopped: the source was deleted meanwhile")
            return None
        except engine.LockLost:
            # another worker may own the source now: it notifies the outcome
            log.warning(f"Ingestion of {filename} stopped: the lock of the source was lost")
            return await crud_ingestions.get_status(source.agent_id, source.chat_id, source.name)
        except Exception as e:
            log.error(f"Error ingesting file {filename}: {e}")
            await self._notify_error(filename, str(e))
            await self._stored_points_hook(source.name if source else filename, [])
            return await crud_ingestions.get_status(source.agent_id, source.chat_id, source.name) if source else None
        finally:
            self._pending = None
            self._pending_chunks = None
            self._uploading = None

        if row and row["status"] in (IngestionStatus.PROCESSING.value, IngestionStatus.REINDEXING.value):
            # a phase stopped busy: another worker is processing identical content; the resume retries and copies
            log.info(
                f"Agent id: {self.cat.agent_key}. Ingestion of {filename} waits: "
                f"identical content is being processed by another worker"
            )
        elif row and row["status"] == IngestionStatus.COMPLETED.value:
            embedding = row["completed_phases"].get(PHASE_EMBEDDING) or {}
            await self._send_notification_message(
                f"Finished reading {source.name}, I made {embedding.get('processed') or 0} thoughts on it."
            )
            log.info(f"Agent id: {self.cat.agent_key}. Successfully ingested file: {filename}")
        elif row:
            await self._notify_error(filename, row.get("error") or "ingestion failed")
            if (row["completed_phases"].get(PHASE_EMBEDDING) or {}).get("state") != engine.STATE_COMPLETE:
                # the embedding notifies the stored points; a failure before it notifies none, once
                await self._stored_points_hook(source.name, [])
        return row

    async def delete_source(
        self,
        cat: "CheshireCat",  # type: ignore[name-defined]
        name: str,
        chat_id: str | None = None,
        wait: float | None = None,
        before: Callable[[], Awaitable[Any]] | None = None,
    ) -> Any:
        """Remove a source from the memory of the agent (``chat_id=None``: its knowledge base) or of a chat: what every
        ingestion phase produced for it (its points among them), the files the RabbitHole kept for it and its state.

        It waits for a running ingestion of the source to end: as long as needed, or ``wait`` seconds, then raises
        ``SourceBusy`` without touching anything. ``before`` runs holding the lock, before the phases are removed
        (e.g. a route removing the uploaded file, which is not removed here); its result is returned."""
        rabbit_hole = copy.copy(self)
        await rabbit_hole.setup(cat)
        source = IngestionSource(rabbit_hole.cat.agent_key, chat_id, name, "url" if fnc_is_url(name) else "file")
        try:
            async with engine.source_lock(source, wait=wait):
                result = await before() if before is not None else None
                await engine.delete_source(rabbit_hole, rabbit_hole.cat, source)
                return result
        except engine.LockError as e:
            raise SourceBusy(name) from e

    async def rerun_source(
        self,
        cat: "CheshireCat",  # type: ignore[name-defined]
        name: str,
        chat_id: str | None = None,
        blocking: bool = True,
        invalidate: Iterable[str] | None = None,
    ) -> Dict | None:
        """Bring a source of the agent (``chat_id=None``: its knowledge base) or of a chat up to date: run its stale
        phases (an ingestion interrupted by a crash, a change of the embedder, of the chunker or of the settings of a
        phase), or complete an interrupted deletion. Nothing is written when nothing changed. Public API: the automatic
        resume, the change of the embedder and the maintenance scripts use it.

        ``invalidate``: phases to run again even if their diary says they are up to date (e.g. the embedding, once the
        collections were recreated); their dependents run again too (their entries are reset with them: a worker dying
        in between leaves them to do). A diary that names a phase no longer installed (a plugin uninstalled) is pruned
        and every phase of the source runs again, so the source is re-ingested from scratch. It waits for a worker
        holding the source, unless ``blocking=False``. Returns the row of the source, or None when the source is gone
        (deleted, canceled) or held by a live worker (``blocking=False``)."""
        rabbit_hole = copy.copy(self)
        await rabbit_hole.setup(cat)
        ccat = rabbit_hole.cat
        if chat_id is not None:
            rabbit_hole.stray = await ccat._find_stray_cat(chat_id)  # the owner of the chat
        source = IngestionSource(ccat.agent_key, chat_id, name, "url" if fnc_is_url(name) else "file")
        try:
            async with engine.source_lock(source, blocking=blocking):
                row = await crud_ingestions.get_status(source.agent_id, chat_id, name)
                if row is not None and row["status"] == IngestionStatus.DELETING.value:
                    await engine.delete_source(rabbit_hole, ccat, source)
                    return None
                if row is not None:
                    removed = await self._removed_phases(rabbit_hole, ccat, row)
                    if removed:
                        # their classes are gone, so their delete cannot run and their points linger: the source is
                        # re-ingested from scratch (its new points replace what the phases still installed produce)
                        log.warning(
                            f"Agent id: {source.agent_id}. The source {name} was ingested with phases no longer "
                            f"installed: {', '.join(removed)}. It is re-ingested from scratch."
                        )
                        invalidate = sorted(await self._current_phase_ids(rabbit_hole, ccat))
                    if invalidate or removed:
                        reset_ids = (
                            await self._with_dependents(rabbit_hole, ccat, invalidate) if invalidate else []
                        )
                        await crud_ingestions.reset_phase_entries(
                            source.agent_id, chat_id, name, sorted({*reset_ids, *removed}),
                        )
                return await engine.run_phases(rabbit_hole, ccat, source)
        except (engine.LockError, engine.IngestionCanceled, engine.LockLost):
            return None

    @staticmethod
    async def _current_phase_ids(rabbit_hole, ccat) -> List[str]:
        """The ids of the phases the agent has now; none when the graph of phases is invalid (``run_phases`` records
        the error)."""
        try:
            return [phase.id for phase in await engine.collect_phases(rabbit_hole, ccat)]
        except PhaseGraphError:
            return []

    async def _removed_phases(self, rabbit_hole, ccat, row: Dict) -> List[str]:
        """The diary ids of the row that are no longer in the set of phases (a plugin installed or uninstalled)."""
        current = set(await self._current_phase_ids(rabbit_hole, ccat))
        return sorted(set(row.get("completed_phases") or {}) - current)

    async def invalidate_source(
        self,
        cat: "CheshireCat",  # type: ignore[name-defined]
        name: str,
        chat_id: str | None = None,
        phase_ids: Iterable[str] = (PHASE_EMBEDDING,),
    ) -> bool:
        """Leave phases of a source (and every phase depending on them) to run again, without running them: their diary
        entries are removed, so the automatic resume runs them (also on a source in error). It waits for a worker
        holding the source (its result would be taken for up to date). Returns False when the source has no row. Public
        API, e.g. for the end of a failed change of the vector database."""
        rabbit_hole = copy.copy(self)
        await rabbit_hole.setup(cat)
        ccat = rabbit_hole.cat
        source = IngestionSource(ccat.agent_key, chat_id, name, "url" if fnc_is_url(name) else "file")
        async with engine.source_lock(source):
            return await crud_ingestions.reset_phase_entries(
                source.agent_id, chat_id, name, await self._with_dependents(rabbit_hole, ccat, phase_ids),
            )

    @staticmethod
    async def _with_dependents(rabbit_hole, ccat, phase_ids: Iterable[str]) -> List[str]:
        """The phases and every phase depending on them, directly or not. The dependents of a phase that ran run again
        because the engine remembers it in memory: a worker dying before them would leave entries the resume takes for
        up to date. An invalid graph of phases adds none (``run_phases`` records the error)."""
        wanted = list(phase_ids)
        try:
            phases = await engine.collect_phases(rabbit_hole, ccat)  # in execution order: a dependency comes first
        except PhaseGraphError:
            return wanted
        for phase in phases:
            if phase.id not in wanted and any(dep in wanted for dep in phase.depends_on):
                wanted.append(phase.id)
        return wanted

    async def reingest_source(
        self, cat: "CheshireCat", name: str, chat_id: str | None = None, from_phase: str | None = None,  # type: ignore[name-defined]
    ) -> Dict | None:
        """Process a source again from scratch: every phase runs again (each one replaces what it produced before), from
        the bytes kept for it (a URL may be downloaded again). A source ingested before the states existed gets its
        state. Public API, for the maintenance scripts.

        It waits for a worker holding the source. ``SourceNotKept`` when the bytes of the file were not kept: the row is
        left ``error`` with a message asking to upload the file again (created if missing), so the loss stays visible in
        the ingestion list, and nothing else is touched. Returns the row of the source, or None when it is gone (or was
        being deleted: the deletion completes)."""
        rabbit_hole = copy.copy(self)
        await rabbit_hole.setup(cat)
        ccat = rabbit_hole.cat
        if chat_id is not None:
            rabbit_hole.stray = await ccat._find_stray_cat(chat_id)  # the owner of the chat
        source = IngestionSource(ccat.agent_key, chat_id, name, "url" if fnc_is_url(name) else "file")
        try:
            async with engine.source_lock(source):
                kept = await asyncio.to_thread(chunks.source_bytes_kept, ccat.file_manager, ccat.agent_key, chat_id, name)
                if not kept and source.type == "file":
                    # The bytes are gone: keep the loss visible as an ingestion error instead of leaving a stale or
                    # missing row (the user must upload the file again). A URL without kept bytes is downloaded again.
                    if await crud_ingestions.get_status(ccat.agent_key, chat_id, name) is None:
                        await crud_ingestions.create_status(
                            ccat.agent_key, chat_id, name, type_="file", metadata={}, content_type=None,
                        )
                    await crud_ingestions.update_status(
                        ccat.agent_key, chat_id, name,
                        status=IngestionStatus.ERROR, phase=None, error="File lost, please upload it again",
                    )
                    raise SourceNotKept(name)
                row = await crud_ingestions.get_status(ccat.agent_key, chat_id, name)
                if row is not None and row["status"] == IngestionStatus.DELETING.value:
                    await engine.delete_source(rabbit_hole, ccat, source)
                    return None
                phases = await engine.collect_phases(rabbit_hole, ccat)
                if from_phase is None:
                    wanted = set((row or {}).get("completed_phases") or {}) | {phase.id for phase in phases}
                else:
                    wanted = {from_phase}
                    changed = True
                    while changed:
                        changed = False
                        for phase in phases:
                            if phase.id not in wanted and any(dep in wanted for dep in phase.depends_on):
                                wanted.add(phase.id)
                                changed = True
                groups = {getattr(phase, "artifacts_group", None) for phase in phases if phase.id in wanted}
                groups.discard(None)
                for phase in phases:
                    if getattr(phase, "artifacts_group", None) in groups:
                        wanted.add(phase.id)
                if row is None:
                    await rabbit_hole._adopt(source, require_points=False)
                # Delete the artifacts of the phases this run will re-execute, in reverse execution order. The phases
                # before the chosen one keep their artifacts (a reindex from a phase keeps what it depends on).
                await engine.purge_source_artifacts(
                    rabbit_hole, ccat, source,
                    phase_ids=None if from_phase is None else wanted,
                )
                await crud_ingestions.reset_phase_entries(ccat.agent_key, chat_id, name, sorted(wanted))
                return await engine.run_phases(rabbit_hole, ccat, source, reindexing=True)
        except (engine.IngestionCanceled, engine.LockLost):
            return None

    async def adopt_source(self, cat: "CheshireCat", name: str, chat_id: str | None = None) -> bool:  # type: ignore[name-defined]
        """Give a state to a source ingested before the states existed (its points, and its file for a file, but no
        row), holding its lock: from then on it follows the lifecycle of any source (a deletion removes it, the resume
        and the reruns process it). Nothing is done for a source with a state, or deleted meanwhile. The change of the
        embedder uses it, before the collections are recreated. Returns whether the source was adopted."""
        rabbit_hole = copy.copy(self)
        await rabbit_hole.setup(cat)
        source = IngestionSource(rabbit_hole.cat.agent_key, chat_id, name, "url" if fnc_is_url(name) else "file")
        async with engine.source_lock(source):
            return await rabbit_hole._adopt(source, require_points=True)

    async def _adopt(self, source: IngestionSource, require_points: bool) -> bool:
        """The lock of the source held: create the row (``uploaded``) of a source without one. Its metadata are the custom
        metadata of its upload, set the same on every chunk: the ones its points share (not the ones of a chunk, e.g. a
        page, nor the ones the phases set again). Its content type comes from its kept bytes, or from its name when the
        bytes only say text (CSV, JSON, Markdown, code). Not adopted: a source with a row, a file not kept, a source
        without points when ``require_points`` (deleted meanwhile)."""
        ccat = self.cat
        if await crud_ingestions.get_status(source.agent_id, source.chat_id, source.name) is not None:
            return False
        kept = await asyncio.to_thread(
            chunks.read_source_bytes, ccat.file_manager, source.agent_id, source.chat_id, source.name,
        )
        if kept is None and source.type == "file":
            return False
        page_size = point_batch_size()
        shared: Dict = {}
        first_point = True
        first_page = True
        offset = None
        while True:
            page, next_offset = await ccat.vector_memory_handler.get_all_tenant_points(
                self._collection(source.chat_id), metadata=self._source_filter(source), with_vectors=False,
                limit=page_size, offset=offset,
            )
            page = page or []
            if first_page:
                first_page = False
                if not page and require_points:
                    return False
            for point in page:
                metadata = (point.payload or {}).get("metadata") or {}
                if first_point:
                    shared = dict(metadata)
                    first_point = False
                else:
                    shared = {k: v for k, v in shared.items() if metadata.get(k, _MISSING) == v}
            if next_offset is None:
                break
            offset = next_offset
        content_type = guess_file_type(BytesIO(kept))[0] if kept is not None else None
        del kept
        if content_type in (None, "text/plain"):
            content_type = mimetypes.guess_type(source.name)[0] or content_type
        await crud_ingestions.create_status(
            source.agent_id, source.chat_id, source.name, type_=source.type,
            metadata={
                k: v for k, v in shared.items() if k not in PHASE_METADATA + CHUNK_METADATA
            },
            content_type=content_type,
        )
        return True

    async def rerun_agent(self, cat: "CheshireCat", retry_errors: bool = False) -> Dict[str, int]:  # type: ignore[name-defined]
        """Bring every source of the agent (its knowledge base and its chats) up to date (see ``rerun_source``); with
        ``retry_errors``, the failed phases run again too. Public API, for the maintenance scripts: they put the agent
        in maintenance meanwhile, so that the automatic resume leaves it alone.

        Returns how many sources ended ``completed``, ``error``, or ``skipped`` (gone, or deleted meanwhile)."""
        counts = {"completed": 0, "error": 0, "skipped": 0}
        for row in await crud_ingestions.list_statuses(cat.agent_key):
            failed = [
                phase_id for phase_id, entry in (row.get("completed_phases") or {}).items()
                if entry.get("state") == engine.STATE_ERROR
            ] if retry_errors else None
            result = await self.rerun_source(cat, row["source"], row["chat_id"], invalidate=failed)
            status = (result or {}).get("status")
            counts[status if status in ("completed", "error") else "skipped"] += 1
        return counts

    async def _is_still_wanted(self, source: IngestionSource) -> bool:
        """Whether the source is still to be ingested: its agent and its row exist (a deleted chat removes its rows)."""
        return await engine.agent_exists(source.agent_id) and await crud_ingestions.get_status(
            source.agent_id, source.chat_id, source.name,
        ) is not None

    async def _check_still_wanted(self, source: IngestionSource):
        if not await self._is_still_wanted(source):
            raise engine.IngestionCanceled(source.name)

    async def _keep_source_bytes(self, source: IngestionSource, file_bytes: bytes, content_type: str | None, store_file: bool):
        """Keep the bytes of the source before processing it, so that a restart resumes it: a file among the uploaded
        files (``store_file``, or a file already there), a URL in the files of the RabbitHole. A file the caller does
        not store is not kept: this run reads it from memory, a later one needing its bytes fails."""
        await crud_ingestions.update_status(source.agent_id, source.chat_id, source.name, content_type=content_type)
        file_manager = self.cat.file_manager
        folder = chunks.owner_folder(source.agent_id, source.chat_id)
        if source.type == "file":
            if store_file:
                await self.cat.save_file(file_bytes, content_type, source.name, source.chat_id)
            if not store_file or await asyncio.to_thread(file_manager.file_exists, source.name, folder):
                return
        await asyncio.to_thread(
            chunks.write_source_bytes, file_manager, source.agent_id, source.chat_id, source.name, file_bytes,
        )

    async def _drop_kept_bytes(self, source: IngestionSource, store_file: bool):
        """Remove the bytes kept for a source whose ingestion was canceled before its phases."""
        file_manager = self.cat.file_manager
        await asyncio.to_thread(chunks.delete_all, file_manager, source.agent_id, source.chat_id, source.name)
        if store_file and source.type == "file":
            await asyncio.to_thread(
                file_manager.remove_file, os.path.join(chunks.owner_folder(source.agent_id, source.chat_id), source.name),
            )

    async def _notify_error(self, filename: str, error: str):
        # Don't raise in background tasks - just tell the chat
        if self.stray:
            try:
                await self.stray.notifier.send_error(f"Error processing {filename}: {error}")
            except Exception as notify_error:
                log.error(f"Failed to send error notification: {notify_error}")

    async def _stored_points_hook(self, source: str, points: List[PointStruct]):
        """Notify ``after_rabbithole_stored_documents`` once per ingested source with the stored points.

        The points are lightweight: id and payload only, with an empty ``vector`` (the vectors are not kept in memory
        after the write)."""
        await self.cat.plugin_manager.execute_hook(
            "after_rabbithole_stored_documents", source, points, caller=self._resolve_caller(False),
        )

    async def run_parsing_chunking(self, source: IngestionSource, cat) -> PhaseResult:
        """The ``parsing_chunking`` phase: parse the source, collect its images, split it in chunks and store them.

        The heavy body is bounded to CAT_INGESTION_MAX_CONCURRENCY process-wide (with the embedding), whatever runs the
        phase: an upload, a resume, a change of settings."""
        async with _ingestion_guard(_get_ingestion_semaphore()):
            return await self._parsing_chunking(source)

    async def _read_kept_bytes(self, source: IngestionSource) -> bytes | None:
        """The bytes of the source: the ones of the upload in memory (first parse), or the copy kept on disk."""
        pending = getattr(self, "_pending", None)
        if pending and pending[0] == source.name:
            return pending[1]
        return await asyncio.to_thread(
            chunks.read_source_bytes, self.cat.file_manager, source.agent_id, source.chat_id, source.name,
        )

    async def _parsing_chunking(self, source: IngestionSource) -> PhaseResult:
        file_manager = self.cat.file_manager
        file_bytes = await self._read_kept_bytes(source)
        if file_bytes is None and source.type == "url":
            # e.g. the worker crashed while downloading it: download it again, and keep it
            _, file_bytes, content_type, _ = await self._resolve_source_bytes(source.name, source.name, None)
            if not file_bytes:
                return PhaseResult(status="error", reason=f"Cannot download the source {source.name}")
            await crud_ingestions.update_status(source.agent_id, source.chat_id, source.name, content_type=content_type)
            await asyncio.to_thread(
                chunks.write_source_bytes, file_manager, source.agent_id, source.chat_id, source.name, file_bytes,
            )
        if file_bytes is None:
            return PhaseResult(
                status="error", reason=f"The source {source.name} was not kept: upload it again to process it",
            )

        file_hash = hashlib.sha256(file_bytes).hexdigest()
        row = await crud_ingestions.get_status(source.agent_id, source.chat_id, source.name) or {}
        content_type = row.get("content_type") or mimetypes.guess_type(source.name)[0]
        sniffed_content_type = _sniff_content_type(content_type, file_bytes)
        if sniffed_content_type != content_type:
            await crud_ingestions.update_status(
                source.agent_id, source.chat_id, source.name, content_type=sniffed_content_type,
            )
            content_type = sniffed_content_type
        page_artifacts = requires_page_artifacts(content_type)
        transaction = chunks.ArtifactTransaction(
            file_manager, source.agent_id, source.chat_id, source.name, page_artifacts=page_artifacts,
            on_progress=_page_progress_reporter(source),
        )
        try:
            docs, images = await self._parse_to_docs(
                source.name, file_bytes, content_type, transaction=transaction,
            )
            if not docs:
                transaction.abort()
                return PhaseResult(status="error", reason=f"No valid chunks found in the file '{source.name}'.")

            docs = await self._prepare_documents(
                docs, source.name, file_hash, row.get("metadata") or {}, source.chat_id,
            )
            await asyncio.to_thread(transaction.write_chunks, docs, images)
            image_entries = chunks.image_entries(images)
            images = None
            await asyncio.to_thread(transaction.commit)
        except Exception:
            transaction.abort()
            raise
        # The embedding of this run reads the chunks and image reference entries from memory: the image bytes are read
        # one at a time from .rabbithole by the multimodal plugin, and the source bytes are not kept.
        self._pending_chunks = (source.name, docs, image_entries, None)
        return PhaseResult(status="done", processed=len(docs))

    async def delete_parsing_chunking(self, source: IngestionSource, cat) -> None:
        await asyncio.to_thread(chunks.delete_all, self.cat.file_manager, source.agent_id, source.chat_id, source.name)
        # The images are extracted in this phase and only stored by the active multimodal plugin: let it remove them
        # even when the embedding points that name them were already purged (a reindex from a phase).
        await self.cat.plugin_manager.execute_hook(
            "rabbithole_deletes_source_images", source.name, source.chat_id, caller=self._resolve_caller(False),
        )

    async def diagnose_parsing_chunking(self, source: IngestionSource, cat) -> PhaseDiagnosis:
        """Diagnose the artifacts of the ``parsing_chunking`` phase for a source (read-only).

        Reads the stored chunks, the source bytes and the extracted images without calling ``read_chunks`` or writing
        anything; fires the diagnostic hook for non-phase producers and returns the findings."""
        file_manager = cat.file_manager
        folder = chunks.owner_folder(source.agent_id, source.chat_id)
        sha = chunks.source_id(source.name)
        findings: List[Finding] = []
        io_errors: List[str] = []

        source_bytes = None
        source_read_failed = False
        try:
            source_bytes = await asyncio.to_thread(
                chunks.read_source_bytes, file_manager, source.agent_id, source.chat_id, source.name,
            )
        except FileNotFoundError:
            source_bytes = None
        except OSError as e:
            source_read_failed = True
            io_errors.append(f"reading the source bytes: {e}")
        if source_bytes is None and not source_read_failed:
            findings.append(Finding(
                code="parsing.bytes_missing", severity="error",
                detail=f"The bytes of the source {source.name} are missing",
            ))
        elif source_bytes is not None and len(source_bytes) == 0:
            findings.append(Finding(
                code="parsing.source_empty", severity="error",
                detail=f"The stored bytes of the source {source.name} are empty",
            ))

        row = await crud_ingestions.get_status(source.agent_id, source.chat_id, source.name) or {}
        _diagnose_source_integrity(source, source_bytes, row, findings)
        _diagnose_page_artifacts(source, row, file_manager, folder, findings, io_errors)

        raw = None
        chunks_read_failed = False
        try:
            raw = await asyncio.to_thread(
                file_manager.read_file, os.path.join(chunks.FOLDER, f"{sha}.json"), folder,
            )
        except FileNotFoundError:
            raw = None
        except OSError as e:
            chunks_read_failed = True
            io_errors.append(f"reading the stored chunks: {e}")
        if raw is None:
            if not chunks_read_failed:
                findings.append(Finding(
                    code="parsing.chunks_missing", severity="error",
                    detail=f"No chunks stored for the source {source.name}",
                ))
            _diagnose_text_integrity(source, [], [], row, findings)
            if io_errors:
                findings.append(Finding(
                    code="parsing.io_error", severity="error",
                    detail=f"Reading the artifacts of {source.name} failed: {io_errors[0]}",
                    count=len(io_errors),
                ))
            findings = await run_diagnosis_hook(cat, PHASE_PARSING_CHUNKING, source, findings)
            return PhaseDiagnosis(
                phase_id=PHASE_PARSING_CHUNKING,
                status="ok" if not findings else "findings",
                findings=tuple(findings),
            )

        payload = json.loads(raw)
        docs = payload.get("docs") or []
        images = payload.get("images") or []

        if not docs:
            findings.append(Finding(
                code="parsing.no_documents", severity="error",
                detail=f"No documents stored for the source {source.name}",
            ))
        else:
            empty = sum(1 for doc in docs if not str(doc.get("page_content") or "").strip())
            if empty:
                findings.append(Finding(
                    code="parsing.empty_chunks",
                    severity="error" if empty == len(docs) else "warning",
                    detail=f"{empty} of {len(docs)} chunks are empty for the source {source.name}",
                    count=empty, expected=len(docs),
                ))

            embedder = await cat.lizard.embedder()
            tokenizer = getattr(embedder, "_estimate_tokens", None) or default_tokenizer
            budget = getattr(embedder, "max_input_tokens", None)
            if budget is None and get_env_bool("CAT_INGESTION_SPLIT_OVERSIZED"):
                budget = embedder_token_budget()
            if budget is not None:
                oversized = sum(
                    1 for doc in docs
                    if tokenizer(str(doc.get("page_content") or "")) > budget
                )
                if oversized:
                    findings.append(Finding(
                        code="parsing.chunk_oversized", severity="warning",
                        detail=f"{oversized} chunks exceed the token budget {budget} for the source {source.name}",
                        count=oversized, expected=budget,
                    ))

            _diagnose_chunk_quality(source, docs, tokenizer, _active_chunk_overlap(cat), findings)
            _diagnose_content_quality(source, docs, tokenizer, findings)

            missing_metadata = sum(
                1 for doc in docs
                if not (doc.get("metadata") or {}).get("source")
                or not (doc.get("metadata") or {}).get("hash")
            )
            if missing_metadata:
                findings.append(Finding(
                    code="parsing.metadata_missing", severity="error",
                    detail=f"{missing_metadata} chunks lack source or hash metadata for the source {source.name}",
                    count=missing_metadata, expected=len(docs),
                ))

            leaked = sum(1 for doc in docs if _has_image_payload(doc.get("metadata")))
            if leaked:
                findings.append(Finding(
                    code="parsing.image_payload_leak", severity="error",
                    detail=f"{leaked} chunks carry image_base64 in their metadata for the source {source.name}",
                    count=leaked,
                ))

            stored_hash = next(
                (
                    (doc.get("metadata") or {}).get("hash")
                    for doc in docs
                    if (doc.get("metadata") or {}).get("hash")
                ),
                None,
            )
            if source_bytes is not None and stored_hash:
                actual_hash = hashlib.sha256(source_bytes).hexdigest()
                if actual_hash != stored_hash:
                    findings.append(Finding(
                        code="parsing.hash_drift", severity="warning",
                        detail=f"The stored hash of the source {source.name} does not match its bytes",
                    ))

        _diagnose_text_integrity(source, docs, images, row, findings)

        stored_images = None
        try:
            stored_images = await asyncio.to_thread(chunks._stored, file_manager, folder, source.name)
        except FileNotFoundError:
            stored_images = []
        except OSError as e:
            io_errors.append(f"listing the stored images: {e}")
        if stored_images is not None and len(images) != len(stored_images):
            findings.append(Finding(
                code="parsing.image_count_mismatch", severity="error",
                detail=(
                    f"The source {source.name} references {len(images)} images but "
                    f"{len(stored_images)} image files are stored"
                ),
                count=len(images), expected=len(stored_images),
            ))

        missing_images = 0
        for index in range(len(images)):
            try:
                data = await asyncio.to_thread(
                    file_manager.read_file, os.path.join(chunks.FOLDER, f"{sha}.img{index}"), folder,
                )
            except FileNotFoundError:
                data = None
            except OSError as e:
                io_errors.append(f"reading image {index}: {e}")
                continue
            if data is None:
                missing_images += 1
        if missing_images:
            findings.append(Finding(
                code="parsing.image_file_missing", severity="error",
                detail=f"{missing_images} referenced image files are missing for the source {source.name}",
                count=missing_images, expected=len(images),
            ))

        if io_errors:
            findings.append(Finding(
                code="parsing.io_error", severity="error",
                detail=f"Reading the artifacts of {source.name} failed: {io_errors[0]}",
                count=len(io_errors),
            ))

        findings = await run_diagnosis_hook(cat, PHASE_PARSING_CHUNKING, source, findings)
        return PhaseDiagnosis(
            phase_id=PHASE_PARSING_CHUNKING,
            status="ok" if not findings else "findings",
            findings=tuple(findings),
        )

    async def diagnose_embedding(self, source: IngestionSource, cat) -> PhaseDiagnosis:
        """Diagnose the artifacts of the ``embedding`` phase for a source (read-only).

        Reads the stored chunks (never ``read_chunks``), the active embedder and the source's points without writing
        anything; fires the diagnostic hook for non-phase producers and returns the findings."""
        file_manager = cat.file_manager
        folder = chunks.owner_folder(source.agent_id, source.chat_id)
        sha = chunks.source_id(source.name)
        findings: List[Finding] = []

        embedder = await cat.lizard.embedder()
        embedder_size = await embedding_size(embedder)
        embedder_name = getattr(embedder, "name", None) or embedder.__class__.__name__
        split_enabled = get_env_bool("CAT_INGESTION_SPLIT_OVERSIZED")
        tokenizer = getattr(embedder, "_estimate_tokens", None) or default_tokenizer

        raw = await asyncio.to_thread(
            file_manager.read_file, os.path.join(chunks.FOLDER, f"{sha}.json"), folder,
        )
        expected: int | None = None
        docs: List[Document] = []
        if raw is not None:
            payload = json.loads(raw)
            docs = [Document(**doc) for doc in (payload.get("docs") or [])]
            if split_enabled:
                total_chars = sum(len(doc.page_content or "") for doc in docs)
                if total_chars <= DOCTOR_MAX_SPLIT_CHARS:
                    docs = await asyncio.to_thread(
                        split_oversized, docs, embedder_token_budget(), tokenizer,
                    )
                    expected = len(docs)
                else:
                    log.info(
                        f"Doctor: skipping the oversized split for {source.name}: "
                        f"{total_chars} chars exceed CAT_DOCTOR_MAX_SPLIT_CHARS={DOCTOR_MAX_SPLIT_CHARS}"
                    )
            else:
                expected = len(docs)
        stored_hash = next(
            (
                (doc.metadata or {}).get("hash")
                for doc in docs
                if (doc.metadata or {}).get("hash")
            ),
            None,
        )

        row = await crud_ingestions.get_status(source.agent_id, source.chat_id, source.name) or {}
        row_embedder = row.get("embedder_name")
        if row_embedder and row_embedder != embedder_name:
            findings.append(Finding(
                code="embedding.embedder_drift", severity="warning",
                detail=(
                    f"The source {source.name} was embedded with {row_embedder!r} "
                    f"but the active embedder is {embedder_name!r}"
                ),
            ))

        collection = self._collection(source.chat_id)
        handler = cat.vector_memory_handler
        provider = getattr(handler, "diagnose_source_points", None)
        if provider is not None:
            try:
                raw_findings = await provider(collection, source.name, source.chat_id)
            except Exception as e:  # noqa: BLE001 - a store failure is a finding, not a crash
                findings.append(Finding(
                    code="embedding.store_unavailable", severity="error",
                    detail=f"Cannot read the points of the source {source.name}: {e}",
                ))
            else:
                for item in raw_findings or []:
                    if isinstance(item, Finding):
                        findings.append(item)
                    else:
                        findings.append(Finding(
                            code=item["code"],
                            severity=item["severity"],
                            detail=item.get("detail", ""),
                            count=item.get("count"),
                            expected=item.get("expected"),
                        ))
        else:
            try:
                points, next_offset = await handler.get_all_tenant_points(
                    collection, metadata=self._source_filter(source), with_vectors=True,
                    limit=DOCTOR_MAX_POINTS,
                )
            except Exception as e:  # noqa: BLE001 - a store failure is a finding, not a crash
                findings.append(Finding(
                    code="embedding.store_unavailable", severity="error",
                    detail=f"Cannot read the points of the source {source.name}: {e}",
                ))
            else:
                if next_offset is not None:
                    findings.append(Finding(
                        code="diagnostic.points_truncated", severity="info",
                        detail=(
                            f"The point read of the source {source.name} hit the limit "
                            f"{DOCTOR_MAX_POINTS}; more points exist"
                        ),
                        count=DOCTOR_MAX_POINTS,
                    ))
                chunk_points = [
                    point for point in (points or [])
                    if is_chunk_point((point.payload or {}).get("metadata") or {})
                ]
                findings.extend(await asyncio.to_thread(
                    self._diagnose_embedding_points,
                    source, chunk_points, expected, embedder_size, embedder, split_enabled, tokenizer,
                    stored_hash,
                ))

        probe: Callable[[str], Awaitable[Any]] | None = getattr(handler, "diagnose_collection", None)
        if probe is not None:
            try:
                collection_info = await probe(collection)
            except Exception as e:  # noqa: BLE001 - a store failure is a finding, not a crash
                findings.append(Finding(
                    code="embedding.store_unavailable", severity="error",
                    detail=f"Cannot inspect the collection {collection} of the source {source.name}: {e}",
                ))
            else:
                if collection_info:
                    dimensions = collection_info.get("dimensions")
                    if dimensions is not None and dimensions != embedder_size:
                        findings.append(Finding(
                            code="embedding.collection_dim_mismatch", severity="error",
                            detail=(
                                f"The collection {collection} has dimension {dimensions} "
                                f"but the active embedder size is {embedder_size}"
                            ),
                            count=dimensions, expected=embedder_size,
                        ))
                    distance = collection_info.get("distance")
                    expected_distance = getattr(getattr(handler, "Distance", None), "COSINE", "Cosine")
                    distance_name = getattr(distance, "value", distance)
                    expected_distance_name = getattr(expected_distance, "value", expected_distance)
                    if distance is not None and distance_name != expected_distance_name:
                        findings.append(Finding(
                            code="embedding.collection_metric", severity="warning",
                            detail=(
                                f"The collection {collection} uses distance {distance_name!r} "
                                f"instead of {expected_distance_name!r}"
                            ),
                        ))

        findings = await run_diagnosis_hook(cat, PHASE_EMBEDDING, source, findings)
        return PhaseDiagnosis(
            phase_id=PHASE_EMBEDDING,
            status="ok" if not findings else "findings",
            findings=tuple(findings),
        )

    def _diagnose_embedding_points(
        self,
        source: IngestionSource,
        points: List[Record],
        expected: int | None,
        embedder_size: int,
        embedder,
        split_enabled: bool,
        tokenizer: Callable[[str], int],
        stored_hash: str | None = None,
    ) -> List[Finding]:
        """The findings of the text points of a source: presence, vectors, ids, budget and expected count."""
        findings: List[Finding] = []
        if not points:
            findings.append(Finding(
                code="embedding.points_missing", severity="error",
                detail=f"No chunk points stored for the source {source.name}",
            ))
        else:
            missing = 0
            dim_mismatch = 0
            invalid = 0
            for point in points:
                vector = point.vector
                if not vector:
                    missing += 1
                    continue
                if isinstance(vector, (list, tuple)):
                    if len(vector) != embedder_size:
                        dim_mismatch += 1
                    if all(v == 0 for v in vector) or any(
                        isinstance(v, float) and (math.isnan(v) or math.isinf(v)) for v in vector
                    ):
                        invalid += 1
                else:
                    invalid += 1
            if missing:
                findings.append(Finding(
                    code="embedding.vector_missing", severity="error",
                    detail=f"{missing} points have no vector for the source {source.name}",
                    count=missing, expected=len(points),
                ))
            if dim_mismatch:
                findings.append(Finding(
                    code="embedding.vector_dim_mismatch", severity="error",
                    detail=(
                        f"{dim_mismatch} points have a vector dimension different from "
                        f"{embedder_size} for the source {source.name}"
                    ),
                    count=dim_mismatch, expected=embedder_size,
                ))
            if invalid:
                findings.append(Finding(
                    code="embedding.vector_invalid", severity="error",
                    detail=f"{invalid} points have an invalid vector for the source {source.name}",
                    count=invalid, expected=len(points),
                ))

            ids = [point.id for point in points]
            duplicates = len(ids) - len(set(ids))
            if duplicates:
                findings.append(Finding(
                    code="embedding.duplicate_point_ids", severity="error",
                    detail=f"{duplicates} duplicate point ids for the source {source.name}",
                    count=duplicates, expected=len(ids),
                ))

            lengths = [
                len(point.vector) for point in points
                if isinstance(point.vector, (list, tuple)) and point.vector
            ]
            if len(set(lengths)) > 1:
                length_counts: Dict[int, int] = {}
                for length in lengths:
                    length_counts[length] = length_counts.get(length, 0) + 1
                majority = max(length_counts, key=lambda length: length_counts[length])
                minority = sum(1 for length in lengths if length != majority)
                findings.append(Finding(
                    code="embedding.mixed_dimensions", severity="error",
                    detail=(
                        f"The source {source.name} has mixed vector dimensions among its chunk points: "
                        f"{', '.join(str(length) for length in sorted(length_counts))}"
                    ),
                    count=minority, expected=len(lengths),
                ))

            vector_hashes: Dict[str, int] = {}
            seen_ids: set[int | str] = set()
            hashed_points = 0
            for point in points:
                if point.id in seen_ids:
                    continue
                seen_ids.add(point.id)
                vector = point.vector
                if not isinstance(vector, (list, tuple)) or not vector:
                    continue
                digest = hashlib.sha256(
                    json.dumps(list(vector), separators=(",", ":")).encode()
                ).hexdigest()
                vector_hashes[digest] = vector_hashes.get(digest, 0) + 1
                hashed_points += 1
            duplicate_points = sum(count for count in vector_hashes.values() if count > 1)
            if hashed_points and duplicate_points / hashed_points > DOCTOR_DUP_VECTOR_RATIO:
                findings.append(Finding(
                    code="embedding.duplicate_vectors", severity="warning",
                    detail=(
                        f"{duplicate_points} of {hashed_points} chunk points of {source.name} "
                        f"share identical vectors (ratio above {DOCTOR_DUP_VECTOR_RATIO})"
                    ),
                    count=duplicate_points, expected=hashed_points,
                ))

            if stored_hash:
                stale = 0
                for point in points:
                    metadata = (point.payload or {}).get("metadata") or {}
                    point_hash = metadata.get("hash")
                    if point_hash and point_hash != stored_hash:
                        stale += 1
                if stale:
                    findings.append(Finding(
                        code="embedding.stale_points", severity="error",
                        detail=(
                            f"{stale} chunk points of {source.name} carry a hash different from "
                            f"the stored source hash"
                        ),
                        count=stale, expected=len(points),
                    ))

            budget = getattr(embedder, "max_input_tokens", None)
            if budget is None and split_enabled:
                budget = embedder_token_budget()
            if budget is not None:
                over = sum(
                    1 for point in points
                    if tokenizer(str((point.payload or {}).get("page_content") or "")) > budget
                )
                if over:
                    findings.append(Finding(
                        code="embedding.chunk_over_budget", severity="warning",
                        detail=f"{over} points exceed the token budget {budget} for the source {source.name}",
                        count=over, expected=budget,
                    ))

        if expected is not None and len(points) != expected:
            findings.append(Finding(
                code="embedding.text_points_count_mismatch", severity="warning",
                detail=(
                    f"The source {source.name} has {len(points)} text points "
                    f"but {expected} chunks are expected"
                ),
                count=len(points), expected=expected,
            ))
        return findings

    async def run_embedding(self, source: IngestionSource, cat) -> PhaseResult:
        """The ``embedding`` phase: embed the stored chunks and replace the points of the source with the new ones
        (bounded to CAT_INGESTION_MAX_CONCURRENCY, as the parsing)."""
        async with _ingestion_guard(_get_ingestion_semaphore()):
            return await self._embedding(source)

    async def _embedding(self, source: IngestionSource) -> PhaseResult:
        file_manager = self.cat.file_manager
        pending = getattr(self, "_pending_chunks", None)
        if pending and pending[0] == source.name:
            _, docs, images, _ = pending
        else:
            try:
                docs, images = await asyncio.to_thread(
                    chunks.read_chunks_payload, file_manager, source.agent_id, source.chat_id, source.name,
                )
            except FileNotFoundError as e:
                return PhaseResult(status="error", reason=str(e))
        row = await crud_ingestions.get_status(source.agent_id, source.chat_id, source.name) or {}
        file_hash = next((d.metadata.get("hash") for d in docs if d.metadata.get("hash")), None)
        # The source bytes are only needed when the source itself is an image (the multimodal plugin embeds the whole
        # image): read them lazily, never keep them in memory for the other sources.
        source_bytes = None
        if images and (mimetypes.guess_type(source.name)[0] or "").startswith("image/"):
            source_bytes = await asyncio.to_thread(
                chunks.read_source_bytes, file_manager, source.agent_id, source.chat_id, source.name,
            )

        # replace the points of the source: the new ones are written batch by batch, then the old ones go (no moment
        # without the source). Only the ids and lightweight hook points are kept in memory, never the vectors.
        collection = self._collection(source.chat_id)
        handler = self.cat.vector_memory_handler
        new_ids: set = set()
        hook_points: List[PointStruct] = []
        stored = 0
        async for batch in self._iter_embed_document_batches(
            docs, source.name, row.get("metadata") or {}, file_hash, images, source_bytes, source.chat_id,
        ):
            await handler.add_points_to_tenant(collection_name=collection, points=batch)
            stored += len(batch)
            for point in batch:
                new_ids.add(point_id_key(point.id))
                hook_points.append(PointStruct(id=point.id, payload=point.payload, vector=[]))
        if not stored:
            return PhaseResult(status="error", reason=f"Nothing to embed in the source '{source.name}'.")

        # Page the old points and collect the stale ids BEFORE deleting: the GraphRAG handler's offset is a numeric
        # skip, so deleting while paging would shift the rows and skip points.
        page_size = point_batch_size()
        stale_ids: List = []
        offset = None
        while True:
            old, next_offset = await handler.get_all_tenant_points(
                collection, metadata=self._source_filter(source), with_vectors=False,
                limit=page_size, offset=offset,
            )
            stale_ids.extend(p.id for p in old or [] if point_id_key(p.id) not in new_ids)
            if next_offset is None:
                break
            offset = next_offset
        for start in range(0, len(stale_ids), page_size):
            await handler.delete_tenant_points_by_ids(collection, stale_ids[start:start + page_size])

        # The optional finalizer of the vector handler (GraphRAG): build the derived structure graph ONCE after every
        # batch is stored and the stale points are gone, instead of on every embedding batch.
        finalize: Any = getattr(handler, "finalize_source_graph", None)
        if callable(finalize):
            await finalize(collection_name=collection, source=source.name, chat_id=source.chat_id)

        await self._stored_points_hook(source.name, hook_points)
        return PhaseResult(status="done", processed=stored)

    async def delete_embedding(self, source: IngestionSource, cat) -> None:
        await self.cat.vector_memory_handler.delete_tenant_points(
            self._collection(source.chat_id), self._source_filter(source),
        )

    async def _resolve_source_bytes(
        self, file: str | BytesIO, filename: str, content_type: str | None
    ) -> Tuple[str | None, bytes | None, str | None, bool]:
        """Resolve the source bytes of an incoming file WITHOUT parsing it.

        This method takes a file either from a Python script, from the `/rabbithole/` or `/rabbithole/web` endpoints,
        and resolves its source name, raw bytes and content type. It does NOT parse or chunk the content: that is
        the responsibility of ``_parse_to_docs``. Resolving the bytes first allows ``ingest_file`` to persist the
        file to the file manager before the (potentially long) parse step, so a container restart during ingestion
        does not lose the uploaded file.

        Args:
            file (str | BytesIO): The file can be either a string path if loaded programmatically, a `BytesIO` if coming from the `/rabbithole/` endpoint, or a URL if coming from the `/rabbithole/web` endpoint.
            filename (str): The filename of the file to be ingested.
            content_type (str): The content type of the file. If not provided, it will be guessed based on the file extension.

        Returns:
            (source, file_bytes, content_type, is_url): Tuple[str | None, bytes | None, str | None, bool].
                The file name, the file content in bytes, the content type and a boolean indicating if the file
                was loaded from a URL. On a failed URL download both ``source`` and ``file_bytes`` are ``None``.
        """
        if not isinstance(file, BytesIO) and not isinstance(file, str):
            raise ValueError(f"{type(file)} is not a valid type.")

        if isinstance(file, BytesIO):
            # Get the source of UploadFile, file bytes and whether it's a URL
            return _sanitize_filename(filename), file.read(), content_type, False
        if fnc_is_url(file):
            try:
                await self._ingestion_url_downloading(file)
                # Make a request with a fake browser name - use async httpx
                async with AsyncClient() as client:
                    response = await client.get(file, headers={"User-Agent": "Magic Browser"})
                    response.raise_for_status()
                    # Define mime type and source of url
                    # Add fallback for empty/None content_type
                    ct = response.headers.get(
                        "Content-Type", "text/html" if file.startswith("http") else "text/plain"
                    ).split(";")[0]
                    # Get binary content of url
                    content = response.content
                await self._ingestion_url_downloaded(file)
                return file, content, ct, True
            except Exception as e:
                log.error(f"Agent id: {self.cat.agent_key}. Error: {e}")
                return None, None, content_type, True
        # Get file bytes - use async file reading
        fb = await asyncio.to_thread(lambda: open(file, "rb").read())  # type: ignore[union-attr]
        return _sanitize_filename(os.path.basename(file)), fb, mimetypes.guess_type(file)[0], False  # type: ignore[return-value]

    async def _parse_to_docs(
        self, source: str, file_bytes: bytes, content_type: str | None,
        transaction: chunks.ArtifactTransaction | None = None,
    ) -> Tuple[List[Document], List[Dict]]:
        """Parse resolved source bytes into Langchain `Document` chunks.

        This method takes the source name and raw bytes resolved by ``_resolve_source_bytes``, parses the content
        with the MIME-type based parser, propagates the source to every parsed document, collects the images
        extracted by multimodal parsers (if a multimodal embedder is active) and splits the documents in chunks.

        For PDFs whose final handler implements the page-streaming protocol, the source is parsed one page at a time:
        each one-page PDF is staged in ``transaction``, each image is staged immediately, only text Documents are
        reconstructed and passed to the chunker, and the returned image entries carry no bytes/base64.

        Args:
            source (str): The source name of the file to be ingested.
            file_bytes (bytes): The raw bytes of the file to be ingested.
            content_type (str | None): The content type of the file.
            transaction (chunks.ArtifactTransaction | None): The staging transaction for page/image artifacts.

        Returns:
            Tuple[List[Document], List[Dict]]: The list of chunked Langchain `Document` and the list of images
                extracted by multimodal parsers (empty for text-only embedders).
        """
        fh = await self.cat.file_handlers()
        content_type = _sniff_content_type(content_type, file_bytes)
        log.debug(f"Attempting to parse source: {source}. Detected MIME type: {content_type}. Available handlers: {list(fh.keys())}")
        await self._send_notification_message("I'm parsing the content. Big content could require some minutes...")

        normalized_content_type = normalize_content_type(content_type)
        provider = (
            resolve_pdf_page_provider(fh, normalized_content_type)
            if normalized_content_type == PDF_MIMETYPE
            else None
        )
        if provider is not None:
            return await self._parse_pdf_streaming(source, file_bytes, provider, transaction)

        if is_convertible_mimetype(content_type):
            return await self._parse_converted_source(source, file_bytes, content_type, fh, transaction)

        return await self._parse_original_source(source, file_bytes, content_type, fh)

    async def _parse_original_source(
        self, source: str, file_bytes: bytes, content_type: str | None, file_handlers: Dict[str, Any],
    ) -> Tuple[List[Document], List[Dict]]:
        """Parse the source with its own MIME handler (no conversion), collect images, strip payloads and split."""
        # Load the bytes in the Blob schema and parse the content. Parser based on the mime type.
        # The parser is CPU/IO-bound (e.g. PyMuPDF on a large PDF): run it off the event loop.
        super_docs = await run_in_ingestion_executor(
            lambda: MimeTypeBasedParser(handlers=file_handlers).parse(
                Blob(data=file_bytes, mimetype=content_type).from_data(
                    data=file_bytes, mime_type=content_type, path=source,
                )
            )
        )

        # Propagate the source to every parsed document BEFORE chunking, so that
        # hooks such as `before_rabbithole_splits_documents` can rely on it
        # (metadata['source'] is otherwise only added later, in store_documents).
        # setdefault preserves a more specific source set by the parser itself.
        for doc in super_docs:
            if isinstance(doc.metadata, dict):
                doc.metadata.setdefault("source", source)

        # Collect the images extracted by multimodal parsers (if a multimodal embedder is
        # active) BEFORE chunking: the chunkers may drop or alter the metadata that carries
        # the image payload (e.g. PLUS SemanticChunker discards metadata, _merge_short_chunks
        # keeps only the first chunk's metadata). A multimodal plugin owns the extraction AND
        # strips the transient image_base64 from the docs; with no plugin the no-op returns []
        # (upstream parity: no image handling).
        images = await self.cat.plugin_manager.execute_hook(
            "rabbithole_collects_document_images", [], super_docs, caller=self._resolve_caller(False),
        ) or []

        # The hook dispatcher deep-copies its arguments, so a plugin stripping the transient
        # image payload only mutates its own copy. Strip it from the core's own documents
        # here (right after the hook, before chunking) so it never reaches the chunker, the
        # vector DB metadata or the LLM context on recall. The collected images are kept.
        _strip_image_payload(super_docs)

        # Split
        await self._send_notification_message("Parsing completed. Now let's go with reading process...")
        docs = await self._split_text(docs=super_docs)
        return docs, images

    async def _parse_converted_source(
        self, source: str, file_bytes: bytes, content_type: str, file_handlers: Dict[str, Any],
        transaction: chunks.ArtifactTransaction | None,
    ) -> Tuple[List[Document], List[Dict]]:
        """Convert an approved non-PDF source to a temporary PDF and parse/stream it, deleting the workdir."""
        with tempfile.TemporaryDirectory(prefix="cat-pdf-convert-") as tmp:
            workdir = Path(tmp)
            blob = Blob.from_data(data=file_bytes, mime_type=content_type, path=source)
            converted = await self.cat.plugin_manager.execute_hook(
                "rabbithole_converts_source_to_pdf", blob, workdir, caller=self._resolve_caller(False),
            )
            converted_path = _converted_pdf_path(converted, workdir, source)
            if converted_path is None:
                return await self._parse_original_source(source, file_bytes, content_type, file_handlers)
            if is_image_mimetype(content_type) or keeps_original_parser(content_type):
                await self._stage_pdf_artifacts(converted_path, source, transaction)
                return await self._parse_original_source(source, file_bytes, content_type, file_handlers)
            provider = resolve_pdf_page_provider(file_handlers, PDF_MIMETYPE)
            if provider is None:
                raise RuntimeError(
                    f"Cannot parse the converted PDF of {source}: no PDF page-streaming provider is registered"
                )
            return await self._parse_pdf_streaming(
                source, converted_path, provider, transaction,
                presentation=is_presentation_mimetype(content_type),
            )

    async def _stage_pdf_artifacts(
        self, pdf_path: Path, source: str, transaction: chunks.ArtifactTransaction | None,
    ) -> None:
        """Stage the page PDF artifacts of a converted document without parsing its text/images."""
        sink = transaction if transaction is not None else _NullPageSink()
        on_progress = getattr(transaction, "on_progress", None) if transaction is not None else None
        await run_in_ingestion_executor(
            lambda: list(stream_pdf_pages(
                pdf_path, _NoopPdfProvider(), sink, metadata={"source": source}, on_progress=on_progress,
            ))
        )

    async def _parse_pdf_streaming(
        self, source: str, pdf_source: bytes | str | os.PathLike[str], provider,
        transaction: chunks.ArtifactTransaction | None, *, presentation: bool = False,
    ) -> Tuple[List[Document], List[Dict]]:
        """Parse a PDF page by page, staging pages/images and chunking only reconstructed text Documents."""
        page_docs, images = await run_in_ingestion_executor(
            _stream_pdf_documents, source, pdf_source, provider, transaction,
        )
        options = provider.pdf_streaming_options()
        finalize = getattr(provider, "finalize_pdf_documents", None)
        if callable(finalize):
            finalized = await run_in_ingestion_executor(finalize, page_docs)
            if finalized is not None:
                page_docs = finalized
        if presentation:
            _apply_slide_metadata(page_docs)
            # A converted presentation keeps one Document per page: joining pages in single mode would lose the
            # slide boundaries the chunkers rely on (and map every chunk to the first slide).
            reconstructed = (
                reconstruct_pdf_documents(page_docs, options, {"source": source})
                if options.mode == "page" else list(page_docs)
            )
            _apply_slide_metadata(reconstructed)
        else:
            reconstructed = reconstruct_pdf_documents(page_docs, options, {"source": source})
        for doc in reconstructed:
            if isinstance(doc.metadata, dict):
                doc.metadata.setdefault("source", source)
        _strip_image_payload(reconstructed)
        text_docs = [doc for doc in reconstructed if _is_text_document(doc)]
        await self._send_notification_message("Parsing completed. Now let's go with reading process...")
        docs = await self._split_text(docs=text_docs)
        return docs, images

    async def _prepare_documents(
        self, docs: List[Document], source: str, file_hash: str | None, metadata: Dict, chat_id: str | None,
    ) -> List[Document]:
        """Add the metadata to the chunks (the custom ones, then source, when, hash and the chat), normalize the page
        metadata and pass them to the ``before_rabbithole_stores_documents`` hook, once per ingestion of the source.
        ``when`` is the same for every chunk of the ingestion."""
        when = time.time()
        for doc in docs:
            # Drop the transient parser image payload, if any: images are embedded and
            # saved as files separately, so their content must never reach the vector
            # DB metadata (and from there the LLM context on recall). This also covers
            # direct callers that pass documents still carrying image_base64.
            _strip_image_payload([doc])
            doc.metadata = (
                    doc.metadata
                    | metadata
                    | {"source": source, "when": when, "hash": file_hash}
                    | ({"chat_id": chat_id} if chat_id is not None else {})
            )
            normalize_page_metadata(doc.metadata)

        # hook the docs before they are stored in the vector memory
        return await self.cat.plugin_manager.execute_hook(
            "before_rabbithole_stores_documents", docs, caller=self._resolve_caller(False),
        )

    async def _iter_embed_document_batches(
        self,
        docs: List[Document],
        source: str,
        metadata: Dict,
        file_hash: str | None,
        images: List[Dict] | None,
        source_bytes: bytes | None,
        chat_id: str | None,
    ) -> AsyncIterator[List[PointStruct]]:
        """Yield the points of the chunks (and of the images, built by the plugins) in bounded batches.

        The chunks are finalized and split once on the full list, then embedded in batches of at most
        ``embed_batch_size()`` texts, each batch built 1:1 with the stored points in input order. After the text
        batches, the multimodal plugin builds the image points once (``rabbithole_stores_image_points``) and they are
        yielded in slices of ``embed_batch_size()``. ``images`` entries may carry ``image_bytes`` (direct callers such
        as ``store_documents``) or be reference entries (metadata only, no bytes/base64) for every source: the
        multimodal plugin reads each image from ``.rabbithole`` one at a time when the bytes are absent."""
        plugin_manager = self.cat.plugin_manager

        # Finalize the document list so no chunk exceeds the active embedder's max_input_tokens, right before the
        # embedding (it depends on the embedder): the actual split is owned by a plugin through the
        # finalize_oversized_chunks hook; the default no-op preserves the upstream behavior (no token-budget split).
        try:
            docs = await plugin_manager.execute_hook("finalize_oversized_chunks", docs, caller=self._resolve_caller(True))
        except Exception as e:
            # Log error but don't fail the entire process
            log.warning(f"Failed to finalize oversized chunks: {e}. Proceeding with original chunks.")

        log.info(f"Agent id: {self.cat.agent_key}. Preparing to memorize {len(docs)} vectors for {source}.")
        embedder = await self.cat.lizard.embedder()

        # Opt-in token-budget split, after the plugin hook above and right before embedding: the tokenizer depends on
        # the embedder. Idempotent, so a re-embedding (e.g. after a change of embedder) is harmless.
        if get_env_bool("CAT_INGESTION_SPLIT_OVERSIZED"):
            budget = embedder_token_budget()
            docs = await asyncio.to_thread(
                split_oversized, docs, budget, getattr(embedder, "_estimate_tokens", None),
            )

        # embed the non-empty docs, 1:1 with the stored points, in bounded batches
        valid_documents = list(filter(lambda doc_: doc_.page_content.strip(), docs))
        batch_size = embed_batch_size()
        for start in range(0, len(valid_documents), batch_size):
            batch_docs = valid_documents[start:start + batch_size]
            storing_vectors = await run_in_ingestion_executor(
                lambda batch_docs=batch_docs: embedder.embed_documents([doc_.page_content for doc_ in batch_docs])
            )
            batch = [PointStruct(
                id=uuid.uuid4().hex,
                payload=doc.model_dump(),
                vector=vector,
            ) for doc, vector in zip(batch_docs, storing_vectors)]
            if batch:
                yield batch

        # If a multimodal plugin collected images for this source, let it build the image
        # points (embed_images + save_file + PointStruct metadata): the core only appends
        # them to the same collection. With no plugin the no-op returns [] (upstream parity:
        # no image points).
        if images:
            image_points = await plugin_manager.execute_hook(
                "rabbithole_stores_image_points",
                [], images, source, source_bytes, metadata, file_hash, chat_id,
                caller=self._resolve_caller(True),
            )
            image_points = image_points or []
            for start in range(0, len(image_points), batch_size):
                yield image_points[start:start + batch_size]

    async def _embed_documents(
        self,
        docs: List[Document],
        source: str,
        metadata: Dict,
        file_hash: str | None,
        images: List[Dict] | None,
        source_bytes: bytes | None,
        chat_id: str | None,
    ) -> List[PointStruct]:
        """The points of the chunks (and of the images, built by the plugins), embedded with the active embedder.

        Collects every batch of ``_iter_embed_document_batches`` into one list (used by ``store_documents``, which
        writes them in one call). ``images`` holds reference-based entries: non-PDF entries may carry ``image_bytes``;
        streaming PDF entries carry only metadata (no bytes/base64) and the multimodal plugin reads each image from
        ``.rabbithole`` one at a time."""
        points: List[PointStruct] = []
        async for batch in self._iter_embed_document_batches(
            docs, source, metadata, file_hash, images, source_bytes, chat_id,
        ):
            points.extend(batch)
        return points

    async def store_documents(
        self,
        docs: List[Document],
        source: str,
        file_hash: str | None = None,
        metadata: Dict | None = None,
        images: List[Dict] | None = None,
        source_bytes: bytes | None = None,
    ) -> List[PointStruct]:
        """Add documents to the Cat's declarative memory (or to the episodic memory of the chat), in one step.

        The ingestion of a source goes through the phases (see ``ingest_file``); this method is for the callers that
        hold their documents already. It adds the metadata (the custom ones, the source, the timestamp of insertion,
        the hash and the chat), runs ``before_rabbithole_stores_documents``, embeds the documents and, if a multimodal
        plugin collected images, lets it build their points; then it adds every point to the collection.

        Args:
            docs (List[Document]): List of Langchain `Document` to be inserted in the Cat's declarative memory.
            source (str): Source name to be added as a metadata. It can be a file name or an URL.
            file_hash (str | None): Optional hash of the source to be added as a metadata.
            metadata (Dict | None): Optional metadata to be stored with each chunk.
            images (List[Dict] | None): Optional images extracted by multimodal parsers. Each entry may carry
                ``image_bytes``/``image_base64`` (non-PDF path) or be a reference entry read one image at a time from
                ``.rabbithole`` (the stored chunks path).
            source_bytes (bytes | None): Optional raw bytes of the ingested source file. Used when the source
                itself is an image: the file is embedded as a single whole-image point instead of the parser
                sub-crops, and no derived file is created.

        Returns:
            stored_points (List[PointStruct]): List of points stored (text chunks and, if any, image points).

        See Also:
            before_rabbithole_stores_documents
        """
        metadata = metadata or {}
        chat_id = self.stray.id if self.stray else None
        docs = await self._prepare_documents(docs, source, file_hash, metadata, chat_id)
        points = await self._embed_documents(docs, source, metadata, file_hash, images, source_bytes, chat_id)
        await self.cat.vector_memory_handler.add_points_to_tenant(
            collection_name=self._collection(chat_id), points=points,
        )
        return points

    async def _split_text(self, docs: List[Document]):
        """Split LangChain documents in chunks.

        This method splits the incoming documents in chunks. Other two hooks are available to edit the
        documents before and after the split step.

        Args:
            docs (List[Document]): Content of the loaded file.

        Returns:
            docs (List[Document]): List of split Langchain `Document`.

        See Also:
            before_rabbithole_splits_documents

        Notes
        -----
        The default behavior splits the content and executes the hooks, before the splitting.
        `before_rabbithole_splits_documents` hook returns the original input without any modification.
        """
        plugin_manager = self.cat.plugin_manager

        # do something on the docs before they are split
        docs = await plugin_manager.execute_hook(
            "before_rabbithole_splits_documents", docs, caller=self._resolve_caller(False),
        )

        # Resolve the embedder of an embedded chunker on the main loop: its async Redis client is bound to this loop,
        # so awaiting _ensure_embedder inside the ingestion thread's new loop would fail with a cross-loop error.
        ensure_embedder = getattr(self.cat.chunker, "_ensure_embedder", None)
        if callable(ensure_embedder):
            await ensure_embedder()

        # split docs and join each short chunk with the previous one, instead of deleting them:
        # both are CPU-bound, so run them off the event loop on the ingestion lane
        def split_and_merge() -> List[Document]:
            split_docs = asyncio.run(self.cat.chunker.split_documents(docs))
            try:
                return self._merge_short_chunks(split_docs, self.cat.chunker)
            except Exception as e:
                # Log error but don't fail the entire process
                log.warning(f"Error merging short chunks: {e}. Proceeding with original chunks.")
                return split_docs

        return await run_in_ingestion_executor(split_and_merge)

    def _merge_short_chunks(self, docs: List[Document], chunker: BaseChunker) -> List[Document]:
        """Safely merge short chunks with adjacent ones.

        Args:
            docs: List of documents to process
            chunker: The chunker instance for configuration

        Returns:
            List of documents with short chunks merged
        """
        def should_merge_chunk() -> bool:
            """Determine if a chunk should be merged."""
            return (
                    min_chunk_size > len(current_content) > 0 and  # Don't merge empty content
                    len(merged_docs) > 0  # Need previous chunk to merge with
            )

        def can_safely_merge(prev_doc: Document) -> bool:
            """Check if two documents can be safely merged.

            Never across slides: a presentation chunk must keep one exact `slide` (chunks without
            `slide`, on either side, are compared as None, so plain documents merge as before).
            """
            if prev_doc.metadata.get("slide") != current_doc.metadata.get("slide"):
                return False
            potential_size = len(prev_doc.page_content) + len(current_doc.page_content) + 2
            return potential_size <= max_merge_size

        if not docs:
            return docs

        # Get configuration with safe defaults
        chunk_size = getattr(chunker.splitter, "chunk_size", getattr(chunker.splitter, "max_chunk_size", 1000))
        chunk_overlap = getattr(chunker.splitter, "chunk_overlap", 100)

        # Conservative thresholds
        min_chunk_size = max(50, chunk_size // 20)  # At least 50 chars
        max_merge_size = chunk_size + chunk_overlap  # Respect splitter's intended size

        merged_docs: list = []  # type: ignore[var-annotated]
        i = 0

        while i < len(docs):
            current_doc = docs[i]
            current_content = current_doc.page_content.strip()

            # Check if this chunk should be merged
            if should_merge_chunk() and can_safely_merge(merged_docs[-1]):
                try:
                    merged_docs[-1] = self._create_merged_document(merged_docs[-1], current_doc)
                except Exception:
                    # If merge fails, keep both documents separate
                    merged_docs.append(current_doc)
            else:
                merged_docs.append(current_doc)

            i += 1

        return merged_docs

    def _create_merged_document(self, prev_doc: Document, current_doc: Document) -> Document:
        """Create a new merged document safely."""
        # Merge content with clear separator
        merged_content = prev_doc.page_content.rstrip() + "\n\n" + current_doc.page_content.lstrip()

        # Merge metadata - since source is the same, we can safely combine
        merged_metadata = prev_doc.metadata.copy()
        prev_range = page_range_from_metadata(prev_doc.metadata)
        current_range = page_range_from_metadata(current_doc.metadata)

        # Add all metadata from current doc, handling conflicts intelligently
        for key, value in current_doc.metadata.items():
            if key in ("page_start", "page_end", "source_chunks", "_merge_count"):
                continue
            if key in merged_metadata and merged_metadata[key] != value:
                # For numeric values (like page numbers), take the range or sum
                if isinstance(merged_metadata[key], (int, float)) and isinstance(value, (int, float)):
                    if key in ["page", "page_number", "chunk_index"]:
                        # For page/chunk numbers, keep the starting one
                        pass  # Keep the previous value
                    else:
                        # For other numeric values, might want to sum or take max
                        merged_metadata[key] = max(merged_metadata[key], value)
                else:
                    # For other conflicts, keep the first value
                    pass
            else:
                merged_metadata[key] = value

        # Page range: min start / max end across the merged chunks
        ranges = [page_range for page_range in (prev_range, current_range) if page_range is not None]
        if ranges:
            merged_metadata["page_start"] = min(start for start, _ in ranges)
            merged_metadata["page_end"] = max(end for _, end in ranges)

        # Union the source chunks in order (previous then current)
        prev_chunks = prev_doc.metadata.get("source_chunks")
        current_chunks = current_doc.metadata.get("source_chunks")
        if isinstance(prev_chunks, list) or isinstance(current_chunks, list):
            merged_metadata["source_chunks"] = [
                *(prev_chunks if isinstance(prev_chunks, list) else []),
                *(current_chunks if isinstance(current_chunks, list) else []),
            ]

        # Add merge tracking
        prev_count = prev_doc.metadata.get("_merge_count", 1)
        current_count = current_doc.metadata.get("_merge_count", 1)
        if isinstance(prev_count, bool) or not isinstance(prev_count, int):
            prev_count = 1
        if isinstance(current_count, bool) or not isinstance(current_count, int):
            current_count = 1
        merged_metadata["_merge_count"] = prev_count + current_count
        merged_metadata["_is_merged"] = True
        normalize_page_metadata(merged_metadata)

        return Document(page_content=merged_content, metadata=merged_metadata)

    async def _send_notification_message(self, message: str):
        if self.stray and self.stray.notifier.has_ws_connection():
            await self.stray.notifier.send_notification(message)
