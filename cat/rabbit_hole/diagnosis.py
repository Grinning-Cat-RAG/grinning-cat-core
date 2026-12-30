"""The data model of the ingestion doctor: findings, phase diagnoses, and the doctor thresholds.

The doctor is read-only: every phase diagnoses the artifacts it produces and returns a ``PhaseDiagnosis``; the
orchestrator aggregates the findings and decides the exit code. This module has no side effects and imports only the
standard library, so plugins and scripts can import it safely.
"""
import os
from dataclasses import dataclass
from typing import Literal

SEVERITIES = ("error", "warning", "info")
PHASE_STATUSES = ("ok", "findings", "skipped", "not_covered", "failed")


def _env_int(name: str, default: int) -> int:
    """The integer value of the environment variable ``name``, or ``default`` when unset or empty."""
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return int(value)


def _env_float(name: str, default: float) -> float:
    """The float value of the environment variable ``name``, or ``default`` when unset or empty."""
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return float(value)


#: A processing/reindexing row whose heartbeat is older than this has no live worker.
DOCTOR_STALE_SECONDS = _env_int(
    "CAT_DOCTOR_STALE_SECONDS",
    max(3 * _env_int("CAT_INGESTION_RESUME_INTERVAL_SECONDS", 60), 300),
)
#: An uploaded/downloading/downloaded row older than this was never started.
DOCTOR_NOT_STARTED_SECONDS = _env_int("CAT_DOCTOR_NOT_STARTED_SECONDS", 3600)
#: A ``deleting`` row older than this has no live deletion worker.
DOCTOR_DELETING_STALE_SECONDS = _env_int("CAT_DOCTOR_DELETING_STALE_SECONDS", 3600)
#: The timeout of a single phase diagnosis.
DOCTOR_PHASE_TIMEOUT_SECONDS = _env_int("CAT_DOCTOR_PHASE_TIMEOUT_SECONDS", 120)
#: The maximum number of points read for a source during a diagnosis.
DOCTOR_MAX_POINTS = _env_int("CAT_DOCTOR_MAX_POINTS", 5000)
#: The maximum total characters of stored documents for which the diagnostic oversized split runs.
DOCTOR_MAX_SPLIT_CHARS = _env_int("CAT_DOCTOR_MAX_SPLIT_CHARS", 200_000)
#: The minimum extracted characters per document before a source with images is flagged as low yield.
DOCTOR_MIN_CHARS_PER_PAGE = _env_int("CAT_DOCTOR_MIN_CHARS_PER_PAGE", 200)
#: The maximum ratio of replacement/mojibake characters in the extracted text.
DOCTOR_MOJIBAKE_RATIO = _env_float("CAT_DOCTOR_MOJIBAKE_RATIO", 0.01)
#: The maximum ratio of HTML/XML markup characters in the extracted text.
DOCTOR_MARKUP_RATIO = _env_float("CAT_DOCTOR_MARKUP_RATIO", 0.02)
#: The maximum fraction of chunks that may repeat the same normalized line.
DOCTOR_BOILERPLATE_RATIO = _env_float("CAT_DOCTOR_BOILERPLATE_RATIO", 0.6)
#: The minimum token count of a chunk before it is flagged as too small.
DOCTOR_MIN_CHUNK_TOKENS = _env_int("CAT_DOCTOR_MIN_CHUNK_TOKENS", 20)
#: The minimum number of small chunks before the source is flagged as having too-small chunks.
DOCTOR_CHUNK_TOO_SMALL_MIN_COUNT = _env_int("CAT_DOCTOR_CHUNK_TOO_SMALL_MIN_COUNT", 2)
#: The minimum fraction of small chunks before the source is flagged as having too-small chunks.
DOCTOR_CHUNK_TOO_SMALL_RATIO = _env_float("CAT_DOCTOR_CHUNK_TOO_SMALL_RATIO", 0.1)
#: The 5-gram Jaccard similarity at or above which two chunks are near-duplicates.
DOCTOR_NEAR_DUP_JACCARD = _env_float("CAT_DOCTOR_NEAR_DUP_JACCARD", 0.9)
#: The maximum number of chunk pairs compared by the near-duplicate check.
DOCTOR_MAX_PAIRWISE = _env_int("CAT_DOCTOR_MAX_PAIRWISE", 2000)
#: The relative tolerance allowed between measured and configured adjacent chunk overlap.
DOCTOR_OVERLAP_TOLERANCE = _env_float("CAT_DOCTOR_OVERLAP_TOLERANCE", 0.5)
#: The minimum unique/total token ratio before the source is flagged as low lexical diversity.
DOCTOR_LEXICAL_DIVERSITY_MIN = _env_float("CAT_DOCTOR_LEXICAL_DIVERSITY_MIN", 0.2)
#: The token window size of the length-normalized lexical diversity check.
DOCTOR_LEXICAL_DIVERSITY_WINDOW = _env_int("CAT_DOCTOR_LEXICAL_DIVERSITY_WINDOW", 200)
#: The maximum non-letter/digit character ratio before the source is flagged as non-text.
DOCTOR_NON_TEXT_RATIO_MAX = _env_float("CAT_DOCTOR_NON_TEXT_RATIO_MAX", 0.6)
#: The minimum number of chunks before the chunk token distribution is checked.
DOCTOR_CHUNK_DISTRIBUTION_MIN_CHUNKS = _env_int("CAT_DOCTOR_CHUNK_DISTRIBUTION_MIN_CHUNKS", 5)
#: The maximum p95/p50 chunk token ratio before the distribution is flagged as skewed.
DOCTOR_CHUNK_DISTRIBUTION_RATIO = _env_float("CAT_DOCTOR_CHUNK_DISTRIBUTION_RATIO", 2.0)
#: The maximum fraction of chunk points that may share an identical vector hash.
DOCTOR_DUP_VECTOR_RATIO = _env_float("CAT_DOCTOR_DUP_VECTOR_RATIO", 0.5)


@dataclass(frozen=True)
class Finding:
    """One diagnostic finding of a source: a code, a severity, a human-readable detail and optional counts."""

    code: str
    severity: Literal["error", "warning", "info"]
    detail: str
    count: int | None = None
    expected: int | None = None

    def __post_init__(self) -> None:
        if self.severity not in SEVERITIES:
            raise ValueError(f"Invalid severity {self.severity!r}: one of {SEVERITIES}")


@dataclass(frozen=True)
class PhaseDiagnosis:
    """The outcome of a phase diagnosis: its status, the findings it produced and an optional reason."""

    phase_id: str
    status: Literal["ok", "findings", "skipped", "not_covered", "failed"]
    findings: tuple[Finding, ...] = ()
    reason: str | None = None


def is_chunk_point(meta: dict[str, object]) -> bool:
    """Whether a point's metadata describes a text chunk (not an image, a catalogue card or a card segment)."""
    return (
        not meta.get("image")
        and not meta.get("is_catalogue_card")
        and not meta.get("is_catalogue_card_segment")
    )
