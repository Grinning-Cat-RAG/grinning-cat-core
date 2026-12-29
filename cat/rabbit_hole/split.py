"""Token-budget splitting of documents, run in the ``embedding`` phase.

The tokenizer depends on the active embedder, so the split lives in the embedding phase (not in parsing): a change of
embedder must be able to re-split the stored chunks. The feature is opt-in through ``CAT_INGESTION_SPLIT_OVERSIZED``;
when it is disabled the documents pass through untouched (upstream parity).
"""
from typing import Callable, List

from langchain_core.documents import Document

from cat.env import get_env_int
from cat.page_metadata import page_number_from_metadata

DEFAULT_SPLIT_MAX_TOKENS = 512


def default_tokenizer(text: str) -> int:
    """Conservative character-based estimate used when the embedder exposes no tokenizer."""
    return max(1, len(text) // 3)


def _split_text(text: str, max_tokens: int, tokenizer: Callable[[str], int]) -> List[tuple[int, str]]:
    """Split ``text`` into ``(start_offset, piece)`` pairs, each within ``max_tokens`` and never dropping text."""
    pieces: List[tuple[int, str]] = []
    start = 0
    total = len(text)
    while start < total:
        if tokenizer(text[start:]) <= max_tokens:
            pieces.append((start, text[start:]))
            break

        # Largest prefix (in characters) that stays within budget. Binary search assumes a monotonic tokenizer, which
        # holds for the character-based estimator and for real tokenizers; the +1 lower bound guarantees progress.
        low, high = start + 1, total
        best = start + 1
        while low <= high:
            middle = (low + high) // 2
            if tokenizer(text[start:middle]) <= max_tokens:
                best = middle
                low = middle + 1
            else:
                high = middle - 1

        pieces.append((start, text[start:best]))
        start = best

    if not pieces:
        pieces.append((0, ""))
    return pieces


def _source_chunk_spans(document: Document) -> List[tuple[int, int, int | None]] | None:
    """Map each ``source_chunks`` element to its character span and 1-based page.

    Returns ``None`` when ``source_chunks`` is absent, not a non-empty list, or
    any element is not a dict with a string ``text`` that can be located
    sequentially in ``document.page_content``. Empty element text yields a
    zero-length span at the current cursor.
    """
    source_chunks = document.metadata.get("source_chunks")
    if not isinstance(source_chunks, list) or not source_chunks:
        return None

    spans: List[tuple[int, int, int | None]] = []
    cursor = 0
    for element in source_chunks:
        if not isinstance(element, dict):
            return None
        text = element.get("text")
        if not isinstance(text, str):
            return None
        page = page_number_from_metadata(element.get("metadata") or {})
        if not text:
            spans.append((cursor, cursor, page))
            continue
        start = document.page_content.find(text, cursor)
        if start == -1:
            return None
        end = start + len(text)
        spans.append((start, end, page))
        cursor = end
    return spans


def _piece_page_range(
    spans: List[tuple[int, int, int | None]], start: int, end: int
) -> tuple[int, int] | None:
    """Return the ``(min, max)`` page of spans strictly overlapping ``[start, end)``."""
    pages = [
        page
        for span_start, span_end, page in spans
        if page is not None and span_start < end and span_end > start
    ]
    if not pages:
        return None
    return min(pages), max(pages)


def split_oversized(
    documents: List[Document],
    max_tokens: int,
    tokenizer: Callable[[str], int] | None = None,
) -> List[Document]:
    """Split every document exceeding ``max_tokens`` into contiguous, ordered sub-documents.

    Pure, deterministic and idempotent: the returned documents are new ``Document`` instances with copied metadata and
    ``chunk_index`` renumbered from 0 across the whole list; ``start_index`` is preserved and advanced by the character
    offset of each piece inside its source document. No text is dropped. ``max_tokens <= 0`` disables the split.
    """
    if max_tokens is None or max_tokens <= 0:
        return list(documents)

    count = tokenizer or default_tokenizer
    result: List[Document] = []

    for document in documents:
        text = document.page_content
        if count(text) <= max_tokens:
            result.append(Document(page_content=text, metadata=dict(document.metadata)))
            continue

        base_start = document.metadata.get("start_index")
        if not isinstance(base_start, int) or base_start < 0:
            base_start = 0

        spans = _source_chunk_spans(document)
        for offset, piece in _split_text(text, max_tokens, count):
            metadata = dict(document.metadata)
            metadata["start_index"] = base_start + offset
            if spans is not None:
                page_range = _piece_page_range(spans, offset, offset + len(piece))
                if page_range is not None:
                    metadata["page_start"], metadata["page_end"] = page_range
            result.append(Document(page_content=piece, metadata=metadata))

    for index, document in enumerate(result):
        document.metadata["chunk_index"] = index

    return result


def embedder_token_budget() -> int:
    """The token budget for the embedding split, configured by ``CAT_INGESTION_SPLIT_MAX_TOKENS``.

    ``CAT_INGESTION_SPLIT_MAX_TOKENS`` when set and positive, otherwise :data:`DEFAULT_SPLIT_MAX_TOKENS`. The
    tokenizer itself is the active embedder's ``_estimate_tokens``, passed by the caller.
    """
    configured = get_env_int("CAT_INGESTION_SPLIT_MAX_TOKENS")
    if configured is None or configured <= 0:
        return DEFAULT_SPLIT_MAX_TOKENS
    return configured
