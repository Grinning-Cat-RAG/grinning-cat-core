"""Pure helpers to compact ``why.memory`` to citation references only.

``why.memory`` is persisted in conversation history and returned to clients.
The full recalled document (``page_content``) and the chunker's
``metadata.source_chunks`` list are not needed for citations: consumers only
read citation metadata (``source``, ``page_start``/``page_end``,
``image_file``, ``chat_id``, ...). Full documents stay in
``working_memory.context_memories`` for the prompt.
"""

from __future__ import annotations

from typing import Any


def compact_memory_metadata(metadata: dict | None) -> dict:
    """Return a shallow copy of ``metadata`` without ``source_chunks``.

    Every other key is preserved verbatim and the input dict is never mutated.
    """
    if not isinstance(metadata, dict):
        return {}
    return {key: value for key, value in metadata.items() if key != "source_chunks"}


def compact_memory_entry(entry: dict) -> dict:
    """Return a citation-only memory entry.

    Only ``metadata`` (compacted), ``score`` and ``id`` are kept; ``page_content``
    and every other top-level key are dropped.
    """
    return {
        "metadata": compact_memory_metadata(entry.get("metadata")),
        "score": entry.get("score"),
        "id": entry.get("id"),
    }


def compact_why_dict(why: dict | None) -> dict | None:
    """Return a copy of a ``why`` dict with ``memory`` entries compacted.

    ``None`` stays ``None``; ``input``, ``intermediate_steps`` and any other
    top-level keys are preserved. The input dict is never mutated.
    """
    if why is None:
        return None
    compacted: dict[str, Any] = dict(why)
    memory = compacted.get("memory")
    if isinstance(memory, list):
        compacted["memory"] = [compact_memory_entry(entry) if isinstance(entry, dict) else entry for entry in memory]
    return compacted
