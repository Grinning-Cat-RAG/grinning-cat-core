"""The `why.memory` payload carries the citation source and page range.

`why.memory` is built from `working_memory.context_memories`; the recalled
document metadata (source, page_start/page_end) must survive verbatim so the
chat UI can open the cited page. Sources without page information must stay
backward compatible (no page keys). The full document (`page_content`) and the
chunker's `metadata.source_chunks` list are excluded: `why.memory` only carries
citation references.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

from langchain_core.documents import Document

from cat.core_plugins.why.why import before_cat_sends_message
from cat.services.memory.why_compaction import (
    compact_memory_entry,
    compact_memory_metadata,
    compact_why_dict,
)


class _Recall:
    def __init__(self, document: Document, score: float | None = None, id: str = "point-1"):
        self.document = document
        self.score = score
        self.id = id


def _run(recalls):
    cat = SimpleNamespace(
        working_memory=SimpleNamespace(
            context_memories=recalls,
            user_message=SimpleNamespace(text="question"),
        )
    )
    agent_output = SimpleNamespace(intermediate_steps=[])
    message = SimpleNamespace()
    return before_cat_sends_message.function(message, agent_output, cat)


def test_why_memory_carries_source_and_page_range():
    doc = Document(
        page_content="cited text",
        metadata={"source": "book.pdf", "page_start": 3, "page_end": 5},
    )
    message = _run([_Recall(doc, score=0.9, id="pt1")])

    entry = message.why.memory[0]
    assert entry["metadata"]["source"] == "book.pdf"
    assert entry["metadata"]["page_start"] == 3
    assert entry["metadata"]["page_end"] == 5
    assert entry["score"] == 0.9
    assert entry["id"] == "pt1"
    assert "page_content" not in entry
    assert "source_chunks" not in entry["metadata"]


def test_why_memory_without_page_info_has_no_page_keys():
    doc = Document(page_content="plain text", metadata={"source": "notes.txt"})
    message = _run([_Recall(doc)])

    metadata = message.why.memory[0]["metadata"]
    assert metadata["source"] == "notes.txt"
    assert "page_start" not in metadata
    assert "page_end" not in metadata


def test_why_memory_preserves_other_metadata_and_drops_source_chunks():
    doc = Document(
        page_content="full document text",
        metadata={
            "source": "book.pdf",
            "page_start": 3,
            "page_end": 5,
            "image_file": "img-1.png",
            "chat_id": "chat-42",
            "has_formula": True,
            "source_chunks": [{"text": "huge chunk"}],
        },
    )
    message = _run([_Recall(doc, score=0.5, id="pt2")])

    entry = message.why.memory[0]
    assert set(entry) == {"metadata", "score", "id"}
    assert "page_content" not in entry
    metadata = entry["metadata"]
    assert "source_chunks" not in metadata
    assert metadata == {
        "source": "book.pdf",
        "page_start": 3,
        "page_end": 5,
        "image_file": "img-1.png",
        "chat_id": "chat-42",
        "has_formula": True,
    }


def test_why_memory_with_huge_source_chunks_serializes_small():
    huge_chunks = [{"text": "x" * 1000, "metadata": {"source": "book.pdf"}} for _ in range(500)]
    doc = Document(
        page_content="y" * 200_000,
        metadata={
            "source": "book.pdf",
            "page_start": 1,
            "page_end": 2,
            "source_chunks": huge_chunks,
        },
    )
    message = _run([_Recall(doc, score=0.8, id="pt3")])

    dumped = message.why.model_dump()
    serialized = json.dumps(dumped)
    assert "source_chunks" not in serialized
    assert "page_content" not in serialized
    assert len(serialized) < 1000
    assert dumped["memory"][0]["metadata"]["source"] == "book.pdf"


def test_compact_memory_metadata_preserves_keys_and_does_not_mutate():
    metadata = {"source": "book.pdf", "page_start": 3, "page_end": 5}
    compacted = compact_memory_metadata(metadata)
    assert compacted == metadata
    assert compacted is not metadata

    with_chunks = {
        "source": "book.pdf",
        "page_start": 3,
        "page_end": 5,
        "image_file": "img.png",
        "chat_id": "c1",
        "source_chunks": [{"text": "big"}],
    }
    compacted = compact_memory_metadata(with_chunks)
    assert compacted == {
        "source": "book.pdf",
        "page_start": 3,
        "page_end": 5,
        "image_file": "img.png",
        "chat_id": "c1",
    }
    assert "source_chunks" in with_chunks
    assert compact_memory_metadata(None) == {}


def test_compact_memory_entry_drops_page_content_and_other_keys():
    entry = {
        "id": "pt1",
        "score": 0.9,
        "page_content": "full text",
        "type": "Document",
        "metadata": {"source": "book.pdf", "source_chunks": [{"text": "big"}]},
    }
    compacted = compact_memory_entry(entry)
    assert compacted == {
        "metadata": {"source": "book.pdf"},
        "score": 0.9,
        "id": "pt1",
    }
    assert "page_content" in entry
    assert "source_chunks" in entry["metadata"]


def test_compact_why_dict_handles_none_and_legacy_dicts():
    assert compact_why_dict(None) is None

    legacy = {
        "input": "question",
        "intermediate_steps": [{"step": 1}],
        "memory": [
            {
                "id": "pt1",
                "score": 0.9,
                "page_content": "full text",
                "type": "Document",
                "metadata": {
                    "source": "book.pdf",
                    "page_start": 3,
                    "page_end": 5,
                    "source_chunks": [{"text": "big"}],
                },
            }
        ],
    }
    compacted = compact_why_dict(legacy)
    assert compacted == {
        "input": "question",
        "intermediate_steps": [{"step": 1}],
        "memory": [
            {
                "metadata": {"source": "book.pdf", "page_start": 3, "page_end": 5},
                "score": 0.9,
                "id": "pt1",
            }
        ],
    }
    assert compacted is not legacy
    assert "page_content" in legacy["memory"][0]
    assert "source_chunks" in legacy["memory"][0]["metadata"]
