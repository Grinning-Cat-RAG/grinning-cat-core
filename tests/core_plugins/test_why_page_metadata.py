"""The `why.memory` payload carries the citation source and page range.

`why.memory` is built from `working_memory.context_memories`; the recalled
document metadata (source, page_start/page_end) must survive verbatim so the
chat UI can open the cited page. Sources without page information must stay
backward compatible (no page keys).
"""
from __future__ import annotations

from types import SimpleNamespace

from langchain_core.documents import Document

from cat.core_plugins.why.why import before_cat_sends_message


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


def test_why_memory_without_page_info_has_no_page_keys():
    doc = Document(page_content="plain text", metadata={"source": "notes.txt"})
    message = _run([_Recall(doc)])

    metadata = message.why.memory[0]["metadata"]
    assert metadata["source"] == "notes.txt"
    assert "page_start" not in metadata
    assert "page_end" not in metadata
