"""Pagination and optional compaction of GET /conversations/{chat_id}/history.

The endpoint must stay backward compatible when called without query params
(all history, chronological ascending) while adding additive ``total`` and
``has_more`` fields. ``limit`` returns the last N messages, ``before`` filters
strictly older messages, and ``compact`` strips full documents from
``why.memory`` without mutating the stored history.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any, cast

from cat.core_plugins.conversation_history.endpoints import (
    compact_history_messages,
    get_conversation_history,
)
from cat.services.memory.messages import CatMessage, ConversationMessage


def _why_memory_entry(index: int) -> dict:
    return {
        "id": f"pt-{index}",
        "score": 0.9,
        "page_content": f"full document text {index}",
        "type": "Document",
        "metadata": {
            "source": f"book-{index}.pdf",
            "page_start": index,
            "page_end": index + 1,
            "source_chunks": [{"text": "huge chunk"}],
        },
    }


def _message(index: int, when: float | None = None) -> ConversationMessage:
    return ConversationMessage(
        who="assistant",
        when=float(index) if when is None else when,
        content={
            "text": f"answer {index}",
            "why": {
                "input": f"question {index}",
                "intermediate_steps": [],
                "memory": [_why_memory_entry(index)],
            },
        },
    )


def _history(count: int = 5) -> list[ConversationMessage]:
    return [_message(i) for i in range(1, count + 1)]


def _call(history, *, limit=None, before=None, compact=False):
    info = SimpleNamespace(
        stray_cat=SimpleNamespace(
            working_memory=SimpleNamespace(history=history),
        )
    )
    return asyncio.run(
        get_conversation_history.function(
            "chat-1",
            limit=limit,
            before=before,
            compact=compact,
            info=info,
        )
    )


def test_no_query_returns_all_history_with_additive_fields():
    history = _history(5)
    response = _call(history)

    assert [m.when for m in response.history] == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert response.total == 5
    assert response.has_more is False


def test_limit_returns_last_n_and_has_more():
    history = _history(5)
    response = _call(history, limit=2)

    assert [m.when for m in response.history] == [4.0, 5.0]
    assert response.total == 5
    assert response.has_more is True


def test_before_filters_strictly_older_then_returns_last_n():
    history = _history(5)
    response = _call(history, before=4.0, limit=2)

    # when == 4.0 is excluded (strictly older), leaving 1,2,3; last 2 are 2,3
    assert [m.when for m in response.history] == [2.0, 3.0]
    assert response.total == 5
    assert response.has_more is True


def test_before_without_limit_returns_all_older_messages():
    history = _history(5)
    response = _call(history, before=3.0)

    assert [m.when for m in response.history] == [1.0, 2.0]
    assert response.total == 5
    assert response.has_more is False


def test_limit_greater_than_available_returns_all_and_no_more():
    history = _history(3)
    response = _call(history, limit=10)

    assert [m.when for m in response.history] == [1.0, 2.0, 3.0]
    assert response.total == 3
    assert response.has_more is False


def test_compact_removes_page_content_and_source_chunks_without_mutating_original():
    history = _history(2)
    response = _call(history, compact=True)

    for message in response.history:
        assert isinstance(message.content, CatMessage)
        entry = message.content.why.memory[0]
        assert "page_content" not in entry
        assert "source_chunks" not in entry["metadata"]
        assert entry["metadata"]["source"].startswith("book-")
        assert entry["metadata"]["page_start"] >= 1
        assert entry["score"] == 0.9
        assert entry["id"].startswith("pt-")
        assert message.content.why.input.startswith("question ")

    # Original stored history still retains the full document and chunks.
    for message in history:
        assert isinstance(message.content, CatMessage)
        entry = message.content.why.memory[0]
        assert "page_content" in entry
        assert "source_chunks" in entry["metadata"]


def test_non_compact_preserves_page_content_and_source_chunks():
    history = _history(2)
    response = _call(history, compact=False)

    for message in response.history:
        assert isinstance(message.content, CatMessage)
        entry = message.content.why.memory[0]
        assert "page_content" in entry
        assert "source_chunks" in entry["metadata"]


def test_compact_with_limit_compacts_only_returned_page():
    history = _history(5)
    response = _call(history, limit=2, compact=True)

    assert [m.when for m in response.history] == [4.0, 5.0]
    assert response.total == 5
    assert response.has_more is True
    for message in response.history:
        assert isinstance(message.content, CatMessage)
        assert "page_content" not in message.content.why.memory[0]
    for message in history:
        assert isinstance(message.content, CatMessage)
        assert "page_content" in message.content.why.memory[0]


def test_compact_history_messages_handles_legacy_dicts():
    legacy = {
        "who": "assistant",
        "when": 1.0,
        "content": {
            "text": "legacy answer",
            "why": {
                "input": "legacy question",
                "intermediate_steps": [],
                "memory": [_why_memory_entry(1)],
            },
        },
    }
    compacted = compact_history_messages(cast(Any, [legacy]))

    assert len(compacted) == 1
    assert isinstance(compacted[0], ConversationMessage)
    assert isinstance(compacted[0].content, CatMessage)
    entry = compacted[0].content.why.memory[0]
    assert "page_content" not in entry
    assert "source_chunks" not in entry["metadata"]
    # Legacy dict input is not mutated.
    assert "page_content" in legacy["content"]["why"]["memory"][0]
    assert "source_chunks" in legacy["content"]["why"]["memory"][0]["metadata"]
