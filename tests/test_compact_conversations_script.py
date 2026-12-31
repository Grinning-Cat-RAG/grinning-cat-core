"""Tests for the safe conversation compaction backfill script.

The script is exercised against a fake in-memory conversation store; no live
Redis connection is ever opened.
"""

from __future__ import annotations

import asyncio
import copy
import fnmatch
import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "compact_conversations.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("compact_conversations_script", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def script():
    return _load_script()


class FakeRedis:
    """Minimal async Redis stand-in for scan/ttl/expire/persist."""

    def __init__(self, store: dict, ttls: dict | None = None):
        self.store = store
        self.ttls = dict(ttls or {})
        self.ttl_calls: list[str] = []
        self.expire_calls: list[tuple[str, int]] = []
        self.persist_calls: list[str] = []

    async def scan_iter(self, match: str = "*"):
        for key in sorted(self.store):
            if fnmatch.fnmatchcase(key, match):
                yield key

    async def ttl(self, key: str) -> int:
        self.ttl_calls.append(key)
        if key not in self.store:
            return -2
        return self.ttls.get(key, -1)

    async def expire(self, key: str, ttl: int) -> bool:
        self.expire_calls.append((key, ttl))
        self.ttls[key] = ttl
        return True

    async def persist(self, key: str) -> bool:
        self.persist_calls.append(key)
        self.ttls[key] = -1
        return True


def _install_fake(monkeypatch, script, store: dict, ttls: dict | None = None):
    db = FakeRedis(store, ttls)
    writes: list[tuple[str, list[dict]]] = []

    async def fake_get_conversation(agent_id: str, user_id: str, chat_id: str):
        key = f"agents:{agent_id}:conversations:{user_id}:{chat_id}"
        value = store.get(key)
        return copy.deepcopy(value) if value is not None else None

    async def fake_set_messages(agent_id: str, user_id: str, chat_id: str, messages):
        key = f"agents:{agent_id}:conversations:{user_id}:{chat_id}"
        formatted = [message.model_dump() for message in messages]
        if key not in store:
            store[key] = {"name": chat_id, "messages": formatted}
        else:
            store[key]["messages"] = formatted
        writes.append((key, formatted))
        return formatted

    monkeypatch.setattr(script, "get_async_db", lambda: db)
    monkeypatch.setattr(script.crud_conversations, "get_conversation", fake_get_conversation)
    monkeypatch.setattr(script.crud_conversations, "set_messages", fake_set_messages)
    return db, writes


def _run(script, argv: list[str]) -> int:
    try:
        return asyncio.run(script.main(argv))
    except SystemExit as exc:
        return int(exc.code) if exc.code is not None else 1


def _conversation_with_why() -> dict:
    return {
        "name": "chat1",
        "messages": [
            {
                "who": "user",
                "when": 1.0,
                "content": {"text": "Ciao, parlami di Galileo", "image": None},
            },
            {
                "who": "assistant",
                "when": 2.0,
                "content": {
                    "text": "\\_" * 5000,
                    "why": {
                        "input": "Ciao, parlami di Galileo",
                        "intermediate_steps": [],
                        "memory": [
                            {
                                "id": "pt1",
                                "score": 0.9,
                                "page_content": "full document text " * 100,
                                "type": "Document",
                                "metadata": {
                                    "source": "book.pdf",
                                    "page_start": 3,
                                    "page_end": 5,
                                    "source_chunks": [{"text": "chunk " * 100}],
                                },
                            }
                        ],
                    },
                },
            },
            {
                "who": "assistant",
                "when": 3.0,
                "content": {"text": "Risposta normale senza ripetizioni."},
            },
        ],
    }


def test_sanitize_conversation_compacts_why_and_collapses_repetition(script):
    original = _conversation_with_why()
    snapshot = copy.deepcopy(original)

    sanitized, stats = script.sanitize_conversation(original)

    assert original == snapshot
    assert sanitized is not original
    assert stats["messages"] == 3
    assert stats["changed_text"] == 1
    assert stats["changed_why"] == 1
    assert stats["bytes_after"] < stats["bytes_before"]

    dumped = json.dumps(sanitized)
    assert "page_content" not in dumped
    assert "source_chunks" not in dumped

    assert sanitized["messages"][0] == original["messages"][0]
    assert sanitized["messages"][2] == original["messages"][2]

    collapsed = sanitized["messages"][1]["content"]["text"]
    assert collapsed == "\\_" * 60
    assert len(collapsed) <= 120
    assert sanitized["messages"][1]["content"]["why"]["memory"] == [
        {
            "metadata": {"source": "book.pdf", "page_start": 3, "page_end": 5},
            "score": 0.9,
            "id": "pt1",
        }
    ]


def test_sanitize_preserves_normal_messages_and_compact_why(script):
    conversation = {
        "name": "normal",
        "messages": [
            {"who": "user", "when": 1.0, "content": {"text": "ciao"}},
            {
                "who": "assistant",
                "when": 2.0,
                "content": {
                    "text": "risposta normale",
                    "why": {
                        "input": "ciao",
                        "intermediate_steps": [],
                        "memory": [{"metadata": {"source": "a.pdf"}, "score": 1.0, "id": "x"}],
                    },
                },
            },
        ],
    }

    sanitized, stats = script.sanitize_conversation(conversation)

    assert sanitized == conversation
    assert stats["changed_text"] == 0
    assert stats["changed_why"] == 0
    assert stats["bytes_before"] == stats["bytes_after"]


def test_dry_run_prints_plan_and_writes_nothing(script, monkeypatch, capsys):
    key = "agents:agent1:conversations:user1:chat1"
    store = {key: _conversation_with_why()}
    before = copy.deepcopy(store)
    db, writes = _install_fake(monkeypatch, script, store, {key: 3600})

    code = _run(script, ["--agent", "agent1"])

    out = capsys.readouterr().out
    assert code == 0
    assert f"DRY {key}" in out
    assert "TOTALS" in out
    assert store == before
    assert writes == []
    assert db.ttl_calls == []
    assert db.expire_calls == []
    assert db.persist_calls == []


def test_yes_without_backup_dir_exits_2(script, monkeypatch, capsys):
    key = "agents:agent1:conversations:user1:chat1"
    original = _conversation_with_why()
    store = {key: copy.deepcopy(original)}
    db, writes = _install_fake(monkeypatch, script, store, {key: 3600})

    code = _run(script, ["--agent", "agent1", "--yes"])

    assert code == 2
    assert writes == []
    assert store[key] == original
    assert db.expire_calls == []
    assert db.persist_calls == []
    assert "--backup-dir" in capsys.readouterr().err


def test_yes_with_backup_dir_writes_backup_and_sanitized(script, monkeypatch, capsys, tmp_path):
    key = "agents:agent1:conversations:user1:chat1"
    original = _conversation_with_why()
    store = {key: copy.deepcopy(original)}
    db, writes = _install_fake(monkeypatch, script, store, {key: 3600})

    code = _run(script, ["--agent", "agent1", "--yes", "--backup-dir", str(tmp_path)])

    out = capsys.readouterr().out
    assert code == 0
    backups = list(tmp_path.glob("*.json"))
    assert len(backups) == 1
    assert json.loads(backups[0].read_text(encoding="utf-8")) == original
    assert str(backups[0]) in out
    assert "TOTALS" in out
    assert len(writes) == 1
    assert writes[0][0] == key

    stored = store[key]
    dumped = json.dumps(stored)
    assert "page_content" not in dumped
    assert "source_chunks" not in dumped
    assert stored["messages"][0]["content"]["text"] == "Ciao, parlami di Galileo"
    assert stored["messages"][1]["content"]["text"] == "\\_" * 60
    assert stored["messages"][2]["content"]["text"] == "Risposta normale senza ripetizioni."


def test_ttl_restored_expire_and_persist(script, monkeypatch, capsys, tmp_path):
    key_expire = "agents:agent1:conversations:user1:chat1"
    key_persist = "agents:agent1:conversations:user2:chat2"
    store = {
        key_expire: _conversation_with_why(),
        key_persist: _conversation_with_why(),
    }
    db, writes = _install_fake(
        monkeypatch,
        script,
        store,
        {key_expire: 3600, key_persist: -1},
    )

    code = _run(script, ["--agent", "agent1", "--yes", "--backup-dir", str(tmp_path)])

    assert code == 0
    assert db.expire_calls == [(key_expire, 3600)]
    assert db.persist_calls == [key_persist]
    assert len(writes) == 2


def test_malformed_message_fails_key_but_sibling_succeeds(script, monkeypatch, capsys, tmp_path):
    good_key = "agents:agent1:conversations:user1:chat1"
    bad_key = "agents:agent1:conversations:user2:chat2"
    skipped_key = "agents:agent1:conversations:user3:chat3:extra"
    good = _conversation_with_why()
    bad = {
        "name": "bad",
        "messages": [{"who": "assistant", "content": {"text": "missing when"}}],
    }
    store = {
        good_key: copy.deepcopy(good),
        bad_key: copy.deepcopy(bad),
        skipped_key: _conversation_with_why(),
    }
    db, writes = _install_fake(
        monkeypatch,
        script,
        store,
        {good_key: 3600, bad_key: 3600},
    )

    code = _run(script, ["--agent", "agent1", "--yes", "--backup-dir", str(tmp_path)])

    captured = capsys.readouterr()
    assert code == 1
    assert "ERROR" in captured.err
    assert bad_key in captured.err
    assert [write[0] for write in writes] == [good_key]
    assert "page_content" not in json.dumps(store[good_key])
    assert store[bad_key] == bad
    assert "SKIP" in captured.out
    assert skipped_key in captured.out


def test_missing_selector_exits_2(script, capsys):
    code = _run(script, [])

    assert code == 2
    assert "usage" in capsys.readouterr().err.lower()


def test_help_exits_0(script, capsys):
    code = _run(script, ["--help"])

    out = capsys.readouterr().out
    assert code == 0
    assert "--agent" in out
    assert "--all-agents" in out
    assert "--yes" in out
    assert "--backup-dir" in out


def test_system_agent_is_skipped(script, monkeypatch, capsys, tmp_path):
    key = "agents:system:conversations:user1:chat1"
    original = _conversation_with_why()
    store = {key: copy.deepcopy(original)}
    db, writes = _install_fake(monkeypatch, script, store, {key: 3600})

    code = _run(script, ["--all-agents", "--yes", "--backup-dir", str(tmp_path)])

    out = capsys.readouterr().out
    assert code == 0
    assert "SKIP" in out
    assert "system" in out
    assert writes == []
    assert store[key] == original
    assert db.ttl_calls == []
