#!/usr/bin/env python3
"""Safely compact existing conversation history stored in Redis.

Backfill script for conversations stored under
``agents:<agent>:conversations:<user>:<chat>``. For every conversation it:

* collapses runaway repeated text in message content with
  ``collapse_runaway_repetition``;
* compacts ``why.memory`` to citation references with ``compact_why_dict``
  (dropping ``page_content`` and ``metadata.source_chunks``).

The script is dry-run by default: it prints one ``DRY <key> ...`` line per
conversation plus totals and writes nothing. To apply changes you must pass
``--yes`` together with ``--backup-dir <dir>``; the original value of every
modified key is written as JSON into that directory before the key is updated.
The original key TTL is captured with ``TTL`` and restored after the update
(``EXPIRE`` for a positive TTL, ``PERSIST`` for no expiry). Keys that disappear
meanwhile are skipped. Keys outside the conversation namespace and the
protected ``system`` agent are skipped. Every key is isolated: one failure does
not abort the remaining keys.

Usage:
    python scripts/compact_conversations.py --agent <agent_id>
    python scripts/compact_conversations.py --all-agents
    python scripts/compact_conversations.py --agent <agent_id> --yes --backup-dir /tmp/backup

Exit codes:
    0  all processed keys succeeded (or nothing to do)
    1  at least one key failed (partial failure)
    2  aborted / invalid arguments (missing selector, --yes without --backup-dir)
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

from cat.db.cruds import conversations as crud_conversations
from cat.db.database import (
    DEFAULT_AGENTS_KEY,
    DEFAULT_CONVERSATIONS_KEY,
    get_async_db,
)
from cat.looking_glass.repetition import collapse_runaway_repetition
from cat.services.memory.messages import ConversationMessage
from cat.services.memory.why_compaction import compact_why_dict

PROTECTED_AGENTS = frozenset({"system"})
CONVERSATION_KEY_RE = re.compile(
    rf"^{re.escape(DEFAULT_AGENTS_KEY)}:([^:]+):{re.escape(DEFAULT_CONVERSATIONS_KEY)}:([^:]+):([^:]+)$"
)


def _json_bytes(value: Any) -> int:
    """Return the UTF-8 JSON byte size of ``value``."""
    return len(json.dumps(value, ensure_ascii=False, default=str).encode("utf-8"))


def sanitize_conversation(conversation: dict) -> tuple[dict, dict]:
    """Return a sanitized deep copy of ``conversation`` and its stats.

    The input is never mutated. Every message ``content.text`` is passed
    through ``collapse_runaway_repetition`` and every ``content.why`` through
    ``compact_why_dict``. Stats contain the message count, the number of
    messages whose text/why changed, and the JSON byte sizes before/after.
    """
    sanitized = copy.deepcopy(conversation)
    messages = sanitized.get("messages", [])
    if not isinstance(messages, list):
        raise ValueError("conversation 'messages' must be a list")

    changed_text = 0
    changed_why = 0
    for message in messages:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if not isinstance(content, dict):
            continue

        text = content.get("text")
        if isinstance(text, str):
            collapsed = collapse_runaway_repetition(text)
            if collapsed != text:
                content["text"] = collapsed
                changed_text += 1

        if "why" in content and (content["why"] is None or isinstance(content["why"], dict)):
            why = content["why"]
            compacted = compact_why_dict(why)
            if compacted != why:
                content["why"] = compacted
                changed_why += 1

    stats = {
        "messages": len(messages),
        "changed_text": changed_text,
        "changed_why": changed_why,
        "bytes_before": _json_bytes(conversation),
        "bytes_after": _json_bytes(sanitized),
    }
    return sanitized, stats


def parse_conversation_key(key: str) -> tuple[str, str, str] | None:
    """Parse ``agents:<agent>:conversations:<user>:<chat>`` into its parts."""
    match = CONVERSATION_KEY_RE.match(key)
    if not match:
        return None
    return match.group(1), match.group(2), match.group(3)


def _glob_escape(text: str) -> str:
    return re.sub(r"([*?\[\]\\])", r"\\\1", text)


def _scan_pattern(agent: str | None) -> str:
    if agent is None:
        return f"{DEFAULT_AGENTS_KEY}:*:{DEFAULT_CONVERSATIONS_KEY}:*"
    return f"{DEFAULT_AGENTS_KEY}:{_glob_escape(agent)}:{DEFAULT_CONVERSATIONS_KEY}:*"


def _backup_path(backup_dir: Path, key: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", key)
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:8]
    return backup_dir / f"{safe}-{digest}.json"


def _write_backup(backup_dir: Path, key: str, conversation: dict) -> Path:
    path = _backup_path(backup_dir, key)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(conversation, handle, ensure_ascii=False, indent=2)
    return path


def _print_totals(totals: dict) -> None:
    saved = totals["bytes_before"] - totals["bytes_after"]
    print(
        "TOTALS "
        f"keys={totals['keys']} changed={totals['changed']} written={totals['written']} "
        f"failed={totals['failed']} messages={totals['messages']} "
        f"changed_text={totals['changed_text']} changed_why={totals['changed_why']} "
        f"bytes_before={totals['bytes_before']} bytes_after={totals['bytes_after']} "
        f"bytes_saved={saved}"
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="compact_conversations.py",
        description="Safely compact existing conversation history (dry-run by default).",
    )
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--agent", help="Agent id whose conversations are processed")
    target.add_argument(
        "--all-agents",
        action="store_true",
        help="Process conversations of all agents (except the protected 'system' agent)",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Apply changes (requires --backup-dir)",
    )
    parser.add_argument(
        "--backup-dir",
        help="Directory where original key values are written as JSON before modification",
    )
    return parser


async def main(argv: list[str] | None = None) -> int:
    """Run the compaction CLI and return the process exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.yes and not args.backup_dir:
        print("ERROR: --yes requires --backup-dir <dir>", file=sys.stderr)
        return 2
    if args.agent is not None and not args.agent.strip():
        print("ERROR: --agent must not be empty", file=sys.stderr)
        return 2

    if args.agent in PROTECTED_AGENTS:
        print(f"SKIP agent '{args.agent}' (protected)")
        return 0

    backup_dir: Path | None = None
    if args.yes:
        backup_dir = Path(args.backup_dir)
        if backup_dir.exists() and not backup_dir.is_dir():
            print(f"ERROR: backup dir is not a directory: {backup_dir}", file=sys.stderr)
            return 2
        try:
            backup_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            print(f"ERROR: cannot create backup dir {backup_dir}: {exc}", file=sys.stderr)
            return 2

    pattern = _scan_pattern(args.agent)
    try:
        db = get_async_db()
        keys = sorted([key async for key in db.scan_iter(match=pattern)])
    except Exception as exc:
        print(f"ERROR: cannot scan conversations: {exc}", file=sys.stderr)
        return 2

    totals = {
        "keys": 0,
        "changed": 0,
        "written": 0,
        "failed": 0,
        "messages": 0,
        "changed_text": 0,
        "changed_why": 0,
        "bytes_before": 0,
        "bytes_after": 0,
    }

    for raw_key in keys:
        key = raw_key.decode("utf-8") if isinstance(raw_key, bytes) else raw_key
        parsed = parse_conversation_key(key)
        if parsed is None:
            print(f"SKIP {key} (not a conversation key)")
            continue
        agent_id, user_id, chat_id = parsed
        if agent_id in PROTECTED_AGENTS:
            print(f"SKIP {key} (protected agent '{agent_id}')")
            continue

        totals["keys"] += 1
        try:
            conversation = await crud_conversations.get_conversation(agent_id, user_id, chat_id)
            if conversation is None:
                print(f"SKIP {key} (missing)")
                continue

            sanitized, stats = sanitize_conversation(conversation)
            totals["messages"] += stats["messages"]
            totals["changed_text"] += stats["changed_text"]
            totals["changed_why"] += stats["changed_why"]
            totals["bytes_before"] += stats["bytes_before"]
            totals["bytes_after"] += stats["bytes_after"]

            messages = sanitized.get("messages", [])
            if not isinstance(messages, list):
                raise ValueError("conversation 'messages' must be a list")
            validated = [ConversationMessage(**msg) for msg in messages]

            changed = sanitized != conversation
            if changed:
                totals["changed"] += 1

            if not args.yes:
                print(
                    f"DRY {key} messages={stats['messages']} "
                    f"changed_text={stats['changed_text']} changed_why={stats['changed_why']} "
                    f"bytes_before={stats['bytes_before']} bytes_after={stats['bytes_after']}"
                )
                continue

            if not changed:
                print(f"SKIP {key} (no changes)")
                continue

            ttl = await db.ttl(key)
            if ttl == -2:
                print(f"SKIP {key} (key disappeared)")
                continue

            assert backup_dir is not None
            backup_path = _write_backup(backup_dir, key, conversation)
            print(f"BACKUP {backup_path}")

            await crud_conversations.set_messages(agent_id, user_id, chat_id, validated)
            if ttl > 0:
                await db.expire(key, ttl)
            elif ttl == -1:
                await db.persist(key)

            totals["written"] += 1
            print(
                f"WROTE {key} messages={stats['messages']} "
                f"changed_text={stats['changed_text']} changed_why={stats['changed_why']} "
                f"bytes_before={stats['bytes_before']} bytes_after={stats['bytes_after']} "
                f"backup={backup_path}"
            )
        except Exception as exc:
            totals["failed"] += 1
            print(f"ERROR {key}: {exc}", file=sys.stderr)

    _print_totals(totals)
    return 1 if totals["failed"] else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
