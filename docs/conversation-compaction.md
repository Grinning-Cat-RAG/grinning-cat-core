# Conversation compaction and runaway-repetition guards

This document describes the core contracts that keep persisted conversation
history small and safe to return to clients:

- `why.memory` stores citation references only, not full recalled documents;
- runaway periodic output is collapsed deterministically, both in final answers
  and in streamed tokens;
- `scripts/compact_conversations.py` backfills existing stored conversations
  with the same rules.

The helpers live in `cat/services/memory/why_compaction.py` and
`cat/looking_glass/repetition.py`; the `why` core plugin and the conversation
history endpoint use them at write/read time.

## `why.memory` compact reference contract

Each entry in `why.memory` is a citation reference with exactly three keys:

```json
{
  "id": "point-id",
  "score": 0.87,
  "metadata": {
    "source": "document.pdf",
    "page_start": 2,
    "page_end": 3,
    "chat_id": "chat-id"
  }
}
```

- `metadata` is a shallow copy of the recalled document metadata with
  `source_chunks` removed. Every other key is preserved verbatim (for example
  `source`, `page_start`, `page_end`, `image_file`, `chat_id`).
- `page_content` and `metadata.source_chunks` are intentionally excluded.
  Full recalled documents remain in `working_memory.context_memories` for the
  prompt; `why.memory` only carries what clients need to render citations.
- `score` and `id` are copied from the recalled point (`score` may be `None`).

The pure helpers in `cat/services/memory/why_compaction.py` are:

- `compact_memory_metadata(metadata)` — returns a shallow copy without
  `source_chunks`; `None` becomes `{}`; the input is never mutated.
- `compact_memory_entry(entry)` — returns only `metadata` (compacted), `score`
  and `id`; `page_content` and any other top-level key are dropped.
- `compact_why_dict(why)` — returns a copy of a `why` dict with `memory` entries
  compacted; `None` stays `None`; `input`, `intermediate_steps` and other
  top-level keys are preserved; the input is never mutated.

The `why` core plugin (`cat/core_plugins/why/why.py`) builds each memory entry
with `compact_memory_metadata` plus `score` and `id`, so newly stored messages
never contain `page_content` or `metadata.source_chunks`.

### History endpoint read-time compaction

`GET /conversations/{chat_id}/history` accepts three optional query parameters:

| Parameter | Type | Default | Meaning |
| --- | --- | --- | --- |
| `limit` | int, 1..200 | none | Return at most the last `limit` messages of the filtered history. |
| `before` | float | none | Keep only messages with `when < before` (strictly older). |
| `compact` | bool | `false` | Return copies with `why.memory` compacted to citation refs. |

The response is `{history, total, has_more}`:

- `history` is chronological ascending; with `limit` it is the last `limit`
  messages of the filtered list.
- `total` is the full conversation message count.
- `has_more` is `true` when older messages exist before the returned page.

With `compact=true`, `compact_history_messages` copies each message (Pydantic
model or legacy dict), passes `content.why` through `compact_why_dict`, and
returns new `ConversationMessage` objects. Stored history is never mutated.
With the default `compact=false`, the response is unchanged apart from the
additive `total` and `has_more` fields, so legacy stored data is still returned
as-is unless the caller opts in.

## Runaway-repetition guard

`CAT_MAX_REPETITION_CHARS` (default `2000`, declared in `cat/env.py`) is the
minimum length of a periodic run that qualifies for collapse. It is read at
call time through `get_env_int`.

`cat/looking_glass/repetition.py` provides:

- `collapse_runaway_repetition(text, max_run_chars=None, keep_chars=120)` —
  detects maximal periodic runs whose repeated unit is 1..8 characters long and
  whose total length is at least the threshold. Each qualifying run is replaced
  with at most `keep_chars` characters of whole repeated units (at least one
  unit). Every other character is left untouched; text with no qualifying run
  is returned unchanged. Non-periodic text and runs below the threshold are
  never truncated.
- `is_runaway_tail(text, max_run_chars=None)` — returns `True` when the last
  threshold characters form a periodic suffix with a unit of length 1..8.

Where the guard is applied:

- `StrayCat` applies `collapse_runaway_repetition` to `fast_reply` and to the
  final `agent_output.output` before building the `CatMessage`, logging a
  warning with the original and collapsed lengths when the text changed.
- The streaming `WebSocketCallbackManager` routes chat tokens through a single
  `_forward_chat_token` helper (used by both the regular token path and the
  `<think>`-tagged path). It keeps a bounded tail buffer, and once
  `is_runaway_tail` matches it suppresses the remaining chat tokens and logs
  once. The state resets on `on_chat_model_start` and `on_llm_end`. Thinking
  (`llm_thinking`) handling is unchanged.

There is no global output cap: the guard only collapses pathological periodic
runs at or above the configured threshold.

## Backfill script: `scripts/compact_conversations.py`

The script compacts existing conversations stored under
`agents:<agent>:conversations:<user>:<chat>`. For every conversation it:

- collapses runaway repeated text in each message `content.text` with
  `collapse_runaway_repetition`;
- compacts `content.why` with `compact_why_dict` (dropping `page_content` and
  `metadata.source_chunks`).

The importable pure helper `sanitize_conversation(conversation)` returns
`(sanitized_copy, stats)` without mutating the input. `stats` contains
`messages`, `changed_text`, `changed_why`, `bytes_before` and `bytes_after`.

### Usage

```bash
# Dry-run (default): print the plan and write nothing
python scripts/compact_conversations.py --agent <agent_id>
python scripts/compact_conversations.py --all-agents

# Apply changes: requires an explicit backup directory
python scripts/compact_conversations.py --agent <agent_id> --yes --backup-dir /tmp/backup
```

- Exactly one of `--agent <agent_id>` or `--all-agents` is required.
- Dry-run is the default: it prints one `DRY <key> ...` line per conversation
  plus a `TOTALS ...` line and performs zero writes.
- `--yes` requires `--backup-dir <dir>`. Before modifying a key, the original
  value is written as JSON into that directory and the backup path is printed
  (`BACKUP <path>`). Unchanged keys are skipped.
- TTL preservation: the original key TTL is captured with `TTL` before the
  write and restored after `set_messages` — `EXPIRE` for a positive TTL,
  `PERSIST` for no expiry (`-1`). A key that disappeared meanwhile (`-2`) is
  skipped.
- Safety: keys outside the conversation namespace and the protected `system`
  agent are skipped; every key is isolated in `try/except` so one failure does
  not abort the remaining keys; keys are never deleted and other Redis
  namespaces are never touched.

### Exit codes

| Code | Meaning |
| --- | --- |
| `0` | All processed keys succeeded (or there was nothing to do). |
| `1` | At least one key failed (partial failure); other keys still processed. |
| `2` | Aborted / invalid arguments (missing selector, `--yes` without `--backup-dir`, empty `--agent`, invalid backup directory, or scan failure). |

### Read-time uses

The same helpers are used at read time by the `why` plugin and the history
endpoint (`compact=true`), so legacy stored data is compacted on the way out
even before the backfill runs. Run the script in dry-run mode first, inspect
the totals, then apply with `--yes --backup-dir <dir>` on a backed-up target.
