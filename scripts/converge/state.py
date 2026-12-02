"""Read/write the mutable ``converge.state.toml`` overlay.

The overlay is deliberately tiny::

    [state]

    [state."cat-foo"]
    obsolete = true
    moved_to = "/root/git/_obsolete/cat-foo"

``tomllib`` can read it, but the standard library has no TOML writer, so this
module provides a minimal one for the value types the overlay uses (booleans,
strings, integers, floats, lists and nested tables).  Writing loads the whole
``[state]`` table first and re-emits it, so unrelated entries and unknown keys
are preserved across a mutation.
"""

from __future__ import annotations

import json
import os
import tempfile
import tomllib
from typing import Any

_BARE_KEY = set(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
)


class StateError(RuntimeError):
    """Raised when the state overlay cannot be parsed or serialized."""


def load_state(path: str) -> dict[str, dict[str, Any]]:
    """Return the ``[state]`` table of ``path`` (empty when absent)."""
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "rb") as handle:
            data = tomllib.load(handle)
    except tomllib.TOMLDecodeError as exc:
        raise StateError(f"invalid TOML in {path}: {exc}") from exc
    state = data.get("state", {})
    if not isinstance(state, dict):
        raise StateError(f"'state' must be a table in {path}")
    return {str(name): dict(entry or {}) for name, entry in state.items()}


def _toml_key(key: str) -> str:
    if key and all(character in _BARE_KEY for character in key):
        return key
    return json.dumps(key, ensure_ascii=False)


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    if isinstance(value, dict):
        inner = ", ".join(
            f"{_toml_key(str(key))} = {_toml_value(item)}"
            for key, item in value.items()
        )
        return "{ " + inner + " }" if inner else "{}"
    raise StateError(f"cannot serialize {type(value).__name__} to TOML")


def render_state(state: dict[str, dict[str, Any]]) -> str:
    """Serialize a ``[state]`` mapping to TOML text."""
    lines = ["[state]"]
    for name, entry in state.items():
        lines.append("")
        lines.append(f"[state.{_toml_key(str(name))}]")
        for key, value in (entry or {}).items():
            lines.append(f"{_toml_key(str(key))} = {_toml_value(value)}")
    lines.append("")
    return "\n".join(lines)


def write_state(path: str, state: dict[str, dict[str, Any]]) -> None:
    """Atomically write ``state`` as the ``[state]`` table of ``path``."""
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".converge-state-", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(render_state(state))
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def set_entry(
    state: dict[str, dict[str, Any]], name: str, **values: Any
) -> dict[str, Any]:
    """Merge ``values`` into ``state[name]`` and return the updated entry."""
    entry = dict(state.get(name, {}))
    entry.update(values)
    state[name] = entry
    return entry


__all__ = [
    "StateError",
    "load_state",
    "render_state",
    "set_entry",
    "write_state",
]
