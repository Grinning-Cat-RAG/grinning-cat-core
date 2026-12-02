"""Shared helpers for the ``converge`` tool.

The exclude set, path normalization, id normalization and repo matching lived
in more than one module; they now have a single home here so drift, install and
the CLI cannot disagree about what "excluded" or "the same repo" means.
"""

from __future__ import annotations

import os

from .manifest import Repo

# Directory prefixes (with trailing slash) and the ``*.zip`` glob that are
# ignored on both sides of the installed-tree comparison.
EXCLUDES: frozenset[str] = frozenset(
    {
        "tests/",
        ".git/",
        ".venv/",
        "__pycache__/",
        ".omo/",
        ".opencode/",
        ".idea/",
        ".ruff_cache/",
        "node_modules/",
        "*.zip",
    }
)

_EXCLUDED_DIR_NAMES = frozenset(
    entry.rstrip("/") for entry in EXCLUDES if entry.endswith("/")
)


def normalize(value: str) -> str:
    """Compare repo ids regardless of ``_``/``-`` and case."""
    return value.strip().lower().replace("_", "-")


def normalize_path(relative_path: str) -> str:
    """Return a POSIX-style path with any leading ``./`` removed."""
    path = relative_path.replace(os.sep, "/")
    while path.startswith("./"):
        path = path[2:]
    return path


def is_excluded(relative_path: str, *, is_dir: bool = False) -> bool:
    """Return ``True`` when ``relative_path`` must not be installed/compared."""
    path = normalize_path(relative_path)
    if is_dir:
        return path.rstrip("/") in _EXCLUDED_DIR_NAMES
    if path.endswith(".zip"):
        return True
    for prefix in _EXCLUDED_DIR_NAMES:
        if path == prefix or path.startswith(prefix + "/"):
            return True
    return False


def _repo_candidates(repo: Repo, *, include_paths: bool) -> set[str]:
    candidates = {
        repo.name,
        repo.installed_id,
        os.path.basename(repo.path.rstrip("/")),
        os.path.basename(repo.effective_path().rstrip("/")),
    }
    if include_paths:
        candidates.update({repo.path, repo.effective_path()})
    return candidates


def repo_matches(repo: Repo, needle: str, *, include_paths: bool = False) -> bool:
    """Return ``True`` when ``needle`` names ``repo`` (name/id/basename/all)."""
    candidates = _repo_candidates(repo, include_paths=include_paths)
    for candidate in candidates:
        if not candidate:
            continue
        if needle == candidate:
            return True
        if normalize(needle) == normalize(candidate):
            return True
    if include_paths:
        for candidate in (repo.path, repo.effective_path()):
            if candidate and os.path.normpath(needle) == os.path.normpath(candidate):
                return True
    return False
