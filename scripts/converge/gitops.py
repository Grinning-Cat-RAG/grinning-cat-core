"""Read-only git helpers for the ``converge`` tool.

Every invocation runs ``git -c safe.directory=* -C <path> ...`` so that repos
owned by another uid (the deployment runs as uid 65532) are still readable
without changing ownership.  Nothing here writes, fetches, or pushes: the
helpers only inspect local repository state.

The module is stdlib-only (``subprocess``) and never uses ``shell=True``.
"""

from __future__ import annotations

import os
import subprocess
from typing import Iterable

_SAFE = ("-c", "safe.directory=*")


class GitOpsError(RuntimeError):
    """Raised when a git command that must succeed does not."""


def _run(path: str | os.PathLike[str], args: Iterable[str], *, text: bool = True):
    command = [
        "git",
        *_SAFE,
        "-C",
        os.fspath(path),
        *args,
    ]
    return subprocess.run(command, capture_output=True, text=text, check=False)


def is_repo(path: str | os.PathLike[str]) -> bool:
    """Return ``True`` when ``path`` is inside a git work tree."""
    if not os.path.isdir(path):
        return False
    result = _run(path, ("rev-parse", "--is-inside-work-tree"))
    return result.returncode == 0 and result.stdout.strip() == "true"


def toplevel(path: str | os.PathLike[str]) -> str | None:
    """Return the work-tree root for ``path`` (``None`` when not a repo)."""
    result = _run(path, ("rev-parse", "--show-toplevel"))
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def branch(path: str | os.PathLike[str]) -> str | None:
    """Return the current branch name, or ``None`` when HEAD is detached."""
    result = _run(path, ("symbolic-ref", "--quiet", "--short", "HEAD"))
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def is_dirty(path: str | os.PathLike[str]) -> bool:
    """Return ``True`` when the work tree has staged/unstaged/untracked changes."""
    result = _run(path, ("status", "--porcelain"))
    if result.returncode != 0:
        return True
    return bool(result.stdout.strip())


def ahead_behind(
    path: str | os.PathLike[str], ref: str, upstream: str
) -> tuple[int, int] | None:
    """Return ``(ahead, behind)`` of ``ref`` relative to ``upstream``.

    ``ahead`` counts commits in ``ref`` not in ``upstream``; ``behind`` counts
    commits in ``upstream`` not in ``ref``.  A missing/empty upstream (or any
    unresolvable ref) returns ``None`` instead of raising, so callers can treat
    "no upstream" as a first-class state.
    """
    if not upstream:
        return None
    result = _run(
        path, ("rev-list", "--left-right", "--count", f"{ref}...{upstream}")
    )
    if result.returncode != 0:
        return None
    parts = result.stdout.split()
    if len(parts) != 2:
        return None
    try:
        return int(parts[0]), int(parts[1])
    except ValueError:
        return None


def rev_parse(path: str | os.PathLike[str], ref: str) -> str | None:
    """Resolve ``ref`` to a full commit-ish SHA (``None`` when unknown)."""
    result = _run(path, ("rev-parse", "--verify", "--quiet", ref))
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def archive_bytes(path: str | os.PathLike[str], ref: str) -> bytes:
    """Return ``git archive --format=tar <ref>`` output as bytes."""
    result = _run(path, ("archive", "--format=tar", ref), text=False)
    if result.returncode != 0:
        stderr = result.stderr.decode("utf-8", "replace").strip()
        raise GitOpsError(f"git archive {ref!r} failed in {os.fspath(path)}: {stderr}")
    return result.stdout


def ls_tree(path: str | os.PathLike[str], ref: str) -> list[str]:
    """Return the recursive file list of ``ref`` (paths relative to the root)."""
    result = _run(path, ("ls-tree", "-r", "--name-only", ref))
    if result.returncode != 0:
        stderr = result.stderr.strip()
        raise GitOpsError(f"git ls-tree {ref!r} failed in {os.fspath(path)}: {stderr}")
    return [line for line in result.stdout.splitlines() if line]


def status_porcelain(path: str | os.PathLike[str]) -> list[str]:
    """Return the raw ``git status --porcelain`` lines (empty when clean)."""
    result = _run(path, ("status", "--porcelain"))
    if result.returncode != 0:
        return []
    return [line for line in result.stdout.splitlines() if line]


def ls_files(path: str | os.PathLike[str]) -> list[str]:
    """Return the paths tracked in the index (``git ls-files``)."""
    result = _run(path, ("ls-files", "-z"), text=False)
    if result.returncode != 0:
        return []
    return [entry for entry in result.stdout.decode("utf-8", "replace").split("\0") if entry]


def export_ignored_paths(path: str | os.PathLike[str]) -> list[str]:
    """Return tracked paths marked ``export-ignore`` in ``.gitattributes``.

    Runs ``git check-attr export-ignore`` over the tracked files in bounded
    chunks (to stay below ``ARG_MAX``).  Attribute values ``unspecified`` and
    ``unset`` are not ignored; any other value (``set``, ``true``, ...) is.
    """
    files = ls_files(path)
    ignored: list[str] = []
    chunk_size = 400
    for start in range(0, len(files), chunk_size):
        chunk = files[start : start + chunk_size]
        result = _run(
            path, ("check-attr", "-z", "export-ignore", "--", *chunk), text=False
        )
        if result.returncode != 0:
            continue
        fields = result.stdout.decode("utf-8", "replace").split("\0")
        for index in range(0, len(fields) - 2, 3):
            candidate, _attribute, value = fields[index : index + 3]
            if candidate and value not in ("unspecified", "unset", ""):
                ignored.append(candidate)
    return ignored


def has_tag(path: str | os.PathLike[str], tag: str) -> bool:
    """Return ``True`` when ``tag`` exists locally."""
    result = _run(path, ("rev-parse", "--verify", "--quiet", f"refs/tags/{tag}"))
    return result.returncode == 0


def merge_base_is_ancestor(
    path: str | os.PathLike[str], ancestor: str, descendant: str
) -> bool:
    """Return ``True`` when ``ancestor`` is reachable from ``descendant``."""
    result = _run(path, ("merge-base", "--is-ancestor", ancestor, descendant))
    return result.returncode == 0


def resolve_default_branch(
    path: str | os.PathLike[str], remote: str = "origin"
) -> str:
    """Resolve the default branch, falling back to ``main`` then ``master``."""
    result = _run(
        path, ("symbolic-ref", "--short", f"refs/remotes/{remote}/HEAD")
    )
    if result.returncode == 0 and result.stdout.strip():
        candidate = result.stdout.strip()
        if "/" in candidate:
            candidate = candidate.split("/", 1)[1]
        if candidate:
            return candidate
    for candidate in ("main", "master"):
        if rev_parse(path, candidate) is not None:
            return candidate
    return "main"


def pre_push_refs(stdin_text: str) -> list[tuple[str, str, str, str]]:
    """Parse the lines git writes to a ``pre-push`` hook on stdin.

    Each non-empty, well-formed line becomes
    ``(local_ref, local_sha, remote_ref, remote_sha)``.  Blank or truncated
    lines are ignored.  Deletion pushes are preserved (``local_sha`` is the
    all-zero object name).
    """
    refs: list[tuple[str, str, str, str]] = []
    for raw_line in stdin_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 4:
            continue
        refs.append((parts[0], parts[1], parts[2], parts[3]))
    return refs
