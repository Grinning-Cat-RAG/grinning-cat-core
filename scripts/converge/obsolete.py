"""``mark-obsolete`` and ``cleanup`` for the ``converge`` tool.

``mark_obsolete`` flips a DEH-RAG fork to ``obsolete=true`` in the state
overlay and drops an ``OBSOLETE.md`` marker, but only when the fork is a
genuine ``obsolete-fork`` whose ``canonical/<default_branch>`` tracking ref
already contains every local commit.  ``cleanup`` moves the marked forks into
``/root/git/_obsolete/<name>`` atomically and records ``moved_to`` in the
overlay.

Safety model
------------
* ``status`` must be ``obsolete-fork``; a DEH-RAG-born ``canonical`` repo is
  never marked or moved.
* The ``canonical/<default_branch>`` tracking ref must already exist locally
  and contain ``HEAD`` (zero un-upstreamed commits).  A missing ref is a clear
  usage error; this module never fetches.
* ``cleanup`` re-verifies status, un-upstreamed commits, a clean work tree and
  an absent target for every repo.  The ``OBSOLETE.md`` marker written by
  ``mark_obsolete`` is the one tolerated untracked/modified path.
* Nothing is written unless ``yes=True`` *and* ``dry_run=False``.  Each target
  is handled in isolation, so one refusal never aborts the rest.
* No CAT import, no network, no ``--force``.  The only writes are the state
  overlay, ``OBSOLETE.md`` and an ``os.rename`` within the same filesystem.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone

from . import gitops
from . import state as state_mod
from .install import ResolveError, resolve_repo
from .manifest import Manifest, Repo

DEFAULT_OBSOLETE_ROOT = "/root/git/_obsolete"
OBSOLETE_MARKER = "OBSOLETE.md"


class ObsoleteError(RuntimeError):
    """Base class for obsolete/cleanup failures."""


class ObsoleteUsageError(ObsoleteError):
    """A usage/setup error such as a wrong status or missing tracking ref."""


def _resolve(manifest: Manifest | None, repo: str | Repo) -> Repo:
    if isinstance(repo, Repo):
        return repo
    if manifest is None:
        raise ObsoleteUsageError("a manifest is required to resolve a repo by name")
    try:
        return resolve_repo(manifest, repo)
    except ResolveError as exc:
        raise ObsoleteUsageError(str(exc)) from exc


def _state_path(manifest: Manifest, state_path: str | None) -> str:
    if state_path:
        return state_path
    directory = os.path.dirname(os.path.abspath(manifest.path)) if manifest.path else "."
    return os.path.join(directory, "converge.state.toml")


def _tracking_ref(repo: Repo) -> str:
    branch = (repo.default_branch or "main").strip() or "main"
    return f"canonical/{branch}"


def _unupstreamed_count(path: str, tracking: str) -> int:
    counts = gitops.ahead_behind(path, "HEAD", tracking)
    if counts is None:
        raise ObsoleteUsageError(
            f"cannot compute un-upstreamed commits vs {tracking!r}"
        )
    return counts[0]


def _dirty_paths(path: str) -> list[str]:
    """Return dirty paths, ignoring the ``OBSOLETE.md`` marker only."""
    dirty: list[str] = []
    for line in gitops.status_porcelain(path):
        payload = line[3:].strip()
        if not payload:
            continue
        candidate = payload.split(" -> ")[-1].strip().strip('"')
        if candidate == OBSOLETE_MARKER:
            continue
        dirty.append(payload)
    return dirty


def _utc_date() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _marker_text(repo: Repo, date: str) -> str:
    return (
        "# Obsolete fork\n"
        "\n"
        "This repository has been superseded by its canonical upstream:\n"
        "\n"
        f"- Canonical: {repo.canonical_url}\n"
        f"- Marked obsolete: {date} (UTC)\n"
        "\n"
        "Every local improvement has been upstreamed.  This fork is kept only\n"
        "for historical reference and is scheduled to move to `_obsolete/`.\n"
    )


def _base_result(
    repo: Repo, path: str, *, state_path: str, dry_run: bool, target: str | None = None
) -> dict:
    return {
        "repo": repo.name,
        "path": path,
        "canonical_url": (repo.canonical_url or "").strip(),
        "target": target,
        "state_path": state_path,
        "status": "dry-run",
        "commands": [],
        "reason": None,
        "error": None,
        "moved_to": None,
        "dry_run": dry_run,
    }


def mark_obsolete(
    repo: str | Repo,
    *,
    manifest: Manifest,
    dry_run: bool = True,
    yes: bool = False,
    state_path: str | None = None,
) -> dict:
    """Mark a fully-upstreamed ``obsolete-fork`` as obsolete.

    Raises :class:`ObsoleteUsageError` when the repo is not an ``obsolete-fork``
    (never a DEH-RAG-born ``canonical`` repo), is not a git repository, or has
    no local ``canonical/<default_branch>`` tracking ref.  A fork with
    un-upstreamed commits, or one already marked, is returned as
    ``status="skipped"`` and nothing is written.
    """
    resolved = _resolve(manifest, repo)
    path = resolved.effective_path()
    resolved_state_path = _state_path(manifest, state_path)
    acting = yes and not dry_run
    result = _base_result(
        resolved, path, state_path=resolved_state_path, dry_run=not acting
    )

    if resolved.status == "unresolved":
        raise ObsoleteUsageError(
            f"{resolved.name}: status is 'unresolved' (canonical/upstream check "
            "failed); re-run `converge classify` before marking obsolete"
        )
    if resolved.status != "obsolete-fork":
        raise ObsoleteUsageError(
            f"{resolved.name}: status is {resolved.status!r}; only obsolete-fork "
            "repos may be marked obsolete (a DEH-RAG-born canonical repo is never marked)"
        )
    if resolved.moved_to:
        result["status"] = "skipped"
        result["reason"] = f"already moved to {resolved.moved_to}"
        result["moved_to"] = resolved.moved_to
        return result
    if not gitops.is_repo(path):
        raise ObsoleteUsageError(f"{resolved.name}: {path} is not a git repository")

    tracking = _tracking_ref(resolved)
    if gitops.rev_parse(path, tracking) is None:
        raise ObsoleteUsageError(
            f"{resolved.name}: tracking ref {tracking!r} not found; "
            f"run `git -C {path} fetch canonical "
            f"{tracking.split('/', 1)[1]}` first (mark-obsolete never fetches)"
        )

    ahead = _unupstreamed_count(path, tracking)
    result["commands"] = [
        f"write {resolved_state_path}: [state.{resolved.name}].obsolete = true",
        f"write {os.path.join(path, OBSOLETE_MARKER)}",
    ]

    if resolved.obsolete:
        result["status"] = "skipped"
        result["reason"] = "already marked obsolete"
        return result
    if ahead:
        result["status"] = "skipped"
        result["reason"] = (
            f"{ahead} un-upstreamed commit(s) vs {tracking}; "
            "refusing to mark obsolete"
        )
        return result
    if not acting:
        return result

    state = state_mod.load_state(resolved_state_path)
    state_mod.set_entry(state, resolved.name, obsolete=True)
    state_mod.write_state(resolved_state_path, state)
    manifest.state = state
    resolved.obsolete = True

    date = _utc_date()
    with open(os.path.join(path, OBSOLETE_MARKER), "w", encoding="utf-8") as handle:
        handle.write(_marker_text(resolved, date))

    result["status"] = "marked"
    result["dry_run"] = False
    return result


def _cleanup_one(
    repo: Repo,
    *,
    state: dict[str, dict],
    state_path: str,
    obsolete_root: str,
    acting: bool,
) -> dict:
    path = repo.effective_path()
    target = os.path.join(obsolete_root, repo.name)
    result = _base_result(
        repo, path, state_path=state_path, dry_run=not acting, target=target
    )
    result["commands"] = [f"os.rename({path!r}, {target!r})"]

    if repo.status != "obsolete-fork":
        result["status"] = "skipped"
        result["reason"] = (
            f"status {repo.status!r} is not obsolete-fork; "
            "refusing to move a canonical (DEH-RAG-born) repo"
        )
        return result
    if repo.moved_to:
        result["status"] = "skipped"
        result["reason"] = f"already moved to {repo.moved_to}"
        result["moved_to"] = repo.moved_to
        return result
    if not os.path.isdir(path):
        result["status"] = "error"
        result["error"] = f"source does not exist: {path}"
        return result
    if not gitops.is_repo(path):
        result["status"] = "error"
        result["error"] = f"not a git repository: {path}"
        return result

    tracking = _tracking_ref(repo)
    if gitops.rev_parse(path, tracking) is None:
        result["status"] = "error"
        result["error"] = (
            f"tracking ref {tracking!r} not found; fetch it first "
            "(cleanup never fetches)"
        )
        return result
    try:
        ahead = _unupstreamed_count(path, tracking)
    except ObsoleteUsageError as exc:
        result["status"] = "error"
        result["error"] = str(exc)
        return result
    if ahead:
        result["status"] = "skipped"
        result["reason"] = (
            f"{ahead} un-upstreamed commit(s) vs {tracking}; refusing to move"
        )
        return result

    dirty = _dirty_paths(path)
    if dirty:
        result["status"] = "skipped"
        result["reason"] = (
            "working tree is dirty; refusing to move ("
            + ", ".join(dirty[:3])
            + ("..." if len(dirty) > 3 else "")
            + ")"
        )
        return result

    if os.path.exists(target):
        result["status"] = "skipped"
        result["reason"] = f"target already exists: {target}"
        return result

    if not acting:
        return result

    os.makedirs(obsolete_root, exist_ok=True)
    os.rename(path, target)
    state_mod.set_entry(state, repo.name, obsolete=True, moved_to=target)
    state_mod.write_state(state_path, state)
    repo.moved_to = target

    result["status"] = "moved"
    result["dry_run"] = False
    result["moved_to"] = target
    return result


def cleanup(
    *,
    manifest: Manifest,
    dry_run: bool = True,
    yes: bool = False,
    obsolete_root: str | None = None,
    state_path: str | None = None,
) -> list[dict]:
    """Move every ``obsolete=true`` repo into ``obsolete_root`` atomically.

    Returns one result dict per candidate.  Each target is isolated: an
    unexpected failure is recorded as ``status="error"`` and the remaining
    repos are still processed.  Nothing is written unless ``yes=True`` *and*
    ``dry_run=False``.
    """
    root = obsolete_root or DEFAULT_OBSOLETE_ROOT
    resolved_state_path = _state_path(manifest, state_path)
    acting = yes and not dry_run
    state = state_mod.load_state(resolved_state_path)

    candidates: list[Repo] = []
    seen: set[str] = set()
    for repo in manifest.repos:
        if repo.obsolete:
            candidates.append(repo)
            seen.add(repo.name)

    results: list[dict] = []
    for name, entry in (manifest.state or {}).items():
        if name in seen or not (entry or {}).get("obsolete"):
            continue
        results.append(
            {
                "repo": name,
                "path": None,
                "canonical_url": "",
                "target": os.path.join(root, name),
                "state_path": resolved_state_path,
                "status": "error",
                "commands": [],
                "reason": None,
                "error": "obsolete state entry has no matching manifest repo",
                "moved_to": None,
                "dry_run": not acting,
            }
        )

    for repo in candidates:
        try:
            results.append(
                _cleanup_one(
                    repo,
                    state=state,
                    state_path=resolved_state_path,
                    obsolete_root=root,
                    acting=acting,
                )
            )
        except Exception as exc:  # per-target isolation, never abort the rest
            results.append(
                {
                    "repo": repo.name,
                    "path": repo.effective_path(),
                    "canonical_url": (repo.canonical_url or "").strip(),
                    "target": os.path.join(root, repo.name),
                    "state_path": resolved_state_path,
                    "status": "error",
                    "commands": [],
                    "reason": None,
                    "error": f"{type(exc).__name__}: {exc}",
                    "moved_to": None,
                    "dry_run": not acting,
                }
            )

    return results


__all__ = [
    "DEFAULT_OBSOLETE_ROOT",
    "OBSOLETE_MARKER",
    "ObsoleteError",
    "ObsoleteUsageError",
    "cleanup",
    "mark_obsolete",
]
