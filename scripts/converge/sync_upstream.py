"""``sync-upstream`` for the ``converge`` tool.

Reports how far the current branch is from ``canonical/<default_branch>`` and,
only when asked explicitly with ``rebase=True``, rebases the current branch
onto that tracking ref.  Reporting is the default and makes no writes; a rebase
is further gated behind ``yes=True`` and ``dry_run=False``.

Safety model
------------
* The ``canonical/<default_branch>`` tracking ref must already exist locally.
  A missing ref raises a clear :class:`SyncUsageError` telling the user to
  fetch it; this module never fetches implicitly.
* A rebase refuses a dirty work tree (no backup, no rebase started) and a
  detached ``HEAD``.
* Before rebasing it creates ``converge-backup/<UTC timestamp>`` at the old
  ``HEAD`` so the pre-rebase commit stays recoverable.
* A failed/conflicting rebase is aborted with ``git rebase --abort``; the
  backup branch is left in place and the result is ``status="aborted"``.
* Nothing here forces a push or rebase, imports CAT, or writes to the network.
  The only writes are the local backup branch and the rebase itself.
"""

from __future__ import annotations

import subprocess

from . import gitops
from .install import ResolveError, _utc_stamp, resolve_repo
from .manifest import Manifest, Repo

_SAFE = ("-c", "safe.directory=*")
_BACKUP_PREFIX = "converge-backup"


class SyncError(RuntimeError):
    """Base class for sync-upstream failures."""


class SyncUsageError(SyncError):
    """A usage/setup error such as a missing tracking ref (CLI: exit 2)."""


class SyncAbortError(SyncError):
    """A safety abort such as a dirty work tree (CLI: exit 3)."""


def _git(path: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *_SAFE, "-C", path, *args],
        capture_output=True,
        text=True,
        check=False,
    )


def _resolve(manifest: Manifest | None, repo: str | Repo) -> Repo:
    if isinstance(repo, Repo):
        return repo
    if manifest is None:
        raise SyncUsageError("a manifest is required to resolve a repo by name")
    try:
        return resolve_repo(manifest, repo)
    except ResolveError as exc:
        raise SyncUsageError(str(exc)) from exc


def _tracking_ref(resolved: Repo) -> str:
    default_branch = (resolved.default_branch or "main").strip() or "main"
    return f"canonical/{default_branch}"


def _next_backup_branch(path: str) -> str:
    stamp = _utc_stamp()
    candidate = f"{_BACKUP_PREFIX}/{stamp}"
    counter = 1
    while gitops.rev_parse(path, f"refs/heads/{candidate}") is not None:
        counter += 1
        candidate = f"{_BACKUP_PREFIX}/{stamp}-{counter}"
    return candidate


def _base_result(resolved: Repo, path: str, tracking: str) -> dict:
    return {
        "repo": resolved.name,
        "path": path,
        "branch": None,
        "tracking": tracking,
        "ahead": 0,
        "behind": 0,
        "status": "report",
        "commands": [],
        "backup_branch": None,
        "error": None,
        "dry_run": True,
    }


def sync_upstream(
    repo: str | Repo,
    *,
    manifest: Manifest | None,
    rebase: bool = False,
    dry_run: bool = True,
    yes: bool = False,
) -> dict:
    """Report ahead/behind and optionally rebase onto ``canonical/<default>``.

    Without ``rebase=True`` this only reports and makes no writes, regardless
    of ``dry_run``/``yes``.  With ``rebase=True`` the work is planned in a dry
    run and only performed when ``yes=True`` *and* ``dry_run=False``.
    """
    resolved = _resolve(manifest, repo)
    path = resolved.effective_path()
    if not gitops.is_repo(path):
        raise SyncUsageError(f"{resolved.name}: {path} is not a git repository")

    tracking = _tracking_ref(resolved)
    if gitops.rev_parse(path, tracking) is None:
        raise SyncUsageError(
            f"{resolved.name}: tracking ref {tracking!r} not found; "
            f"run `git -C {path} fetch canonical "
            f"{tracking.split('/', 1)[1]}` first (sync-upstream never fetches)"
        )

    counts = gitops.ahead_behind(path, "HEAD", tracking)
    if counts is None:
        raise SyncUsageError(
            f"{resolved.name}: cannot compute ahead/behind of HEAD vs {tracking!r}"
        )
    ahead, behind = counts

    result = _base_result(resolved, path, tracking)
    result["branch"] = gitops.branch(path)
    result["ahead"] = ahead
    result["behind"] = behind

    if not rebase:
        return result

    branch = result["branch"]
    acting = yes and not dry_run
    backup = _next_backup_branch(path)
    commands = [f"git branch {backup} HEAD", f"git rebase {tracking}"]
    result["backup_branch"] = backup
    result["commands"] = commands
    result["dry_run"] = not acting

    if not acting:
        result["status"] = "dry-run"
        return result

    if branch is None:
        raise SyncAbortError(
            f"{resolved.name}: HEAD is detached; check out a branch before rebasing"
        )
    if gitops.is_dirty(path):
        raise SyncAbortError(
            f"{resolved.name}: working tree is dirty; commit or stash before rebasing"
        )

    created = _git(path, "branch", backup, "HEAD")
    if created.returncode != 0:
        result["status"] = "error"
        result["error"] = (created.stderr or created.stdout or "").strip() or (
            f"git branch {backup} HEAD failed"
        )
        return result

    rebased = _git(path, "rebase", tracking)
    if rebased.returncode == 0:
        result["status"] = "rebase"
        result["dry_run"] = False
        return result

    _git(path, "rebase", "--abort")
    result["commands"] = [*commands, "git rebase --abort"]
    result["status"] = "aborted"
    result["dry_run"] = False
    detail = (rebased.stderr or rebased.stdout or "").strip()
    result["error"] = (
        f"rebase onto {tracking!r} failed and was aborted; "
        f"recover from {backup!r}" + (f": {detail}" if detail else "")
    )
    return result


__all__ = [
    "SyncAbortError",
    "SyncError",
    "SyncUsageError",
    "sync_upstream",
]
