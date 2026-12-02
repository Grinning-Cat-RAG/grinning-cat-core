"""Deterministic install of a local plugin repo into the deployment tree.

``install`` builds the expected tree from a committed ref (``git archive``),
strips the build/test junk that must never ship, dry-runs by default, and on
``--yes`` swaps the result into place atomically with a timestamped backup and
the deployment uid/gid.  Nothing here touches the network, restarts a
container, imports CAT, or writes to git.

The tree/hash/diff planning lives in :mod:`install_plan`; the backup, rename,
chown and rollback write path lives in :mod:`install_apply`.  This module is
the orchestrator and keeps the public API stable.

Safety model
------------
* The temporary tree is created *inside* ``deployment_root`` so the final
  ``os.replace`` stays on one filesystem (atomic rename).
* The current installed directory is moved to
  ``<backup_root>/reconcile-<UTC timestamp>/<installed_id>/`` before the new
  tree is renamed in; any failure rolls the old tree back.
* Writes only happen when ``yes=True`` *and* ``dry_run=False``.  A dry run
  extracts into a temporary directory and removes it again.
* Ownership of the installed tree is set recursively to ``uid:gid`` (default
  the container ``nonroot`` account, 65532:65532); failure aborts the install.
"""

from __future__ import annotations

import os
import shutil
from typing import Iterable, Sequence

from . import gitops
from .common import repo_matches
from .install_apply import (
    apply_install,
    apply_restore,
    default_backup_root,
    utc_stamp,
)
from .install_errors import (
    DirtyTreeError as DirtyTreeError,
    InstallError as InstallError,
    OwnershipError as OwnershipError,
    ResolveError as ResolveError,
)
from .install_plan import (
    base_result,
    diff_trees,
    error_result,
    export_warnings,
    extract_expected,
    skipped_result,
    tree_hashes,
)
from .manifest import Manifest, Repo

DEFAULT_UID = 65532
DEFAULT_GID = 65532

_SKIP_KINDS = frozenset({"external", "third-party"})

# Kept importable for sync_upstream (historical private name).
_utc_stamp = utc_stamp


def resolve_repo(manifest: Manifest, identifier: str | Repo) -> Repo:
    """Resolve ``identifier`` to a repo by name, installed_id or path basename."""
    if isinstance(identifier, Repo):
        return identifier
    if manifest is None:
        raise ResolveError("a manifest is required to resolve a repo by name")
    for repo in manifest.repos:
        if repo_matches(repo, identifier):
            return repo
    raise ResolveError(f"repo {identifier!r} matches no manifest entry")


def install(
    repo: str | Repo,
    deployment_root: str,
    *,
    manifest: Manifest | None = None,
    ref: str = "HEAD",
    dry_run: bool = True,
    yes: bool = False,
    allow_dirty: bool = False,
    backup_root: str | None = None,
    uid: int = DEFAULT_UID,
    gid: int = DEFAULT_GID,
    _stamp: str | None = None,
) -> dict:
    """Install one repo into ``deployment_root/<installed_id>``.

    Returns a result dict; raises :class:`InstallError` (or a subclass) for a
    genuine abort.  ``external``/``third-party``/``protected`` repos and repos
    without an ``installed_id`` are reported as ``status="skipped"``.
    """
    if manifest is None and not isinstance(repo, Repo):
        raise ResolveError("a manifest is required to resolve a repo by name")
    resolved = resolve_repo(manifest, repo)
    source = resolved.effective_path()
    deployment_root = os.path.abspath(deployment_root)
    target = os.path.join(deployment_root, resolved.installed_id)
    backup_root = backup_root or default_backup_root(deployment_root)

    if resolved.kind in _SKIP_KINDS:
        return skipped_result(
            resolved, source, target, ref, uid, gid, f"kind={resolved.kind} is not installed"
        )
    if resolved.protected:
        return skipped_result(resolved, source, target, ref, uid, gid, "repo is protected")
    if resolved.is_skipped():
        return skipped_result(
            resolved, source, target, ref, uid, gid, "repo is moved/obsolete"
        )
    if not resolved.installed_id:
        return skipped_result(
            resolved, source, target, ref, uid, gid, "no installed_id"
        )
    if not gitops.is_repo(source):
        raise InstallError(f"{source} is not a git repository")
    if not resolved.installed_id or os.path.basename(target) in ("", ".", ".."):
        raise InstallError(f"refusing unsafe install target {target!r}")

    result = base_result(resolved, source, target, ref, uid, gid)
    result["warnings"] = export_warnings(source)

    dirty = gitops.is_dirty(source)
    if dirty:
        if not allow_dirty:
            raise DirtyTreeError(
                f"{resolved.name}: working tree is dirty; commit or use allow_dirty"
            )
        result["dirty"] = True
        result["ignored_changes"] = gitops.status_porcelain(source)

    if ref == "HEAD" and gitops.rev_parse(source, "HEAD") is None:
        raise InstallError(f"{resolved.name}: HEAD does not resolve to a commit")

    expected_hashes = extract_expected(source, ref, deployment_root, resolved.installed_id)
    temporary = expected_hashes["temporary"]
    try:
        expected = expected_hashes["hashes"]
        actual = tree_hashes(target) if os.path.isdir(target) else {}
        result["changes"] = diff_trees(expected, actual)

        act = yes and not dry_run
        result["dry_run"] = not act
        if not act:
            return result

        backup_ts, backup_path = apply_install(
            name=resolved.name,
            target=target,
            temporary=temporary,
            deployment_root=deployment_root,
            backup_root=backup_root,
            stamp=_stamp,
            uid=uid,
            gid=gid,
        )
        temporary = None
        result["status"] = "installed"
        result["backup"] = backup_path
        result["backup_ts"] = backup_ts
        return result
    finally:
        if temporary and os.path.isdir(temporary):
            shutil.rmtree(temporary, ignore_errors=True)


def install_many(
    identifiers: Iterable[str | Repo],
    deployment_root: str,
    *,
    manifest: Manifest | None = None,
    ref: str = "HEAD",
    dry_run: bool = True,
    yes: bool = False,
    allow_dirty: bool = False,
    backup_root: str | None = None,
    uid: int = DEFAULT_UID,
    gid: int = DEFAULT_GID,
) -> list[dict]:
    """Install several repos, isolating failures to a single target.

    All targets share one backup timestamp so a batch lands in a single
    ``reconcile-<ts>`` directory.  One failing target never aborts the rest;
    each failure becomes an ``status="error"`` result with ``error`` text.
    """
    stamp = utc_stamp()
    results: list[dict] = []
    for identifier in identifiers:
        try:
            results.append(
                install(
                    identifier,
                    deployment_root,
                    manifest=manifest,
                    ref=ref,
                    dry_run=dry_run,
                    yes=yes,
                    allow_dirty=allow_dirty,
                    backup_root=backup_root,
                    uid=uid,
                    gid=gid,
                    _stamp=stamp,
                )
            )
        except Exception as exc:  # per-target isolation
            results.append(error_result(identifier, exc, DEFAULT_UID, DEFAULT_GID))
    return results


def restore(
    backup_ts: str,
    deployment_root: str,
    *,
    install_ids: Sequence[str] | None = None,
    backup_root: str | None = None,
    dry_run: bool = True,
    yes: bool = False,
    uid: int = DEFAULT_UID,
    gid: int = DEFAULT_GID,
) -> list[dict]:
    """Copy a backup back into the deployment tree atomically.

    ``backup_ts`` is the ``reconcile-<timestamp>`` directory name returned by
    :func:`install` (a bare timestamp is also accepted).  When ``install_ids``
    is omitted every backed-up plugin is restored.
    """
    deployment_root = os.path.abspath(deployment_root)
    backup_root = backup_root or default_backup_root(deployment_root)
    backup_dir = os.path.join(backup_root, backup_ts)
    if not os.path.isdir(backup_dir):
        alternate = os.path.join(backup_root, f"reconcile-{backup_ts}")
        if os.path.isdir(alternate):
            backup_dir = alternate
        else:
            raise InstallError(f"backup not found: {backup_dir}")

    if install_ids is None:
        install_ids = sorted(
            name
            for name in os.listdir(backup_dir)
            if os.path.isdir(os.path.join(backup_dir, name))
        )

    results: list[dict] = []
    for installed_id in install_ids:
        source = os.path.join(backup_dir, installed_id)
        target = os.path.join(deployment_root, installed_id)
        item = {
            "installed_id": installed_id,
            "source": source,
            "target": target,
            "status": "dry-run",
            "dry_run": True,
            "uid": uid,
            "gid": gid,
        }
        if not os.path.isdir(source):
            item["status"] = "error"
            item["error"] = f"backup for {installed_id!r} not found"
            results.append(item)
            continue
        if not (yes and not dry_run):
            results.append(item)
            continue

        apply_restore(source, target, deployment_root, installed_id, uid, gid)
        item["status"] = "restored"
        item["dry_run"] = False
        results.append(item)
    return results
