"""Deterministic install of a local plugin repo into the deployment tree.

``install`` builds the expected tree from a committed ref (``git archive``),
strips the build/test junk that must never ship, dry-runs by default, and on
``--yes`` swaps the result into place atomically with a timestamped backup and
the deployment uid/gid.  Nothing here touches the network, restarts a
container, imports CAT, or writes to git.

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

import hashlib
import io
import os
import shutil
import tarfile
import tempfile
from datetime import datetime, timezone
from typing import Iterable, Sequence

from . import drift, gitops
from .manifest import Manifest, Repo

DEFAULT_UID = 65532
DEFAULT_GID = 65532

_SKIP_KINDS = frozenset({"external", "third-party"})
_TEMP_PREFIX = ".converge-"
_RESTORE_PREFIX = ".converge-restore-"

_EXCLUDED_DIRS = frozenset(
    entry.rstrip("/") for entry in drift.EXCLUDES if entry.endswith("/")
)


class InstallError(RuntimeError):
    """Base class for install-time failures (CLI maps it to an abort)."""


class ResolveError(InstallError):
    """A repo identifier did not resolve to a manifest entry."""


class DirtyTreeError(InstallError):
    """The source work tree has uncommitted changes (no ``allow_dirty``)."""


class OwnershipError(InstallError):
    """The installed tree could not be chowned to the deployment uid/gid."""


def _normalize(value: str) -> str:
    return value.strip().lower().replace("_", "-")


def resolve_repo(manifest: Manifest, identifier: str | Repo) -> Repo:
    """Resolve ``identifier`` to a repo by name, installed_id or path basename."""
    if isinstance(identifier, Repo):
        return identifier
    if manifest is None:
        raise ResolveError("a manifest is required to resolve a repo by name")
    needle = _normalize(identifier)
    for repo in manifest.repos:
        candidates = {
            repo.name,
            repo.installed_id,
            os.path.basename(repo.path.rstrip("/")),
            os.path.basename(repo.effective_path().rstrip("/")),
        }
        if identifier in candidates or needle in {_normalize(c) for c in candidates if c}:
            return repo
    raise ResolveError(f"repo {identifier!r} matches no manifest entry")


def _join(relative_dir: str, name: str) -> str:
    if relative_dir in ("", "."):
        return name
    return f"{relative_dir}/{name}"


def _is_excluded(relative_path: str, *, is_dir: bool = False) -> bool:
    path = relative_path.replace(os.sep, "/")
    while path.startswith("./"):
        path = path[2:]
    if is_dir:
        return path.rstrip("/") in _EXCLUDED_DIRS
    if path.endswith(".zip"):
        return True
    for prefix in _EXCLUDED_DIRS:
        if path == prefix or path.startswith(prefix + "/"):
            return True
    return False


def _remove(path: str) -> None:
    if os.path.islink(path) or not os.path.isdir(path):
        os.unlink(path)
    else:
        shutil.rmtree(path)


def _prune_expected(root: str) -> list[str]:
    """Delete the exclude set from an extracted tree and return what changed."""
    removed: list[str] = []
    for name in sorted(os.listdir(root)):
        if name in _EXCLUDED_DIRS:
            _remove(os.path.join(root, name))
            removed.append(f"{name}/")
    for dirpath, _dirnames, filenames in os.walk(root):
        for filename in filenames:
            if filename.endswith(".zip"):
                absolute = os.path.join(dirpath, filename)
                os.unlink(absolute)
                removed.append(os.path.relpath(absolute, root))
    return removed


def _extract(archive_bytes: bytes, destination: str) -> None:
    with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:") as archive:
        try:
            archive.extractall(path=destination, filter="data")
        except TypeError:  # pragma: no cover - Python < 3.12
            archive.extractall(path=destination)


def _tree_hashes(root: str) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        relative_dir = os.path.relpath(dirpath, root)
        dirnames[:] = [
            name
            for name in dirnames
            if not _is_excluded(_join(relative_dir, name), is_dir=True)
        ]
        for filename in filenames:
            relative = _join(relative_dir, filename)
            if _is_excluded(relative):
                continue
            absolute = os.path.join(dirpath, filename)
            if os.path.islink(absolute):
                hashes[relative] = "link:" + os.readlink(absolute)
                continue
            try:
                with open(absolute, "rb") as handle:
                    hashes[relative] = hashlib.sha256(handle.read()).hexdigest()
            except OSError:
                continue
    return hashes


def _diff(expected: dict[str, str], actual: dict[str, str]) -> dict[str, object]:
    added = sorted(set(expected) - set(actual))
    missing = sorted(set(actual) - set(expected))
    changed = sorted(
        path for path in expected if path in actual and expected[path] != actual[path]
    )
    return {
        "added": len(added),
        "missing": len(missing),
        "changed": len(changed),
        "expected": len(expected),
        "installed": len(actual),
        "added_paths": added,
        "missing_paths": missing,
        "changed_paths": changed,
    }


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def _default_backup_root(deployment_root: str) -> str:
    parent = os.path.dirname(os.path.abspath(deployment_root).rstrip("/"))
    return os.path.join(parent, "plugin-backups")


def _export_warnings(source: str) -> list[str]:
    warnings: list[str] = []
    for path in gitops.export_ignored_paths(source):
        if _is_excluded(path):
            continue
        warnings.append(
            f"{path}: marked export-ignore, so it is omitted from the install"
        )
    return warnings


def _chown_tree(root: str, uid: int, gid: int) -> None:
    failures: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        for name in [*dirnames, *filenames]:
            absolute = os.path.join(dirpath, name)
            try:
                os.chown(absolute, uid, gid, follow_symlinks=False)
            except OSError as exc:
                failures.append(f"{absolute}: {exc}")
        try:
            os.chown(dirpath, uid, gid, follow_symlinks=False)
        except OSError as exc:
            failures.append(f"{dirpath}: {exc}")
    if failures:
        raise OwnershipError(
            f"could not set ownership to {uid}:{gid}: " + "; ".join(failures[:5])
        )


def _base_result(repo: Repo, source: str, target: str, ref: str, uid: int, gid: int) -> dict:
    return {
        "repo": repo.name,
        "installed_id": repo.installed_id,
        "source": source,
        "target": target,
        "ref": ref,
        "status": "dry-run",
        "dry_run": True,
        "skipped": None,
        "changes": _diff({}, {}),
        "warnings": [],
        "dirty": False,
        "ignored_changes": [],
        "backup": None,
        "backup_ts": None,
        "uid": uid,
        "gid": gid,
    }


def _skipped_result(repo: Repo, source: str, target: str, ref: str, uid: int, gid: int, reason: str) -> dict:
    result = _base_result(repo, source, target, ref, uid, gid)
    result["status"] = "skipped"
    result["skipped"] = reason
    return result


def _new_backup_path(backup_root: str, stamp: str, installed_id: str) -> tuple[str, str]:
    """Return ``(backup_ts, backup_path)``, avoiding an existing plugin target.

    The timestamp directory is shared across a batch; only a genuine collision
    on the same plugin id forces a suffixed timestamp.
    """
    candidate = stamp
    counter = 1
    while os.path.exists(os.path.join(backup_root, candidate, installed_id)):
        counter += 1
        candidate = f"{stamp}-{counter}"
    return candidate, os.path.join(backup_root, candidate, installed_id)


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
    backup_root = backup_root or _default_backup_root(deployment_root)

    if resolved.kind in _SKIP_KINDS:
        return _skipped_result(
            resolved, source, target, ref, uid, gid, f"kind={resolved.kind} is not installed"
        )
    if resolved.protected:
        return _skipped_result(resolved, source, target, ref, uid, gid, "repo is protected")
    if resolved.is_skipped():
        return _skipped_result(
            resolved, source, target, ref, uid, gid, "repo is moved/obsolete"
        )
    if not resolved.installed_id:
        return _skipped_result(
            resolved, source, target, ref, uid, gid, "no installed_id"
        )
    if not gitops.is_repo(source):
        raise InstallError(f"{source} is not a git repository")
    if not resolved.installed_id or os.path.basename(target) in ("", ".", ".."):
        raise InstallError(f"refusing unsafe install target {target!r}")

    result = _base_result(resolved, source, target, ref, uid, gid)
    result["warnings"] = _export_warnings(source)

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

    expected_hashes = _extract_expected(source, ref, deployment_root, resolved.installed_id)
    temporary = expected_hashes["temporary"]
    try:
        expected = expected_hashes["hashes"]
        actual = _tree_hashes(target) if os.path.isdir(target) else {}
        result["changes"] = _diff(expected, actual)

        act = yes and not dry_run
        result["dry_run"] = not act
        if not act:
            return result

        os.makedirs(deployment_root, exist_ok=True)
        backup_ts = None
        backup_path = None
        if os.path.isdir(target):
            stamp = _stamp or _utc_stamp()
            backup_ts, backup_path = _new_backup_path(
                backup_root, stamp, resolved.installed_id
            )
            os.makedirs(os.path.dirname(backup_path), exist_ok=True)
            if os.path.exists(backup_path):
                raise InstallError(f"backup target already exists: {backup_path}")
            os.replace(target, backup_path)

        try:
            os.replace(temporary, target)
            temporary = None
            _chown_tree(target, uid, gid)
        except Exception as exc:
            if os.path.exists(target):
                shutil.rmtree(target, ignore_errors=True)
            if backup_path and os.path.exists(backup_path):
                os.replace(backup_path, target)
            if isinstance(exc, InstallError):
                raise
            raise InstallError(f"{resolved.name}: install failed: {exc}") from exc

        result["status"] = "installed"
        result["backup"] = backup_path
        result["backup_ts"] = backup_ts
        return result
    finally:
        if temporary and os.path.isdir(temporary):
            shutil.rmtree(temporary, ignore_errors=True)


def _extract_expected(
    source: str, ref: str, deployment_root: str, installed_id: str
) -> dict:
    """Extract ``git archive <ref>`` into a temp dir and hash the pruned tree."""
    parent = deployment_root if os.path.isdir(deployment_root) else tempfile.gettempdir()
    temporary = tempfile.mkdtemp(dir=parent, prefix=f"{_TEMP_PREFIX}{installed_id}-")
    try:
        _extract(gitops.archive_bytes(source, ref), temporary)
        _prune_expected(temporary)
        if os.path.exists(os.path.join(temporary, ".git")):
            raise InstallError("expected tree still contains .git")
        if os.path.exists(os.path.join(temporary, "tests")):
            raise InstallError("expected tree still contains tests/")
        return {"temporary": temporary, "hashes": _tree_hashes(temporary)}
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def _error_result(identifier: str | Repo, exc: Exception) -> dict:
    name = identifier if isinstance(identifier, str) else identifier.name
    return {
        "repo": name,
        "installed_id": None,
        "source": None,
        "target": None,
        "ref": None,
        "status": "error",
        "dry_run": True,
        "skipped": None,
        "changes": _diff({}, {}),
        "warnings": [],
        "dirty": False,
        "ignored_changes": [],
        "backup": None,
        "backup_ts": None,
        "uid": DEFAULT_UID,
        "gid": DEFAULT_GID,
        "error": str(exc),
        "error_type": type(exc).__name__,
    }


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
    stamp = _utc_stamp()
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
            results.append(_error_result(identifier, exc))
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
    backup_root = backup_root or _default_backup_root(deployment_root)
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

        os.makedirs(deployment_root, exist_ok=True)
        temporary = tempfile.mkdtemp(
            dir=deployment_root, prefix=f"{_RESTORE_PREFIX}{installed_id}-"
        )
        staged = os.path.join(temporary, "tree")
        old = None
        try:
            shutil.copytree(source, staged, symlinks=True)
            if os.path.isdir(target):
                old = os.path.join(temporary, "old")
                os.replace(target, old)
            os.replace(staged, target)
            _chown_tree(target, uid, gid)
        except Exception as exc:
            if os.path.isdir(target):
                shutil.rmtree(target, ignore_errors=True)
            if old and os.path.exists(old):
                os.replace(old, target)
            if isinstance(exc, InstallError):
                raise
            raise InstallError(f"restore of {installed_id!r} failed: {exc}") from exc
        finally:
            shutil.rmtree(temporary, ignore_errors=True)
        item["status"] = "restored"
        item["dry_run"] = False
        results.append(item)
    return results
