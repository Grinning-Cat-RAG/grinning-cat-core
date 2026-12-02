"""Expected-tree planning for ``converge install`` (extract, prune, hash, diff).

Everything here is read-only with respect to the deployment: it extracts the
committed ref into a temporary directory inside the deployment root, removes
the files that must never ship, and computes the hashes/diff the caller uses.
"""

from __future__ import annotations

import hashlib
import io
import os
import shutil
import tarfile
import tempfile

from . import gitops
from .common import EXCLUDES, is_excluded
from .install_errors import InstallError
from .manifest import Repo

_TEMP_PREFIX = ".converge-"
_EXCLUDED_DIRS = frozenset(
    entry.rstrip("/") for entry in EXCLUDES if entry.endswith("/")
)


def join_relative(relative_dir: str, name: str) -> str:
    if relative_dir in ("", "."):
        return name
    return f"{relative_dir}/{name}"


def _remove(path: str) -> None:
    if os.path.islink(path) or not os.path.isdir(path):
        os.unlink(path)
    else:
        shutil.rmtree(path)


def prune_expected(root: str) -> list[str]:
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


def extract(archive_bytes: bytes, destination: str) -> None:
    with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:") as archive:
        try:
            archive.extractall(path=destination, filter="data")
        except TypeError:  # pragma: no cover - Python < 3.12
            archive.extractall(path=destination)


def tree_hashes(root: str) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        relative_dir = os.path.relpath(dirpath, root)
        dirnames[:] = [
            name
            for name in dirnames
            if not is_excluded(join_relative(relative_dir, name), is_dir=True)
        ]
        for filename in filenames:
            relative = join_relative(relative_dir, filename)
            if is_excluded(relative):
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


def diff_trees(expected: dict[str, str], actual: dict[str, str]) -> dict[str, object]:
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


def export_warnings(source: str) -> list[str]:
    warnings: list[str] = []
    for path in gitops.export_ignored_paths(source):
        if is_excluded(path):
            continue
        warnings.append(
            f"{path}: marked export-ignore, so it is omitted from the install"
        )
    return warnings


def extract_expected(
    source: str, ref: str, deployment_root: str, installed_id: str
) -> dict:
    """Extract ``git archive <ref>`` into a temp dir and hash the pruned tree."""
    parent = deployment_root if os.path.isdir(deployment_root) else tempfile.gettempdir()
    temporary = tempfile.mkdtemp(dir=parent, prefix=f"{_TEMP_PREFIX}{installed_id}-")
    try:
        extract(gitops.archive_bytes(source, ref), temporary)
        prune_expected(temporary)
        if os.path.exists(os.path.join(temporary, ".git")):
            raise InstallError("expected tree still contains .git")
        if os.path.exists(os.path.join(temporary, "tests")):
            raise InstallError("expected tree still contains tests/")
        return {"temporary": temporary, "hashes": tree_hashes(temporary)}
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def base_result(
    repo: Repo, source: str, target: str, ref: str, uid: int, gid: int
) -> dict:
    return {
        "repo": repo.name,
        "installed_id": repo.installed_id,
        "source": source,
        "target": target,
        "ref": ref,
        "status": "dry-run",
        "dry_run": True,
        "skipped": None,
        "changes": diff_trees({}, {}),
        "warnings": [],
        "dirty": False,
        "ignored_changes": [],
        "backup": None,
        "backup_ts": None,
        "uid": uid,
        "gid": gid,
    }


def skipped_result(
    repo: Repo,
    source: str,
    target: str,
    ref: str,
    uid: int,
    gid: int,
    reason: str,
) -> dict:
    result = base_result(repo, source, target, ref, uid, gid)
    result["status"] = "skipped"
    result["skipped"] = reason
    return result


def error_result(identifier: str | Repo, exc: Exception, uid: int, gid: int) -> dict:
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
        "changes": diff_trees({}, {}),
        "warnings": [],
        "dirty": False,
        "ignored_changes": [],
        "backup": None,
        "backup_ts": None,
        "uid": uid,
        "gid": gid,
        "error": str(exc),
        "error_type": type(exc).__name__,
    }
