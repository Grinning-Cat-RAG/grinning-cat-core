"""Atomic apply/rollback for ``converge install`` and ``converge install --restore``.

The write path: timestamped backup, atomic rename, recursive chown, and a full
rollback of the previous tree when anything fails.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from datetime import datetime, timezone

from .install_errors import InstallError, OwnershipError

_RESTORE_PREFIX = ".converge-restore-"


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def default_backup_root(deployment_root: str) -> str:
    parent = os.path.dirname(os.path.abspath(deployment_root).rstrip("/"))
    return os.path.join(parent, "plugin-backups")


def chown_tree(root: str, uid: int, gid: int) -> None:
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


def new_backup_path(backup_root: str, stamp: str, installed_id: str) -> tuple[str, str]:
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


def apply_install(
    *,
    name: str,
    target: str,
    temporary: str,
    deployment_root: str,
    backup_root: str,
    stamp: str | None,
    uid: int,
    gid: int,
) -> tuple[str | None, str | None]:
    """Swap ``temporary`` into ``target``, rolling back the old tree on failure."""
    os.makedirs(deployment_root, exist_ok=True)
    backup_ts = None
    backup_path = None
    if os.path.isdir(target):
        stamp = stamp or utc_stamp()
        backup_ts, backup_path = new_backup_path(
            backup_root, stamp, os.path.basename(target)
        )
        os.makedirs(os.path.dirname(backup_path), exist_ok=True)
        if os.path.exists(backup_path):
            raise InstallError(f"backup target already exists: {backup_path}")
        os.replace(target, backup_path)

    try:
        os.replace(temporary, target)
        chown_tree(target, uid, gid)
    except Exception as exc:
        if os.path.exists(target):
            shutil.rmtree(target, ignore_errors=True)
        if backup_path and os.path.exists(backup_path):
            os.replace(backup_path, target)
        if isinstance(exc, InstallError):
            raise
        raise InstallError(f"{name}: install failed: {exc}") from exc
    return backup_ts, backup_path


def apply_restore(
    source: str, target: str, deployment_root: str, installed_id: str, uid: int, gid: int
) -> None:
    """Copy a backup back into ``target`` atomically, rolling back on failure."""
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
        chown_tree(target, uid, gid)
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
