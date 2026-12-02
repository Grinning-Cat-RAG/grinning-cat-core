"""Minimal manifest loader/validator for the ``converge`` tool.

The generated manifest lives outside the repository (by default at
``/root/git/plugins/converge.toml``) and is produced by
``converge.py classify --write``.  Mutable, hand-maintained fields
(``obsolete`` and ``moved_to``) live in a separate state overlay so a
regeneration never loses them.

This module is deliberately small and dependency-free: it only needs the
standard library (``tomllib`` on Python 3.11+).
"""

from __future__ import annotations

import os
import tempfile
import tomllib
from dataclasses import dataclass, field
from typing import Any

MANIFEST_VERSION = 1

VALID_KINDS = {
    "plugin",
    "tool",
    "consumer",
    "external",
    "third-party",
    "unmanaged",
}

VALID_STATUSES = {
    "canonical",
    "obsolete-fork",
    "third-party",
    "unresolved",
}

REQUIRED_FIELDS = (
    "path",
    "installed_id",
    "kind",
    "status",
    "canonical_url",
    "default_branch",
)


class ManifestError(Exception):
    """Raised when a manifest cannot be parsed or is structurally invalid."""


@dataclass
class Repo:
    """One fleet member described by the manifest."""

    name: str
    path: str
    installed_id: str
    kind: str
    status: str
    canonical_url: str
    default_branch: str
    origin_url: str = ""
    upstream_url: str = ""
    managed: bool = False
    protected: bool = False
    obsolete: bool = False
    moved_to: str = ""

    def effective_path(self) -> str:
        """Return the path that actually exists (``moved_to`` when set)."""
        return self.moved_to or self.path

    def is_skipped(self) -> bool:
        """A moved repo is deliberately skipped by drift checks."""
        return bool(self.moved_to)


@dataclass
class Manifest:
    """Parsed manifest plus its state overlay."""

    path: str
    version: int = MANIFEST_VERSION
    deployment_root: str = ""
    repos: list[Repo] = field(default_factory=list)
    state: dict[str, dict[str, Any]] = field(default_factory=dict)

    def by_name(self, name: str) -> Repo | None:
        for repo in self.repos:
            if repo.name == name:
                return repo
        return None

    def managed_plugins(self) -> list[Repo]:
        return [r for r in self.repos if r.managed and r.kind == "plugin"]


def _read_toml(path: str) -> dict[str, Any]:
    try:
        with open(path, "rb") as handle:
            return tomllib.load(handle)
    except FileNotFoundError as exc:
        raise ManifestError(f"file not found: {path}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ManifestError(f"invalid TOML in {path}: {exc}") from exc


def _require_fields(raw: dict[str, Any], index: int, path: str) -> str:
    """Enforce the presence of the mandatory keys in one ``[[repos]]`` table."""
    label = str(raw.get("name", "") or "").strip() or f"[[repos]] entry #{index}"
    for field_name in REQUIRED_FIELDS:
        if field_name not in raw:
            raise ManifestError(
                f"{label}: missing required field {field_name!r} in {path}"
            )
    return label


def _repo_from_dict(raw: dict[str, Any], state: dict[str, Any]) -> Repo:
    name = str(raw.get("name", "")).strip()
    state_entry = state.get(name, {}) if name else {}
    return Repo(
        name=name,
        path=str(raw.get("path", "")),
        installed_id=str(raw.get("installed_id", "") or ""),
        kind=str(raw.get("kind", "")),
        status=str(raw.get("status", "")),
        canonical_url=str(raw.get("canonical_url", "") or ""),
        default_branch=str(raw.get("default_branch", "") or ""),
        origin_url=str(raw.get("origin_url", "") or ""),
        upstream_url=str(raw.get("upstream_url", "") or ""),
        managed=bool(raw.get("managed", False)),
        protected=bool(raw.get("protected", False)),
        obsolete=bool(state_entry.get("obsolete", raw.get("obsolete", False))),
        moved_to=str(state_entry.get("moved_to", raw.get("moved_to", "")) or ""),
    )


def load(path: str, state_path: str | None = None) -> Manifest:
    """Load and merge ``converge.toml`` with its ``converge.state.toml``."""
    data = _read_toml(path)
    version = int(data.get("version", 0) or 0)
    if version != MANIFEST_VERSION:
        raise ManifestError(
            f"unsupported manifest version {version!r} in {path} "
            f"(expected {MANIFEST_VERSION})"
        )

    state: dict[str, Any] = {}
    if state_path is None:
        state_path = os.path.join(os.path.dirname(path), "converge.state.toml")
    if os.path.exists(state_path):
        state_data = _read_toml(state_path)
        state = dict(state_data.get("state", {}) or {})
    else:
        state_path = ""

    raw_repos = data.get("repos", [])
    if not isinstance(raw_repos, list):
        raise ManifestError(f"'repos' must be an array of tables in {path}")

    repos: list[Repo] = []
    seen_installed: dict[str, str] = {}
    for index, raw in enumerate(raw_repos):
        if not isinstance(raw, dict):
            raise ManifestError(f"each [[repos]] entry must be a table in {path}")
        label = _require_fields(raw, index, path)
        repo = _repo_from_dict(raw, state)
        if repo.installed_id:
            previous = seen_installed.get(repo.installed_id)
            if previous is not None:
                raise ManifestError(
                    f"{label}: duplicate installed_id {repo.installed_id!r} "
                    f"(also used by {previous}) in {path}"
                )
            seen_installed[repo.installed_id] = label
        repos.append(repo)

    return Manifest(
        path=path,
        version=version,
        deployment_root=str(data.get("deployment_root", "") or ""),
        repos=repos,
        state=state,
    )


def validate(manifest: Manifest) -> list[str]:
    """Return a list of human-readable validation errors (empty == valid)."""
    errors: list[str] = []
    seen_names: set[str] = set()
    seen_installed: dict[str, str] = {}

    for repo in manifest.repos:
        label = repo.name or "<unnamed>"

        if not repo.name:
            errors.append("[[repos]] entry without a name")
            continue
        if repo.name in seen_names:
            errors.append(f"{label}: duplicate repo name")
        seen_names.add(repo.name)

        if repo.kind not in VALID_KINDS:
            errors.append(f"{label}: invalid kind {repo.kind!r}")
        if repo.status not in VALID_STATUSES:
            errors.append(f"{label}: invalid status {repo.status!r}")

        if not repo.path:
            errors.append(f"{label}: missing required field 'path'")
        elif not os.path.isabs(repo.path):
            errors.append(f"{label}: 'path' must be absolute, got {repo.path!r}")

        for required in REQUIRED_FIELDS:
            if not hasattr(repo, required):
                errors.append(f"{label}: missing required field {required!r}")

        if repo.installed_id:
            previous = seen_installed.get(repo.installed_id)
            if previous is not None:
                errors.append(
                    f"{label}: duplicate installed_id {repo.installed_id!r} "
                    f"(also used by {previous})"
                )
            else:
                seen_installed[repo.installed_id] = label

        if repo.kind == "plugin" and repo.managed and not repo.installed_id:
            errors.append(f"{label}: managed plugin has no resolvable installed_id")

        if repo.status == "canonical" and not repo.canonical_url:
            errors.append(f"{label}: canonical repo has no canonical_url")

        if repo.is_skipped():
            # Deliberately moved to _obsolete/; the old path is allowed to be gone.
            continue

        if repo.path and os.path.isabs(repo.path) and not os.path.exists(repo.path):
            errors.append(f"{label}: path does not exist: {repo.path}")

        if (
            repo.managed
            and repo.kind == "plugin"
            and manifest.deployment_root
            and repo.installed_id
        ):
            target = os.path.join(manifest.deployment_root, repo.installed_id)
            if not os.path.isdir(target):
                errors.append(
                    f"{label}: installed_id {repo.installed_id!r} has no directory "
                    f"under {manifest.deployment_root}"
                )

    return errors


def _atomic_write(path: str, content: str) -> None:
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".converge-", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def write_manifest(path: str, content: str) -> None:
    """Atomically write the generated manifest text."""
    _atomic_write(path, content)


def ensure_state_file(path: str) -> bool:
    """Create the state overlay with ``[state]`` if it is absent."""
    if os.path.exists(path):
        return False
    _atomic_write(path, "[state]\n")
    return True
