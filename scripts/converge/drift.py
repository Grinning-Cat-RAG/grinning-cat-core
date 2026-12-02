"""Read-only drift comparison for the ``converge`` tool.

The functions here only inspect state: local git metadata, the committed tree
(``git archive``) and the deployed plugin directory.  They never write, never
touch the network, and never import CAT or a plugin.  Every check is expressed
as a :class:`Finding` so the CLI can render/exit-code it uniformly.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import tarfile
import tomllib
from dataclasses import dataclass

from . import gitops
from .manifest import Manifest, Repo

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

# Checks the pre-push hook enforces.  ``unpushed`` is deliberately absent: at
# push time being ahead of the remote is the expected state.  So is
# ``version_not_tagged``: release hygiene is reported but never blocks a push.
STRICT_PUSH_CHECKS: frozenset[str] = frozenset(
    {
        "dirty",
        "detached",
        "branch",
        "installed_content_mismatch",
        "installed_missing",
    }
)

_EXCLUDED_DIR_NAMES = {
    entry.rstrip("/") for entry in EXCLUDES if entry.endswith("/")
}

_CORE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
_MAX_DETAIL_PATHS = 10


@dataclass(frozen=True)
class Finding:
    """One drift observation for one repo."""

    repo: str
    check: str
    severity: str
    detail: str


def _normalize(relative_path: str) -> str:
    path = relative_path.replace(os.sep, "/")
    while path.startswith("./"):
        path = path[2:]
    return path


def _is_excluded(relative_path: str, *, is_dir: bool = False) -> bool:
    path = _normalize(relative_path)
    if is_dir:
        return path.rstrip("/") in _EXCLUDED_DIR_NAMES
    if path.endswith(".zip"):
        return True
    for prefix in _EXCLUDED_DIR_NAMES:
        if path == prefix or path.startswith(prefix + "/"):
            return True
    return False


def _summarize(paths: list[str]) -> str:
    ordered = sorted(paths)
    shown = ordered[:_MAX_DETAIL_PATHS]
    suffix = "" if len(ordered) <= _MAX_DETAIL_PATHS else " ..."
    return f"{len(ordered)} file(s): {', '.join(shown)}{suffix}"


def _archive_hashes(raw: bytes) -> dict[str, str]:
    hashes: dict[str, str] = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as archive:
        for member in archive.getmembers():
            if not member.isfile():
                continue
            name = _normalize(member.name)
            if _is_excluded(name):
                continue
            handle = archive.extractfile(member)
            if handle is None:
                continue
            hashes[name] = hashlib.sha256(handle.read()).hexdigest()
    return hashes


def _installed_hashes(root: str) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            name for name in dirnames if not _is_excluded(name, is_dir=True)
        ]
        for filename in filenames:
            absolute = os.path.join(dirpath, filename)
            relative = _normalize(os.path.relpath(absolute, root))
            if _is_excluded(relative):
                continue
            try:
                with open(absolute, "rb") as handle:
                    hashes[relative] = hashlib.sha256(handle.read()).hexdigest()
            except OSError:
                continue
    return hashes


def _installed_findings(repo: Repo, deployment_root: str) -> list[Finding]:
    if not repo.installed_id:
        return []
    source = repo.effective_path()
    if not os.path.isdir(source):
        return []

    expected = _archive_hashes(gitops.archive_bytes(source, "HEAD"))
    installed_dir = os.path.join(deployment_root, repo.installed_id)
    actual = _installed_hashes(installed_dir) if os.path.isdir(installed_dir) else {}

    findings: list[Finding] = []
    missing = [path for path in expected if path not in actual]
    if missing:
        findings.append(
            Finding(repo.name, "installed_missing", "error", _summarize(missing))
        )

    mismatched = [
        path
        for path in expected
        if path in actual and expected[path] != actual[path]
    ]
    if mismatched:
        findings.append(
            Finding(
                repo.name,
                "installed_content_mismatch",
                "error",
                _summarize(mismatched),
            )
        )

    extras = [path for path in actual if path not in expected]
    if extras:
        findings.append(
            Finding(repo.name, "installed_extra", "info", _summarize(extras))
        )

    if os.path.exists(os.path.join(installed_dir, ".git")):
        findings.append(
            Finding(
                repo.name,
                "installed_has_git",
                "error",
                ".git present in the installed tree",
            )
        )
    if os.path.isdir(os.path.join(installed_dir, "tests")):
        findings.append(
            Finding(
                repo.name,
                "installed_has_tests",
                "error",
                "tests/ present in the installed tree",
            )
        )

    return findings


def _read_plugin_json(repo: Repo) -> dict:
    path = os.path.join(repo.effective_path(), "plugin.json")
    try:
        with open(path, "rb") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _parse_version(value: str) -> tuple[int, ...] | None:
    parts = re.findall(r"\d+", str(value))
    if not parts:
        return None
    return tuple(int(part) for part in parts)


def _version_tuple(value: str, length: int) -> tuple[int, ...]:
    parsed = _parse_version(value) or ()
    padded = list(parsed[:length])
    padded.extend([0] * (length - len(padded)))
    return tuple(padded)


def _compare_versions(left: str, right: str) -> int:
    left_parts = _parse_version(left) or ()
    right_parts = _parse_version(right) or ()
    length = max(len(left_parts), len(right_parts))
    left_padded = _version_tuple(left, length)
    right_padded = _version_tuple(right, length)
    if left_padded < right_padded:
        return -1
    if left_padded > right_padded:
        return 1
    return 0


def _core_version(core_version: str | None, core_root: str) -> str | None:
    if core_version:
        return core_version
    pyproject = os.path.join(core_root, "pyproject.toml")
    try:
        with open(pyproject, "rb") as handle:
            data = tomllib.load(handle)
        version = data.get("project", {}).get("version")
        if version:
            return str(version)
    except (OSError, tomllib.TOMLDecodeError):
        pass

    init_file = os.path.join(core_root, "cat", "__init__.py")
    try:
        with open(init_file, "r", encoding="utf-8") as handle:
            match = re.search(
                r"^__version__\s*=\s*[\"']([^\"']+)[\"']", handle.read(), re.MULTILINE
            )
        if match:
            return match.group(1)
    except OSError:
        pass
    return None


def _metadata_findings(repo: Repo, core_version: str | None) -> list[Finding]:
    findings: list[Finding] = []
    metadata = _read_plugin_json(repo)

    version = metadata.get("version")
    if version:
        version = str(version)
        tagged = gitops.has_tag(repo.effective_path(), f"v{version}") or gitops.has_tag(
            repo.effective_path(), version
        )
        if not tagged:
            findings.append(
                Finding(
                    repo.name,
                    "version_not_tagged",
                    "warning",
                    f"version {version} has no matching git tag at HEAD",
                )
            )

    minimum = metadata.get("min_cat_version") or metadata.get("minCatVersion")
    if minimum:
        minimum = str(minimum)
        core = _core_version(core_version, _CORE_ROOT)
        if core and _compare_versions(minimum, core) > 0:
            findings.append(
                Finding(
                    repo.name,
                    "min_cat_version",
                    "error",
                    f"requires CAT >= {minimum}, core is {core}",
                )
            )

    return findings


def _git_findings(repo: Repo) -> list[Finding]:
    path = repo.effective_path()
    if repo.kind in {"external", "third-party"} or not gitops.is_repo(path):
        return []

    findings: list[Finding] = []

    if gitops.is_dirty(path):
        findings.append(
            Finding(repo.name, "dirty", "warning", "working tree has changes")
        )

    current = gitops.branch(path)
    if current is None:
        findings.append(
            Finding(repo.name, "detached", "warning", "HEAD is detached")
        )
    else:
        allowed = current in {"main", "master"} or current.startswith("feat/")
        if not allowed:
            findings.append(
                Finding(
                    repo.name,
                    "branch",
                    "warning",
                    f"branch {current!r} is not main/master or feat/*",
                )
            )

        ahead_behind = gitops.ahead_behind(path, current, f"origin/{current}")
        if ahead_behind is None:
            ahead_behind = gitops.ahead_behind(path, current, "@{u}")
        if ahead_behind is None:
            findings.append(
                Finding(
                    repo.name,
                    "unpushed",
                    "info",
                    "no upstream tracking ref",
                )
            )
        elif ahead_behind[0] > 0:
            findings.append(
                Finding(
                    repo.name,
                    "unpushed",
                    "warning",
                    f"{ahead_behind[0]} commit(s) ahead of upstream",
                )
            )

    if repo.status == "obsolete-fork":
        upstream = f"canonical/{repo.default_branch}"
        canonical = gitops.ahead_behind(path, "HEAD", upstream)
        if canonical is None:
            findings.append(
                Finding(
                    repo.name,
                    "obsolete_fork_unupstreamed",
                    "info",
                    f"no canonical tracking ref ({upstream})",
                )
            )
        elif canonical[0] > 0:
            findings.append(
                Finding(
                    repo.name,
                    "obsolete_fork_unupstreamed",
                    "warning",
                    f"{canonical[0]} commit(s) not upstreamed to {upstream}",
                )
            )

    return findings


def findings_for_repo(
    repo: Repo,
    deployment_root: str,
    core_version: str | None = None,
) -> list[Finding]:
    """Return every drift finding for a single repo (read-only)."""
    findings: list[Finding] = []
    if repo.installed_id and os.path.isdir(deployment_root):
        findings.extend(_installed_findings(repo, deployment_root))
    findings.extend(_git_findings(repo))
    findings.extend(_metadata_findings(repo, core_version))
    if repo.status == "unresolved":
        findings.append(
            Finding(
                repo.name,
                "status_unresolved",
                "warning",
                "canonical/upstream existence could not be determined; "
                "re-run `converge classify`",
            )
        )
    return findings


def _unmanaged_findings(manifest: Manifest, deployment_root: str) -> list[Finding]:
    if not os.path.isdir(deployment_root):
        return []
    claimed = {repo.installed_id for repo in manifest.repos if repo.installed_id}
    findings: list[Finding] = []
    for name in sorted(os.listdir(deployment_root)):
        absolute = os.path.join(deployment_root, name)
        if not os.path.isdir(absolute):
            continue
        if name in claimed:
            continue
        findings.append(
            Finding(
                name,
                "unmanaged_installed",
                "info",
                f"{name} exists in the deployment but is not in the manifest",
            )
        )
    return findings


def findings_for_manifest(
    manifest: Manifest,
    deployment_root: str | None = None,
    core_version: str | None = None,
) -> list[Finding]:
    """Return every drift finding for all non-skipped repos in ``manifest``."""
    root = deployment_root or manifest.deployment_root
    findings: list[Finding] = []
    for repo in manifest.repos:
        if repo.is_skipped():
            continue
        if repo.protected:
            continue
        findings.extend(findings_for_repo(repo, root, core_version))
    findings.extend(_unmanaged_findings(manifest, root))
    return findings
