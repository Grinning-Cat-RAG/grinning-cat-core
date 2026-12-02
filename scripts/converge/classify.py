"""Classify the local repository fleet into the converge manifest.

Discovery covers every git repository under ``/root/git/plugins`` plus the
four top-level repositories (core, admin, SDK, RITA).  Deployed plugin
directories without a local source are recorded as ``kind=external``.

Networking is limited to the classification step.  The Grinning-Cat-RAG
counterpart of a DEH-RAG origin is probed over SSH, with ``gh repo view`` as a
definitive "does it exist" tie-breaker.  A probe that fails for network/auth
reasons yields ``status=unresolved`` instead of being mistaken for "no upstream
counterpart".
"""

from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timezone
from typing import Any

try:  # imported as ``converge.classify`` (tests, package mode)
    from .manifest import (
        MANIFEST_VERSION,
        Repo,
        ensure_state_file,
        write_manifest,
    )
except ImportError:  # run as a plain script (``python3 converge.py``)
    from manifest import (  # type: ignore[no-redef]
        MANIFEST_VERSION,
        Repo,
        ensure_state_file,
        write_manifest,
    )

PLUGINS_ROOT = "/root/git/plugins"
DEPLOYMENT_ROOT = "/root/DEV/data/grinning/plugins"
MANIFEST_PATH = os.path.join(PLUGINS_ROOT, "converge.toml")
STATE_PATH = os.path.join(PLUGINS_ROOT, "converge.state.toml")

TOP_LEVEL_REPOS = {
    "grinning-cat-core": ("/root/git/grinning-cat-core", "tool"),
    "grinning-cat-admin": ("/root/git/grinning-cat-admin", "tool"),
    "grinning-cat-python-sdk": ("/root/git/grinning-cat-python-sdk", "tool"),
    "chatbot-moodle-LTI": ("/root/git/chatbot-moodle-LTI", "consumer"),
}

# Explicitly out-of-scope repositories: never managed, never installed.
THIRD_PARTY_NAMES = {
    "DA_VEDERE",
    "OK",
    "GC---Exercise-Generator",
    "scripts",
}

_GIT_ENV = dict(os.environ, GIT_TERMINAL_PROMPT="0")


class NetworkCache:
    """Small cache for remote probes so each remote is queried once."""

    def __init__(self) -> None:
        self._probe: dict[str, str] = {}
        self._symref: dict[str, str] = {}
        self.warnings: list[str] = []
        self._warned: set[str] = set()

    def warn(self, message: str) -> None:
        if message not in self._warned:
            self.warnings.append(message)
            self._warned.add(message)

    def remote_probe(self, url: str) -> str:
        """Return ``exists``, ``missing`` or ``error`` for ``url``.

        ``missing`` is only returned when the remote is *definitively* absent
        (``git ls-remote`` reports "repository not found", or ``gh repo view``
        returns a 404).  Any auth/network failure is ``error`` so callers never
        confuse it with "there is no upstream".
        """
        if url in self._probe:
            return self._probe[url]
        outcome = self._probe_uncached(url)
        self._probe[url] = outcome
        return outcome

    def _probe_uncached(self, url: str) -> str:
        result = _run(
            ["git", "-c", "safe.directory=*", "ls-remote", url, "HEAD", "refs/heads/*"]
        )
        if result is not None and result.returncode == 0:
            return "exists"

        slug = _slug(url)
        if slug is not None:
            gh = _run(["gh", "repo", "view", f"{slug[1]}/{slug[2]}", "--json", "name"])
            if gh is not None:
                if gh.returncode == 0:
                    # SSH failed but the repo is real (auth/network on SSH only).
                    return "exists"
                if _looks_missing(gh.stderr):
                    return "missing"
                return "error"

        if result is not None and _looks_missing(result.stderr):
            return "missing"
        self.warn(f"could not determine whether {url} exists; marking unresolved")
        return "error"

    def remote_exists(self, url: str) -> bool:
        """Backward-compatible boolean view (``error`` counts as absent)."""
        return self.remote_probe(url) == "exists"

    def default_branch(self, url: str) -> str:
        if url in self._symref:
            return self._symref[url]
        branch = _resolve_default_branch(url, self)
        self._symref[url] = branch
        return branch


def _run(args: list[str], timeout: int = 25) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            env=_GIT_ENV,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None


def _git(path: str, *args: str) -> str:
    result = _run(["git", "-c", "safe.directory=*", "-C", path, *args])
    if result is None or result.returncode != 0:
        return ""
    return result.stdout.strip()


def _resolve_default_branch(url: str, cache: NetworkCache) -> str:
    result = _run(["git", "-c", "safe.directory=*", "ls-remote", "--symref", url, "HEAD"])
    if result is not None and result.returncode == 0:
        for line in result.stdout.splitlines():
            if line.startswith("ref:"):
                ref = line.split()[1]
                if ref.startswith("refs/heads/"):
                    return ref[len("refs/heads/") :]
    for branch in ("main", "master"):
        result = _run(["git", "-c", "safe.directory=*", "ls-remote", "--heads", url, branch])
        if result is not None and result.returncode == 0 and result.stdout.strip():
            return branch
    cache.warn(f"could not resolve default branch for {url}; falling back to 'main'")
    return "main"


def _local_branch(path: str) -> str:
    branch = _git(path, "symbolic-ref", "--short", "HEAD")
    if branch:
        return branch
    for candidate in ("main", "master"):
        if _git(path, "rev-parse", "--verify", f"refs/heads/{candidate}"):
            return candidate
    return "main"


def _slug(url: str) -> tuple[str, str, str] | None:
    """Return ``(host, org, name)`` for a git remote URL."""
    if not url:
        return None
    value = url.strip()
    if value.endswith(".git"):
        value = value[: -len(".git")]
    if value.startswith("git@") and ":" in value:
        host_part, path = value.split(":", 1)
        host = host_part[len("git@") :]
    elif "://" in value:
        rest = value.split("://", 1)[1]
        if "/" not in rest:
            return None
        host, path = rest.split("/", 1)
    else:
        return None
    parts = [part for part in path.split("/") if part]
    if len(parts) < 2:
        return None
    return host, parts[0], parts[-1]


def _https(slug: tuple[str, str, str]) -> str:
    host, org, name = slug
    return f"https://{host}/{org}/{name}"


def _ssh(slug: tuple[str, str, str]) -> str:
    host, org, name = slug
    return f"git@{host}:{org}/{name}.git"


# ``git ls-remote`` / ``gh`` phrases that mean "the repository truly does not
# exist", as opposed to an auth or network failure.  Kept narrow on purpose:
# a broad ``not found`` match would swallow genuine credential errors.
_MISSING_MARKERS = (
    "repository not found",
    "does not appear to be a git repository",
    "no such repository",
    "could not resolve to a repository",
)


def _looks_missing(stderr: str | None) -> bool:
    text = (stderr or "").lower()
    return any(marker in text for marker in _MISSING_MARKERS)


def _normalize_url(url: str) -> str:
    slug = _slug(url)
    return _https(slug) if slug else ""


def _read_plugin_json(path: str) -> dict[str, Any] | None:
    plugin_file = os.path.join(path, "plugin.json")
    if not os.path.isfile(plugin_file):
        return None
    try:
        with open(plugin_file, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _is_git_repo(path: str) -> bool:
    return os.path.exists(os.path.join(path, ".git"))


def _discover_local() -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    if os.path.isdir(PLUGINS_ROOT):
        for name in sorted(os.listdir(PLUGINS_ROOT)):
            path = os.path.join(PLUGINS_ROOT, name)
            if name.startswith(".") or not os.path.isdir(path):
                continue
            entries.append(_describe(name, path))
    for name, (path, _kind) in sorted(TOP_LEVEL_REPOS.items()):
        entries.append(_describe(name, path))
    return entries


def _describe(name: str, path: str) -> dict[str, Any]:
    return {
        "name": name,
        "path": os.path.abspath(path),
        "is_git": _is_git_repo(path),
        "origin": _git(path, "remote", "get-url", "origin") if _is_git_repo(path) else "",
        "plugin": _read_plugin_json(path),
    }


def _deployed() -> dict[str, dict[str, Any]]:
    deployed: dict[str, dict[str, Any]] = {}
    if not os.path.isdir(DEPLOYMENT_ROOT):
        return deployed
    for name in sorted(os.listdir(DEPLOYMENT_ROOT)):
        path = os.path.join(DEPLOYMENT_ROOT, name)
        if os.path.isdir(path):
            deployed[name] = _read_plugin_json(path) or {}
    return deployed


def _classify_status(
    name: str,
    origin: str,
    cache: NetworkCache,
) -> tuple[str, str, str]:
    """Return ``(status, canonical_url, upstream_url)``.

    Three outcomes per origin, never collapsing "check failed" into "absent":

    * Grinning-Cat-RAG origin: ``canonical`` when the repo exists, otherwise
      ``unresolved`` (a canonical repo that no longer exists is not canonical).
    * DEH-RAG origin: ``obsolete-fork`` when the Grinning-Cat-RAG counterpart
      exists, ``canonical`` only when it is *definitively* absent (DEH-RAG-born),
      and ``unresolved`` when the probe failed (network/auth).
    * Anything else: ``third-party``.
    """
    slug = _slug(origin)
    if slug is None:
        cache.warn(f"{name}: no origin remote; classified as third-party")
        return "third-party", "", ""

    _host, org, repo = slug

    if org == "Grinning-Cat-RAG":
        outcome = cache.remote_probe(_ssh(slug))
        if outcome == "exists":
            return "canonical", _https(slug), ""
        if outcome == "missing":
            cache.warn(
                f"{name}: origin {origin!r} does not exist; marking unresolved"
            )
        return "unresolved", "", ""

    if org == "DEH-RAG":
        upstream_slug = ("github.com", "Grinning-Cat-RAG", repo)
        upstream = _https(upstream_slug)
        outcome = cache.remote_probe(_ssh(upstream_slug))
        if outcome == "exists":
            return "obsolete-fork", upstream, upstream
        if outcome == "missing":
            return "canonical", _https(slug), ""
        cache.warn(
            f"{name}: could not verify Grinning-Cat-RAG counterpart "
            f"{upstream!r}; marking unresolved (not canonical)"
        )
        return "unresolved", "", upstream

    cache.warn(f"{name}: origin {origin!r} is not DEH-RAG/Grinning-Cat-RAG")
    return "third-party", "", ""


def _resolve_installed_id(
    entry: dict[str, Any],
    deployed: dict[str, dict[str, Any]],
    plugin_url_counts: dict[str, int],
) -> tuple[str, str]:
    """Return ``(installed_id, reason)`` following the documented precedence."""
    plugin = entry.get("plugin")
    if plugin is None:
        return "", "no plugin.json"

    plugin_id = str(plugin.get("id") or "").strip()
    if plugin_id:
        return plugin_id, "plugin.json.id"

    plugin_url = _normalize_url(str(plugin.get("plugin_url") or ""))
    if plugin_url and plugin_url_counts.get(plugin_url, 0) == 1:
        matches = [
            dep_name
            for dep_name, dep_plugin in deployed.items()
            if _normalize_url(str(dep_plugin.get("plugin_url") or "")) == plugin_url
        ]
        if len(matches) == 1:
            return matches[0], "deployed plugin_url"

    normalized = entry["name"].replace("-", "_")
    if normalized in deployed:
        return normalized, "normalized dir name"

    return "", "unresolved"


def _render_toml(repos: list[Repo], deployment_root: str) -> str:
    lines = [
        "# Generated by `scripts/converge/converge.py classify --write`.",
        "# Do not edit by hand: mutable state lives in converge.state.toml.",
        f"version = {MANIFEST_VERSION}",
        f"deployment_root = {json.dumps(deployment_root)}",
        f"generated_at = {json.dumps(datetime.now(timezone.utc).isoformat())}",
        "",
    ]
    for repo in repos:
        lines.extend(
            [
                "[[repos]]",
                f"name = {json.dumps(repo.name)}",
                f"path = {json.dumps(repo.path)}",
                f"installed_id = {json.dumps(repo.installed_id)}",
                f"kind = {json.dumps(repo.kind)}",
                f"status = {json.dumps(repo.status)}",
                f"origin_url = {json.dumps(repo.origin_url)}",
                f"canonical_url = {json.dumps(repo.canonical_url)}",
                f"upstream_url = {json.dumps(repo.upstream_url)}",
                f"default_branch = {json.dumps(repo.default_branch)}",
                f"managed = {str(repo.managed).lower()}",
                f"protected = {str(repo.protected).lower()}",
                "",
            ]
        )
    return "\n".join(lines)


def classify() -> tuple[list[Repo], list[str]]:
    """Discover and classify the fleet; return ``(repos, warnings)``."""
    cache = NetworkCache()
    deployed = _deployed()
    local = _discover_local()

    plugin_url_counts: dict[str, int] = {}
    for entry in local:
        if entry["plugin"] is None:
            continue
        purl = _normalize_url(str(entry["plugin"].get("plugin_url") or ""))
        if purl:
            plugin_url_counts[purl] = plugin_url_counts.get(purl, 0) + 1

    repos: list[Repo] = []
    claimed_deployed: set[str] = set()
    used_installed: dict[str, str] = {}

    for entry in local:
        name = entry["name"]
        plugin = entry["plugin"]
        status, canonical_url, upstream_url = _classify_status(
            name, entry["origin"], cache
        )

        installed_id, reason = _resolve_installed_id(
            entry, deployed, plugin_url_counts
        )

        if name in THIRD_PARTY_NAMES:
            kind = "third-party"
        elif name in TOP_LEVEL_REPOS:
            kind = TOP_LEVEL_REPOS[name][1]
        elif plugin is not None and installed_id in deployed:
            kind = "plugin"
        elif status == "third-party":
            kind = "third-party"
        else:
            kind = "unmanaged"

        managed = kind == "plugin" and bool(installed_id)
        if managed:
            if installed_id in used_installed:
                cache.warn(
                    f"{name}: installed_id {installed_id!r} already used by "
                    f"{used_installed[installed_id]}; demoting to unmanaged"
                )
                kind = "unmanaged"
                managed = False
            else:
                used_installed[installed_id] = name
                claimed_deployed.add(installed_id)

        if not installed_id and kind == "plugin":
            cache.warn(f"{name}: plugin has no resolvable installed_id")
        if kind == "unmanaged":
            cache.warn(f"{name}: local repo not deployed ({reason}); kind=unmanaged")

        branch_url = canonical_url or entry["origin"]
        default_branch = (
            cache.default_branch(branch_url)
            if branch_url
            else _local_branch(entry["path"])
        )

        repos.append(
            Repo(
                name=name,
                path=entry["path"],
                installed_id=installed_id,
                kind=kind,
                status=status,
                canonical_url=canonical_url,
                default_branch=default_branch,
                origin_url=entry["origin"],
                upstream_url=upstream_url,
                managed=managed,
                protected=kind in {"external", "third-party"},
            )
        )

    for dep_name in deployed:
        if dep_name in claimed_deployed:
            continue
        if any(repo.name == dep_name for repo in repos):
            continue
        cache.warn(f"{dep_name}: deployed with no local source; kind=external")
        repos.append(
            Repo(
                name=dep_name,
                path=os.path.abspath(os.path.join(DEPLOYMENT_ROOT, dep_name)),
                installed_id=dep_name,
                kind="external",
                status="third-party",
                canonical_url="",
                default_branch="",
                managed=False,
                protected=True,
            )
        )

    repos.sort(key=lambda repo: repo.name)
    return repos, cache.warnings


def write(
    repos: list[Repo],
    manifest_path: str = MANIFEST_PATH,
    state_path: str = STATE_PATH,
) -> tuple[str, bool]:
    """Write the manifest and create the state overlay if missing."""
    content = _render_toml(repos, DEPLOYMENT_ROOT)
    write_manifest(manifest_path, content)
    created_state = ensure_state_file(state_path)
    return content, created_state


def summary(repos: list[Repo]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for repo in repos:
        counts[repo.kind] = counts.get(repo.kind, 0) + 1
    return counts


def status_summary(repos: list[Repo]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for repo in repos:
        counts[repo.status] = counts.get(repo.status, 0) + 1
    return counts


def _under(path: str, root: str) -> bool:
    try:
        path_real = os.path.realpath(path)
        root_real = os.path.realpath(root)
        return os.path.commonpath([path_real, root_real]) == root_real
    except ValueError:
        return False


def diff_manifest(manifest: Any, generated: list[Repo]) -> list[str]:
    """Compare the on-disk fleet with a loaded manifest (read-only).

    Detects local repos missing from the manifest, manifest repos whose path
    vanished without a ``moved_to`` overlay, and changed identity fields.
    """
    errors: list[str] = []
    generated_by_name = {repo.name: repo for repo in generated}
    manifest_by_name = {repo.name: repo for repo in manifest.repos}

    for repo in generated:
        if repo.name in manifest_by_name:
            continue
        if _under(repo.path, DEPLOYMENT_ROOT):
            errors.append(
                f"{repo.name}: deployed plugin on disk is absent from the manifest"
            )
        else:
            errors.append(
                f"{repo.name}: local repo on disk is absent from the manifest"
            )

    for repo in manifest.repos:
        if repo.is_skipped():
            continue
        other = generated_by_name.get(repo.name)
        if other is None:
            if not os.path.exists(repo.path):
                errors.append(
                    f"{repo.name}: path no longer exists and has no moved_to: "
                    f"{repo.path}"
                )
            else:
                errors.append(
                    f"{repo.name}: listed in manifest but not discovered on disk"
                )
            continue
        for field in ("installed_id", "kind", "status"):
            current = getattr(repo, field)
            fresh = getattr(other, field)
            if current != fresh:
                errors.append(
                    f"{repo.name}: {field} changed from {current!r} to {fresh!r}"
                )

    return errors
