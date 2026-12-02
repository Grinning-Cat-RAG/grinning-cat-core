"""JSON payloads and read-only selection for ``converge status``/``check``."""

from __future__ import annotations

import os
from typing import Iterable, Sequence

from . import drift, gitops
from .common import repo_matches
from .manifest import Manifest, Repo, load

_EXTERNAL_KINDS = frozenset({"external", "third-party"})


def resolve_paths(args) -> tuple[str, str]:
    manifest_path = args.manifest
    state_path = args.state
    if state_path is None:
        state_path = os.path.join(
            os.path.dirname(os.path.abspath(manifest_path)), "converge.state.toml"
        )
    return manifest_path, state_path


def load_manifest(args) -> Manifest:
    manifest_path, state_path = resolve_paths(args)
    return load(manifest_path, state_path)


class FilterError(Exception):
    """Raised when a ``--repo``/``--plugin`` filter matches no manifest entry."""


def select_repos(
    manifest: Manifest, *, repo: str | None = None, plugin: str | None = None
) -> list[Repo]:
    """Return the repos matching the filters (all repos when none is given).

    A filter matches ``name``, ``installed_id``, their normalized form
    (``_``/``-`` swapped), the local path, or its basename.  A filter that
    matches nothing raises :class:`FilterError` so the CLI can exit 2 with a
    clear message instead of a traceback.
    """
    selected = list(manifest.repos)
    for needle, label in ((repo, "--repo"), (plugin, "--plugin")):
        if not needle:
            continue
        matches = [
            candidate
            for candidate in selected
            if repo_matches(candidate, needle, include_paths=True)
        ]
        if not matches:
            raise FilterError(f"{label} {needle!r} matches no manifest entry")
        selected = matches
    return selected


def serialize(findings: Iterable[drift.Finding]) -> list[dict[str, str]]:
    return [
        {
            "repo": finding.repo,
            "check": finding.check,
            "severity": finding.severity,
            "detail": finding.detail,
        }
        for finding in findings
    ]


def summarize(findings: Sequence[drift.Finding]) -> dict[str, object]:
    counts = {"error": 0, "warning": 0, "info": 0}
    for finding in findings:
        if finding.severity in counts:
            counts[finding.severity] += 1
    return {
        "ok": counts["error"] == 0 and counts["warning"] == 0,
        "errors": counts["error"],
        "warnings": counts["warning"],
        "info": counts["info"],
    }


def skip_findings(repo: Repo) -> bool:
    """Repos we only list, never inspect (external/protected/moved/non-git)."""
    if repo.is_skipped() or repo.protected or repo.kind in _EXTERNAL_KINDS:
        return True
    return not gitops.is_repo(repo.effective_path())


def findings_for_repo(repo: Repo, deployment_root: str, core_version: str | None):
    if skip_findings(repo):
        return []
    return drift.findings_for_repo(repo, deployment_root, core_version)


def status_payload(
    manifest: Manifest,
    repos: Sequence[Repo],
    *,
    deployment_root: str | None = None,
    core_version: str | None = None,
    remote_url: str = "",
) -> dict:
    """Build the ``status --json`` payload (no I/O besides read-only git)."""
    root = deployment_root or manifest.deployment_root
    entries: list[dict] = []
    all_findings: list[drift.Finding] = []
    for repo in repos:
        findings = findings_for_repo(repo, root, core_version)
        all_findings.extend(findings)
        entries.append(
            {
                "name": repo.name,
                "kind": repo.kind,
                "status": repo.status,
                "managed": repo.managed,
                "findings": serialize(findings),
            }
        )
    return {
        "repos": entries,
        "summary": summarize(all_findings),
        "remote_url": remote_url,
    }


def collect_findings(
    manifest: Manifest,
    repos: Sequence[Repo],
    *,
    filtered: bool,
    deployment_root: str | None = None,
    core_version: str | None = None,
    strict_push: bool = False,
) -> list[drift.Finding]:
    """Return the findings for ``check`` (optionally narrowed to push checks)."""
    root = deployment_root or manifest.deployment_root
    if filtered:
        findings: list[drift.Finding] = []
        for repo in repos:
            findings.extend(findings_for_repo(repo, root, core_version))
    else:
        findings = drift.findings_for_manifest(manifest, root, core_version)
    if strict_push:
        findings = [
            finding for finding in findings if finding.check in drift.STRICT_PUSH_CHECKS
        ]
    return findings


def check_payload(
    findings: Sequence[drift.Finding],
    *,
    remote_url: str = "",
    ok: bool | None = None,
) -> dict:
    """Build the ``check --json`` payload."""
    return {
        "ok": summarize(findings)["ok"] if ok is None else ok,
        "findings": serialize(findings),
        "remote_url": remote_url,
    }


def managed_plugin_names(manifest: Manifest) -> set[str]:
    """Names of every managed, non-protected, non-skipped plugin repo."""
    return {
        repo.name
        for repo in manifest.managed_plugins()
        if not repo.protected and not repo.is_skipped()
    }


def blocking_findings(
    findings: Sequence[drift.Finding], plugin_names: set[str]
) -> list[drift.Finding]:
    """Return the findings that make ``check`` exit 1.

    A finding blocks when it is an ``error`` (any repo), or when it is a
    ``dirty``/``unpushed``/``branch`` finding on a managed plugin.  Tool,
    consumer, unmanaged, ``external``/``third-party`` and ``version_not_tagged``
    findings are reported but never block.
    """
    plugin_blocking_checks = frozenset({"dirty", "unpushed", "branch"})
    return [
        finding
        for finding in findings
        if finding.severity == "error"
        or (
            finding.check in plugin_blocking_checks
            and finding.repo in plugin_names
        )
    ]
