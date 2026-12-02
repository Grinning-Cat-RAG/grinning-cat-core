"""``status`` and ``check`` renderers for the ``converge`` tool.

Both commands are strictly read-only: they only call :mod:`drift` (which itself
only runs local ``git`` queries and hashes files) and never write, never touch
the network, and never import CAT.  ``classify`` remains the only command that
may use the network.

JSON schemas (stable; extra top-level keys may be added, never removed)
------------------------------------------------------------------------
``status --json``::

    {
      "repos": [
        {
          "name": str,
          "kind": str,
          "status": str,
          "managed": bool,
          "findings": [
            {"repo": str, "check": str, "severity": str, "detail": str}, ...
          ]
        }, ...
      ],
      "summary": {"ok": bool, "errors": int, "warnings": int, "info": int},
      "remote_url": str
    }

``check --json``::

    {
      "ok": bool,
      "findings": [
        {"repo": str, "check": str, "severity": str, "detail": str}, ...
      ],
      "remote_url": str
    }

Exit codes
----------
``check``
    0  no ``error``/``warning`` findings (info-only is clean)
    1  at least one ``error`` or ``warning`` finding
    2  usage error (bad manifest, unknown ``--repo``/``--plugin`` filter)
    3  aborted (e.g. ``KeyboardInterrupt``)

``status``
    0  success
    2  usage error (bad manifest, unknown filter)
    3  aborted

``--strict-push`` narrows the findings to :data:`drift.STRICT_PUSH_CHECKS`
before both rendering and the exit decision, so an ``unpushed`` finding never
blocks a push (being ahead of the remote is expected at push time).
"""

from __future__ import annotations

import json
import os
import sys
from typing import Iterable, Sequence

if __package__:
    from . import drift, gitops
    from .manifest import Manifest, ManifestError, Repo, load
else:  # pragma: no cover - direct top-level import
    _PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _PARENT not in sys.path:
        sys.path.insert(0, _PARENT)
    from converge import drift, gitops  # type: ignore[no-redef]
    from converge.manifest import (  # type: ignore[no-redef]
        Manifest,
        ManifestError,
        Repo,
        load,
    )

EXIT_OK = 0
EXIT_DRIFT = 1
EXIT_USAGE = 2
EXIT_ABORTED = 3

_SEVERITY_ORDER = {"info": 1, "warning": 2, "error": 3}
_SEVERITY_LABEL = {0: "-", 1: "info", 2: "warning", 3: "error"}
_EXTERNAL_KINDS = frozenset({"external", "third-party"})


class FilterError(Exception):
    """Raised when a ``--repo``/``--plugin`` filter matches no manifest entry."""


def _normalize(value: str) -> str:
    """Compare ids regardless of ``_``/``-`` and case."""
    return value.strip().lower().replace("_", "-")


def _matches(repo: Repo, needle: str) -> bool:
    candidates = {
        repo.name,
        repo.installed_id,
        repo.path,
        repo.effective_path(),
        os.path.basename(repo.path.rstrip("/")),
        os.path.basename(repo.effective_path().rstrip("/")),
    }
    for candidate in candidates:
        if not candidate:
            continue
        if needle == candidate:
            return True
        if _normalize(needle) == _normalize(candidate):
            return True
    for candidate in (repo.path, repo.effective_path()):
        if not candidate:
            continue
        if os.path.normpath(needle) == os.path.normpath(candidate):
            return True
    return False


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
        matches = [candidate for candidate in selected if _matches(candidate, needle)]
        if not matches:
            raise FilterError(f"{label} {needle!r} matches no manifest entry")
        selected = matches
    return selected


def _serialize(findings: Iterable[drift.Finding]) -> list[dict[str, str]]:
    return [
        {
            "repo": finding.repo,
            "check": finding.check,
            "severity": finding.severity,
            "detail": finding.detail,
        }
        for finding in findings
    ]


def _summarize(findings: Sequence[drift.Finding]) -> dict[str, object]:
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


def _skip_findings(repo: Repo) -> bool:
    """Repos we only list, never inspect (external/protected/moved/non-git)."""
    if repo.is_skipped() or repo.protected or repo.kind in _EXTERNAL_KINDS:
        return True
    return not gitops.is_repo(repo.effective_path())


def _findings_for_repo(repo: Repo, deployment_root: str, core_version: str | None):
    if _skip_findings(repo):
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
        findings = _findings_for_repo(repo, root, core_version)
        all_findings.extend(findings)
        entries.append(
            {
                "name": repo.name,
                "kind": repo.kind,
                "status": repo.status,
                "managed": repo.managed,
                "findings": _serialize(findings),
            }
        )
    return {
        "repos": entries,
        "summary": _summarize(all_findings),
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
            findings.extend(_findings_for_repo(repo, root, core_version))
    else:
        findings = drift.findings_for_manifest(manifest, root, core_version)
    if strict_push:
        findings = [
            finding for finding in findings if finding.check in drift.STRICT_PUSH_CHECKS
        ]
    return findings


def check_payload(
    findings: Sequence[drift.Finding], *, remote_url: str = ""
) -> dict:
    """Build the ``check --json`` payload."""
    return {
        "ok": _summarize(findings)["ok"],
        "findings": _serialize(findings),
        "remote_url": remote_url,
    }


def _severity_of(item) -> str:
    if isinstance(item, dict):
        return str(item.get("severity", ""))
    return item.severity


def _worst(findings: Sequence[drift.Finding] | Sequence[dict]) -> str:
    rank = max((_SEVERITY_ORDER.get(_severity_of(f), 0) for f in findings), default=0)
    return _SEVERITY_LABEL[rank]


def _render_status_table(payload: dict) -> None:
    headers = ("NAME", "KIND", "STATUS", "MANAGED", "WORST", "N")
    rows = []
    for entry in payload["repos"]:
        findings = entry["findings"]
        rows.append(
            (
                entry["name"],
                entry["kind"],
                entry["status"],
                "yes" if entry["managed"] else "no",
                _worst(findings),
                str(len(findings)),
            )
        )
    widths = [
        max(len(str(row[index])) for row in (headers, *rows))
        for index in range(len(headers))
    ]

    def render(row: tuple[str, ...]) -> str:
        return "  ".join(
            str(cell).ljust(widths[index]) for index, cell in enumerate(row)
        ).rstrip()

    print(render(headers))
    for row in rows:
        print(render(row))
    _print_summary(payload["summary"])


def _print_summary(summary: dict) -> None:
    ok = "ok" if summary["ok"] else "drift"
    print(
        f"summary: {ok} errors={summary['errors']} "
        f"warnings={summary['warnings']} info={summary['info']}"
    )


def _resolve_paths(args) -> tuple[str, str]:
    manifest_path = args.manifest
    state_path = args.state
    if state_path is None:
        state_path = os.path.join(
            os.path.dirname(os.path.abspath(manifest_path)), "converge.state.toml"
        )
    return manifest_path, state_path


def _load(args) -> Manifest:
    manifest_path, state_path = _resolve_paths(args)
    return load(manifest_path, state_path)


def run_status(args) -> int:
    """Entry point for ``converge status``."""
    try:
        manifest = _load(args)
        repos = select_repos(manifest, repo=args.repo, plugin=args.plugin)
    except (ManifestError, FilterError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except KeyboardInterrupt:
        print("aborted", file=sys.stderr)
        return EXIT_ABORTED

    payload = status_payload(
        manifest,
        repos,
        deployment_root=args.deployment_root,
        core_version=args.core_version,
        remote_url=args.remote_url or "",
    )
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        _render_status_table(payload)
    return EXIT_OK


def run_check(args) -> int:
    """Entry point for ``converge check``."""
    try:
        manifest = _load(args)
        repos = select_repos(manifest, repo=args.repo, plugin=args.plugin)
    except (ManifestError, FilterError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except KeyboardInterrupt:
        print("aborted", file=sys.stderr)
        return EXIT_ABORTED

    filtered = bool(args.repo or args.plugin)
    try:
        findings = collect_findings(
            manifest,
            repos,
            filtered=filtered,
            deployment_root=args.deployment_root,
            core_version=args.core_version,
            strict_push=args.strict_push,
        )
    except KeyboardInterrupt:
        print("aborted", file=sys.stderr)
        return EXIT_ABORTED

    payload = check_payload(findings, remote_url=args.remote_url or "")
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        for finding in findings:
            print(f"{finding.severity} {finding.check} {finding.repo}: {finding.detail}")
        _print_summary(_summary_of(payload))
    return EXIT_OK if payload["ok"] else EXIT_DRIFT


def _summary_of(payload: dict) -> dict:
    counts = {"ok": payload["ok"], "errors": 0, "warnings": 0, "info": 0}
    for finding in payload["findings"]:
        severity = finding["severity"]
        if severity == "error":
            counts["errors"] += 1
        elif severity == "warning":
            counts["warnings"] += 1
        elif severity == "info":
            counts["info"] += 1
    return counts
