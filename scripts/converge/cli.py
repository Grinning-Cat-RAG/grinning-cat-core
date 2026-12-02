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
    0  no blocking finding (``version_not_tagged``, tool/consumer/unmanaged and
       ``external``/``third-party`` findings never block)
    1  any ``error`` finding, or a ``dirty``/``unpushed``/``branch`` finding on
       a managed plugin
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
    from . import drift, gitops, hooks, install, obsolete, publish, sync_upstream
    from .manifest import Manifest, ManifestError, Repo, load
else:  # pragma: no cover - direct top-level import
    _PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _PARENT not in sys.path:
        sys.path.insert(0, _PARENT)
    from converge import (  # type: ignore[no-redef]
        drift,
        gitops,
        hooks,
        install,
        obsolete,
        publish,
        sync_upstream,
    )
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

# A ``dirty``/``unpushed``/``branch`` finding only blocks ``check`` when it
# belongs to a managed plugin (see :func:`blocking_findings`).
_PLUGIN_BLOCKING_CHECKS = frozenset({"dirty", "unpushed", "branch"})
_BAD_RESULT_STATUSES = frozenset({"error", "skipped", "blocked", "push_blocked"})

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
    findings: Sequence[drift.Finding],
    *,
    remote_url: str = "",
    ok: bool | None = None,
) -> dict:
    """Build the ``check --json`` payload."""
    return {
        "ok": _summarize(findings)["ok"] if ok is None else ok,
        "findings": _serialize(findings),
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
    return [
        finding
        for finding in findings
        if finding.severity == "error"
        or (finding.check in _PLUGIN_BLOCKING_CHECKS and finding.repo in plugin_names)
    ]


def _exit_for_results(results: Sequence[dict], acting: bool) -> int:
    """Map action results to an exit code (see the CLI exit-code contract)."""
    for result in results:
        status = result.get("status")
        if status == "error" or result.get("error_kind") in _BAD_RESULT_STATUSES:
            return EXIT_DRIFT
        if acting and status in _BAD_RESULT_STATUSES:
            return EXIT_DRIFT
    return EXIT_OK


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

    payload = check_payload(
        findings,
        remote_url=args.remote_url or "",
        ok=_check_ok(manifest, findings, strict_push=args.strict_push),
    )
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        for finding in findings:
            print(f"{finding.severity} {finding.check} {finding.repo}: {finding.detail}")
        _print_summary(_summary_of(payload))
    return EXIT_OK if payload["ok"] else EXIT_DRIFT


def _check_ok(
    manifest: Manifest,
    findings: Sequence[drift.Finding],
    *,
    strict_push: bool,
) -> bool:
    """Decide the ``check`` verdict under the agreed exit-code contract."""
    if strict_push:
        return not any(
            finding.severity in {"error", "warning"} for finding in findings
        )
    return not blocking_findings(findings, managed_plugin_names(manifest))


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


# ---------------------------------------------------------------------------
# Writing subcommands (dry-run by default; act only with ``--yes``)
# ---------------------------------------------------------------------------

def _emit(args, payload) -> None:
    if getattr(args, "json", False):
        print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
    else:
        _render_results(payload)


def _render_results(payload) -> None:
    results = payload if isinstance(payload, list) else [payload]
    for result in results:
        status = result.get("status", "")
        name = result.get("repo") or result.get("installed_id") or ""
        reason = (
            result.get("reason")
            or result.get("skipped")
            or result.get("error")
            or result.get("stderr")
            or ""
        )
        line = f"{status:16} {name}"
        if reason:
            line += f": {reason}"
        print(line.rstrip())
        for command in result.get("commands", []) or []:
            print(f"  {command}")
        if result.get("compare_url"):
            print(f"  compare: {result['compare_url']}")


def _fail(args, exc: BaseException, code: int, *, message: str | None = None) -> int:
    text = message or str(exc) or type(exc).__name__
    if getattr(args, "json", False):
        print(
            json.dumps(
                {"status": "error", "error": text, "exit_code": code},
                ensure_ascii=False,
            )
        )
    else:
        print(f"error: {text}", file=sys.stderr)
    return code


def run_install(args) -> int:
    """Entry point for ``converge install`` (and ``install --restore``)."""
    acting = bool(args.yes)
    try:
        manifest = _load(args)
        root = args.deployment_root or manifest.deployment_root
        if args.restore:
            results = install.restore(
                args.restore,
                root,
                install_ids=[args.repo] if args.repo else None,
                backup_root=args.backup_root,
                dry_run=not acting,
                yes=acting,
            )
        elif args.repo:
            results = [
                install.install(
                    args.repo,
                    root,
                    manifest=manifest,
                    ref=args.ref,
                    dry_run=not acting,
                    yes=acting,
                    allow_dirty=args.allow_dirty,
                    backup_root=args.backup_root,
                )
            ]
        else:
            identifiers = [
                repo
                for repo in manifest.managed_plugins()
                if not repo.protected and not repo.is_skipped()
            ]
            results = install.install_many(
                identifiers,
                root,
                manifest=manifest,
                ref=args.ref,
                dry_run=not acting,
                yes=acting,
                allow_dirty=args.allow_dirty,
                backup_root=args.backup_root,
            )
    except install.ResolveError as exc:
        return _fail(args, exc, EXIT_USAGE)
    except (install.DirtyTreeError, install.OwnershipError, install.InstallError) as exc:
        return _fail(args, exc, EXIT_ABORTED)
    except ManifestError as exc:
        return _fail(args, exc, EXIT_USAGE)
    except KeyboardInterrupt as exc:
        return _fail(args, exc, EXIT_ABORTED)

    _emit(args, results)
    return _exit_for_results(results, acting)


def run_publish(args) -> int:
    """Entry point for ``converge publish``."""
    acting = bool(args.yes)
    try:
        manifest = _load(args)
        if not args.repo:
            return _fail(args, ValueError("--repo is required"), EXIT_USAGE)
        result = publish.publish(
            args.repo,
            manifest=manifest,
            dry_run=not acting,
            yes=acting,
            open_pr=args.open_pr,
            add_remote=args.add_remote,
            run_tests=args.run_tests,
        )
    except publish.PublishUsageError as exc:
        return _fail(args, exc, EXIT_USAGE)
    except publish.PublishAbortError as exc:
        return _fail(args, exc, EXIT_ABORTED)
    except ManifestError as exc:
        return _fail(args, exc, EXIT_USAGE)
    except KeyboardInterrupt as exc:
        return _fail(args, exc, EXIT_ABORTED)

    _emit(args, result)
    return _exit_for_results([result], acting)


def run_release(args) -> int:
    """Entry point for ``converge release``."""
    acting = bool(args.yes)
    try:
        manifest = _load(args)
        if not args.repo:
            return _fail(args, ValueError("--repo is required"), EXIT_USAGE)
        result = publish.release(
            args.repo,
            manifest=manifest,
            dry_run=not acting,
            yes=acting,
        )
    except publish.PublishUsageError as exc:
        return _fail(args, exc, EXIT_USAGE)
    except publish.PublishAbortError as exc:
        return _fail(args, exc, EXIT_ABORTED)
    except ManifestError as exc:
        return _fail(args, exc, EXIT_USAGE)
    except KeyboardInterrupt as exc:
        return _fail(args, exc, EXIT_ABORTED)

    _emit(args, result)
    return _exit_for_results([result], acting)


def run_sync_upstream(args) -> int:
    """Entry point for ``converge sync-upstream``."""
    acting = bool(args.yes)
    try:
        manifest = _load(args)
        if not args.repo:
            return _fail(args, ValueError("--repo is required"), EXIT_USAGE)
        result = sync_upstream.sync_upstream(
            args.repo,
            manifest=manifest,
            rebase=args.rebase,
            dry_run=not acting,
            yes=acting,
        )
    except sync_upstream.SyncUsageError as exc:
        return _fail(args, exc, EXIT_USAGE)
    except sync_upstream.SyncAbortError as exc:
        return _fail(args, exc, EXIT_ABORTED)
    except ManifestError as exc:
        return _fail(args, exc, EXIT_USAGE)
    except KeyboardInterrupt as exc:
        return _fail(args, exc, EXIT_ABORTED)

    _emit(args, result)
    # ``sync-upstream`` without ``--rebase`` only reports and never writes.
    return _exit_for_results([result], acting and args.rebase)


def run_mark_obsolete(args) -> int:
    """Entry point for ``converge mark-obsolete``."""
    acting = bool(args.yes)
    try:
        manifest = _load(args)
        if not args.repo:
            return _fail(args, ValueError("--repo is required"), EXIT_USAGE)
        result = obsolete.mark_obsolete(
            args.repo,
            manifest=manifest,
            dry_run=not acting,
            yes=acting,
            state_path=args.state,
        )
    except obsolete.ObsoleteUsageError as exc:
        return _fail(args, exc, EXIT_USAGE)
    except obsolete.ObsoleteError as exc:
        return _fail(args, exc, EXIT_ABORTED)
    except ManifestError as exc:
        return _fail(args, exc, EXIT_USAGE)
    except KeyboardInterrupt as exc:
        return _fail(args, exc, EXIT_ABORTED)

    _emit(args, result)
    return _exit_for_results([result], acting)


def run_cleanup(args) -> int:
    """Entry point for ``converge cleanup``."""
    acting = bool(args.yes)
    try:
        manifest = _load(args)
        results = obsolete.cleanup(
            manifest=manifest,
            dry_run=not acting,
            yes=acting,
            obsolete_root=args.obsolete_root,
            state_path=args.state,
        )
    except ManifestError as exc:
        return _fail(args, exc, EXIT_USAGE)
    except KeyboardInterrupt as exc:
        return _fail(args, exc, EXIT_ABORTED)

    _emit(args, results)
    return _exit_for_results(results, acting)


def _run_hooks(args, action) -> int:
    acting = bool(args.yes)
    try:
        manifest = _load(args)
        results = action(
            manifest=manifest,
            dry_run=not acting,
            yes=acting,
            hooks_dir=args.hooks_dir,
        )
    except ManifestError as exc:
        return _fail(args, exc, EXIT_USAGE)
    except KeyboardInterrupt as exc:
        return _fail(args, exc, EXIT_ABORTED)

    _emit(args, results)
    return _exit_for_results(results, acting)


def run_hooks_install(args) -> int:
    """Entry point for ``converge hooks install``."""
    return _run_hooks(args, hooks.install)


def run_hooks_uninstall(args) -> int:
    """Entry point for ``converge hooks uninstall``."""
    return _run_hooks(args, hooks.uninstall)
