from __future__ import annotations

import json
import os
import sys
from typing import Sequence

if __package__:
    from . import drift, hooks
    from .manifest import Manifest, ManifestError
    from .payloads import (
        FilterError,
        blocking_findings,
        check_payload,
        collect_findings,
        load_manifest,
        managed_plugin_names,
        select_repos,
        status_payload,
    )
    from .render import (
        EXIT_ABORTED,
        EXIT_DRIFT,
        EXIT_OK,
        EXIT_USAGE,
        print_summary,
        render_status_table,
    )
    from .commands import (
        run_cleanup,
        run_hooks_install,
        run_hooks_uninstall,
        run_install,
        run_mark_obsolete,
        run_publish,
        run_release,
        run_sync_upstream,
    )
else:  # pragma: no cover - direct top-level import
    _PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _PARENT not in sys.path:
        sys.path.insert(0, _PARENT)
    from converge import drift, hooks  # type: ignore[no-redef]
    from converge.manifest import (  # type: ignore[no-redef]
        Manifest,
        ManifestError,
    )
    from converge.payloads import (  # type: ignore[no-redef]
        FilterError,
        blocking_findings,
        check_payload,
        collect_findings,
        load_manifest,
        managed_plugin_names,
        select_repos,
        status_payload,
    )
    from converge.render import (  # type: ignore[no-redef]
        EXIT_ABORTED,
        EXIT_DRIFT,
        EXIT_OK,
        EXIT_USAGE,
        print_summary,
        render_status_table,
    )
    from converge.commands import (  # type: ignore[no-redef]
        run_cleanup,
        run_hooks_install,
        run_hooks_uninstall,
        run_install,
        run_mark_obsolete,
        run_publish,
        run_release,
        run_sync_upstream,
    )

__all__ = [
    "FilterError",
    "blocking_findings",
    "hooks",
    "run_cleanup",
    "run_hooks_install",
    "run_hooks_uninstall",
    "run_install",
    "run_mark_obsolete",
    "run_publish",
    "run_release",
    "run_sync_upstream",
    "select_repos",
]


def run_status(args) -> int:
    """Entry point for ``converge status``."""
    try:
        manifest = load_manifest(args)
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
        render_status_table(payload)
    return EXIT_OK


def run_check(args) -> int:
    """Entry point for ``converge check``."""
    try:
        manifest = load_manifest(args)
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
        print_summary(_summary_of(payload))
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
