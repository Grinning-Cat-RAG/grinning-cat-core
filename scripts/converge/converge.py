#!/usr/bin/env python3
"""converge - local repository fleet convergence tool.

Run directly with the system interpreter (no ``uv`` needed):

    python3 scripts/converge/converge.py classify --write
    python3 scripts/converge/converge.py classify --check
    python3 scripts/converge/converge.py status
    python3 scripts/converge/converge.py status --json
    python3 scripts/converge/converge.py check --strict-push --remote-url <url>
"""

from __future__ import annotations

import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

# When this directory itself is on ``PYTHONPATH`` the interpreter imports
# ``converge.py`` as a plain module; expose it as a package so the documented
# ``from converge.manifest import load`` invocation keeps working.
if __name__ == "converge":
    __path__ = [_HERE]

try:  # imported as ``converge.converge`` (tests, package mode)
    from . import classify, cli
    from .manifest import ManifestError, load, validate
except ImportError:  # run as a plain script (``python3 converge.py``)
    _PARENT = os.path.dirname(_HERE)
    if _PARENT not in sys.path:
        sys.path.insert(0, _PARENT)
    from converge import classify, cli  # noqa: E402
    from converge.manifest import ManifestError, load, validate  # noqa: E402


def _cmd_classify(args: argparse.Namespace) -> int:
    if args.write and args.check:
        print("error: --write and --check are mutually exclusive", file=sys.stderr)
        return 2

    manifest_path = args.manifest or classify.MANIFEST_PATH
    state_path = args.state or os.path.join(
        os.path.dirname(os.path.abspath(manifest_path)), "converge.state.toml"
    )

    if args.check:
        try:
            manifest = load(manifest_path, state_path)
        except ManifestError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        errors = validate(manifest)

        generated, warnings = classify.classify()
        for warning in warnings:
            print(f"warning: {warning}", file=sys.stderr)
        errors.extend(classify.diff_manifest(manifest, generated))

        if errors:
            print(f"manifest check FAILED ({len(errors)} error(s)):", file=sys.stderr)
            for error in errors:
                print(f"  - {error}", file=sys.stderr)
            return 1
        managed = manifest.managed_plugins()
        print(
            f"manifest OK: {len(manifest.repos)} repos "
            f"({len(managed)} managed plugins) in {manifest.path}"
        )
        return 0

    repos, warnings = classify.classify()
    for warning in warnings:
        print(f"warning: {warning}", file=sys.stderr)

    counts = classify.summary(repos)
    summary = ", ".join(f"{kind}={count}" for kind, count in sorted(counts.items()))
    statuses = classify.status_summary(repos)
    status_line = ", ".join(
        f"{status}={count}" for status, count in sorted(statuses.items())
    )

    if args.write:
        _, created_state = classify.write(repos, manifest_path, state_path)
        print(f"wrote {len(repos)} repos to {manifest_path}")
        if created_state:
            print(f"created state overlay {state_path}")
        print(summary)
        print(f"statuses: {status_line}")
        return 0

    # No --write/--check: print the classification without touching anything.
    for repo in repos:
        print(
            f"{repo.name:38} kind={repo.kind:12} status={repo.status:14} "
            f"id={repo.installed_id or '-':32} managed={str(repo.managed).lower()}"
        )
    print(summary)
    print(f"statuses: {status_line}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="converge",
        description="Keep local repos, deployed plugins and GitHub aligned.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    classify_parser = subparsers.add_parser(
        "classify",
        help="discover and classify the fleet; generate the local manifest",
    )
    classify_parser.add_argument(
        "--write",
        action="store_true",
        help="write the generated manifest and create the state overlay if missing",
    )
    classify_parser.add_argument(
        "--check",
        action="store_true",
        help="validate the existing manifest (exit 0 clean, 1 invalid)",
    )
    classify_parser.add_argument(
        "--manifest",
        default=None,
        help=f"manifest path (default: {classify.MANIFEST_PATH})",
    )
    classify_parser.add_argument(
        "--state",
        default=None,
        help=f"state overlay path (default: {classify.STATE_PATH})",
    )
    classify_parser.set_defaults(func=_cmd_classify)

    def add_read_args(parser: argparse.ArgumentParser, *, push: bool = False) -> None:
        parser.add_argument(
            "--json", action="store_true", help="emit machine-readable JSON"
        )
        parser.add_argument(
            "--manifest", default=classify.MANIFEST_PATH, help="manifest path"
        )
        parser.add_argument(
            "--state", default=None, help="state overlay path (default: next to manifest)"
        )
        parser.add_argument(
            "--deployment-root", default=None, help="override the installed plugins root"
        )
        parser.add_argument(
            "--core-version", default=None, help="override the CAT core version"
        )
        parser.add_argument(
            "--repo", default=None, help="filter by repo name, id, or path"
        )
        parser.add_argument(
            "--plugin", default=None, help="filter by plugin name or installed id"
        )
        parser.add_argument(
            "--remote-url",
            default=None,
            help="echo the push target in --json; never triggers network access",
        )
        if push:
            parser.add_argument(
                "--strict-push",
                action="store_true",
                help="only enforce drift.STRICT_PUSH_CHECKS (ignores unpushed)",
            )

    status_parser = subparsers.add_parser(
        "status", help="show every repo and its read-only drift findings"
    )
    add_read_args(status_parser)
    status_parser.set_defaults(func=cli.run_status)

    check_parser = subparsers.add_parser(
        "check", help="print drift findings; exit 1 when any error/warning exists"
    )
    add_read_args(check_parser, push=True)
    check_parser.set_defaults(func=cli.run_check)

    def add_write_args(
        parser: argparse.ArgumentParser,
        *,
        repo_required: bool = False,
        repo_optional: bool = True,
    ) -> None:
        parser.add_argument(
            "--json", action="store_true", help="emit machine-readable JSON"
        )
        parser.add_argument(
            "--manifest", default=classify.MANIFEST_PATH, help="manifest path"
        )
        parser.add_argument(
            "--state", default=None, help="state overlay path (default: next to manifest)"
        )
        parser.add_argument(
            "--yes",
            action="store_true",
            help="perform the change (default is a read-only dry run)",
        )
        if repo_required:
            parser.add_argument(
                "--repo", required=True, help="repo name, installed id, or path"
            )
        elif repo_optional:
            parser.add_argument(
                "--repo", default=None, help="limit the action to one repo"
            )

    install_parser = subparsers.add_parser(
        "install",
        help="copy committed plugin sources into the deployment (dry-run default)",
    )
    add_write_args(install_parser)
    install_parser.add_argument(
        "--restore", default=None, help="restore a backup timestamp instead of installing"
    )
    install_parser.add_argument(
        "--allow-dirty", action="store_true", help="install from HEAD despite a dirty tree"
    )
    install_parser.add_argument(
        "--ref", default="HEAD", help="git ref to install (default: HEAD)"
    )
    install_parser.add_argument(
        "--backup-root", default=None, help="override the plugin backup root"
    )
    install_parser.add_argument(
        "--deployment-root", default=None, help="override the installed plugins root"
    )
    install_parser.set_defaults(func=cli.run_install)

    publish_parser = subparsers.add_parser(
        "publish", help="push a feat/* branch to canonical and report the PR URL"
    )
    add_write_args(publish_parser, repo_required=True)
    publish_parser.add_argument(
        "--open-pr", action="store_true", help="run `gh pr create` after pushing"
    )
    publish_parser.add_argument(
        "--add-remote", action="store_true", help="create a missing canonical remote"
    )
    publish_parser.add_argument(
        "--run-tests", action="store_true", help="run plugin tests before pushing"
    )
    publish_parser.set_defaults(func=cli.run_publish)

    release_parser = subparsers.add_parser(
        "release", help="tag the merged commit with v<plugin.json version>"
    )
    add_write_args(release_parser, repo_required=True)
    release_parser.set_defaults(func=cli.run_release)

    sync_parser = subparsers.add_parser(
        "sync-upstream", help="report (or rebase onto) canonical/<default>"
    )
    add_write_args(sync_parser, repo_required=True)
    sync_parser.add_argument(
        "--rebase", action="store_true", help="rebase onto canonical/<default> (needs --yes)"
    )
    sync_parser.set_defaults(func=cli.run_sync_upstream)

    obsolete_parser = subparsers.add_parser(
        "mark-obsolete", help="mark a fully-upstreamed obsolete-fork as obsolete"
    )
    add_write_args(obsolete_parser, repo_required=True)
    obsolete_parser.set_defaults(func=cli.run_mark_obsolete)

    cleanup_parser = subparsers.add_parser(
        "cleanup", help="move obsolete repos into _obsolete/ (dry-run default)"
    )
    add_write_args(cleanup_parser, repo_optional=False)
    cleanup_parser.add_argument(
        "--obsolete-root", default=None, help="override the _obsolete root"
    )
    cleanup_parser.set_defaults(func=cli.run_cleanup)

    hooks_parser = subparsers.add_parser(
        "hooks", help="install/uninstall the shared converge pre-push hook"
    )
    hooks_sub = hooks_parser.add_subparsers(dest="hooks_command", required=True)
    for name, help_text, func in (
        ("install", "point each plugin repo at the shared pre-push hook", cli.run_hooks_install),
        ("uninstall", "restore each repo's prior core.hooksPath", cli.run_hooks_uninstall),
    ):
        hook_parser = hooks_sub.add_parser(name, help=help_text)
        add_write_args(hook_parser, repo_optional=False)
        hook_parser.add_argument(
            "--hooks-dir", default=cli.hooks.DEFAULT_HOOKS_DIR, help="shared hooks directory"
        )
        hook_parser.set_defaults(func=func)

    return parser



def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
