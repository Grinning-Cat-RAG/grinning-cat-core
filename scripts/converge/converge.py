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

    if args.write:
        _, created_state = classify.write(repos, manifest_path, state_path)
        print(f"wrote {len(repos)} repos to {manifest_path}")
        if created_state:
            print(f"created state overlay {state_path}")
        print(summary)
        return 0

    # No --write/--check: print the classification without touching anything.
    for repo in repos:
        print(
            f"{repo.name:38} kind={repo.kind:12} status={repo.status:14} "
            f"id={repo.installed_id or '-':32} managed={str(repo.managed).lower()}"
        )
    print(summary)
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

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
