"""Write-path subcommand handlers for the ``converge`` CLI."""

from __future__ import annotations

import os
import sys

if __package__:
    from . import hooks, install, obsolete, publish, sync_upstream  # noqa: F401
    from .manifest import ManifestError
    from .payloads import load_manifest
    from .render import (
        EXIT_ABORTED,
        EXIT_USAGE,
        emit,
        exit_for_results,
        fail,
    )
else:  # pragma: no cover - direct top-level import
    _PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _PARENT not in sys.path:
        sys.path.insert(0, _PARENT)
    from converge import (  # type: ignore[no-redef]
        hooks,
        install,
        obsolete,
        publish,
        sync_upstream,
    )
    from converge.manifest import ManifestError  # type: ignore[no-redef]
    from converge.payloads import load_manifest  # type: ignore[no-redef]
    from converge.render import (  # type: ignore[no-redef]
        EXIT_ABORTED,
        EXIT_USAGE,
        emit,
        exit_for_results,
        fail,
    )


def run_install(args) -> int:
    """Entry point for ``converge install`` (and ``install --restore``)."""
    acting = bool(args.yes)
    try:
        manifest = load_manifest(args)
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
        return fail(args, exc, EXIT_USAGE)
    except (install.DirtyTreeError, install.OwnershipError, install.InstallError) as exc:
        return fail(args, exc, EXIT_ABORTED)
    except ManifestError as exc:
        return fail(args, exc, EXIT_USAGE)
    except KeyboardInterrupt as exc:
        return fail(args, exc, EXIT_ABORTED)

    emit(args, results)
    return exit_for_results(results, acting)


def run_publish(args) -> int:
    """Entry point for ``converge publish``."""
    acting = bool(args.yes)
    try:
        manifest = load_manifest(args)
        if not args.repo:
            return fail(args, ValueError("--repo is required"), EXIT_USAGE)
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
        return fail(args, exc, EXIT_USAGE)
    except publish.PublishAbortError as exc:
        return fail(args, exc, EXIT_ABORTED)
    except ManifestError as exc:
        return fail(args, exc, EXIT_USAGE)
    except KeyboardInterrupt as exc:
        return fail(args, exc, EXIT_ABORTED)

    emit(args, result)
    return exit_for_results([result], acting)


def run_release(args) -> int:
    """Entry point for ``converge release``."""
    acting = bool(args.yes)
    try:
        manifest = load_manifest(args)
        if not args.repo:
            return fail(args, ValueError("--repo is required"), EXIT_USAGE)
        result = publish.release(
            args.repo,
            manifest=manifest,
            dry_run=not acting,
            yes=acting,
        )
    except publish.PublishUsageError as exc:
        return fail(args, exc, EXIT_USAGE)
    except publish.PublishAbortError as exc:
        return fail(args, exc, EXIT_ABORTED)
    except ManifestError as exc:
        return fail(args, exc, EXIT_USAGE)
    except KeyboardInterrupt as exc:
        return fail(args, exc, EXIT_ABORTED)

    emit(args, result)
    return exit_for_results([result], acting)


def run_sync_upstream(args) -> int:
    """Entry point for ``converge sync-upstream``."""
    acting = bool(args.yes)
    try:
        manifest = load_manifest(args)
        if not args.repo:
            return fail(args, ValueError("--repo is required"), EXIT_USAGE)
        result = sync_upstream.sync_upstream(
            args.repo,
            manifest=manifest,
            rebase=args.rebase,
            dry_run=not acting,
            yes=acting,
        )
    except sync_upstream.SyncUsageError as exc:
        return fail(args, exc, EXIT_USAGE)
    except sync_upstream.SyncAbortError as exc:
        return fail(args, exc, EXIT_ABORTED)
    except ManifestError as exc:
        return fail(args, exc, EXIT_USAGE)
    except KeyboardInterrupt as exc:
        return fail(args, exc, EXIT_ABORTED)

    emit(args, result)
    # ``sync-upstream`` without ``--rebase`` only reports and never writes.
    return exit_for_results([result], acting and args.rebase)


def run_mark_obsolete(args) -> int:
    """Entry point for ``converge mark-obsolete``."""
    acting = bool(args.yes)
    try:
        manifest = load_manifest(args)
        if not args.repo:
            return fail(args, ValueError("--repo is required"), EXIT_USAGE)
        result = obsolete.mark_obsolete(
            args.repo,
            manifest=manifest,
            dry_run=not acting,
            yes=acting,
            state_path=args.state,
        )
    except obsolete.ObsoleteUsageError as exc:
        return fail(args, exc, EXIT_USAGE)
    except obsolete.ObsoleteError as exc:
        return fail(args, exc, EXIT_ABORTED)
    except ManifestError as exc:
        return fail(args, exc, EXIT_USAGE)
    except KeyboardInterrupt as exc:
        return fail(args, exc, EXIT_ABORTED)

    emit(args, result)
    return exit_for_results([result], acting)


def run_cleanup(args) -> int:
    """Entry point for ``converge cleanup``."""
    acting = bool(args.yes)
    try:
        manifest = load_manifest(args)
        results = obsolete.cleanup(
            manifest=manifest,
            dry_run=not acting,
            yes=acting,
            obsolete_root=args.obsolete_root,
            state_path=args.state,
        )
    except ManifestError as exc:
        return fail(args, exc, EXIT_USAGE)
    except KeyboardInterrupt as exc:
        return fail(args, exc, EXIT_ABORTED)

    emit(args, results)
    return exit_for_results(results, acting)


def _run_hooks(args, action) -> int:
    acting = bool(args.yes)
    try:
        manifest = load_manifest(args)
        results = action(
            manifest=manifest,
            dry_run=not acting,
            yes=acting,
            hooks_dir=args.hooks_dir,
        )
    except ManifestError as exc:
        return fail(args, exc, EXIT_USAGE)
    except KeyboardInterrupt as exc:
        return fail(args, exc, EXIT_ABORTED)

    emit(args, results)
    return exit_for_results(results, acting)


def run_hooks_install(args) -> int:
    """Entry point for ``converge hooks install``."""
    return _run_hooks(args, hooks.install)


def run_hooks_uninstall(args) -> int:
    """Entry point for ``converge hooks uninstall``."""
    return _run_hooks(args, hooks.uninstall)
