"""``publish`` and ``release`` for the ``converge`` tool.

``publish`` pushes the current feature branch to the repo's canonical remote
and prints the GitHub compare/PR URL; ``release`` tags the merged commit with
``v<plugin.json version>`` and pushes the tag.  Both are dry-run by default:
nothing is added, pushed, tagged or opened until ``yes=True`` *and*
``dry_run=False``.

Safety model
------------
* A push must come from ``feat/*``; ``main``/``master`` are refused when
  acting, and a dirty work tree aborts.  A dry run still *plans* the push and
  reports the blockers, so a preview is possible before cleaning up.
* A missing ``canonical`` remote is a usage error unless ``add_remote=True``;
  the remote is only actually created when acting.
* A failed ``git push`` (auth/network) is recorded as
  ``status="error"``/``error_kind="push_blocked"`` with the exact stderr and
  returned immediately.  It is never retried and never forced.
* ``release`` only tags a commit already merged into ``canonical/<default>``
  (``gitops.merge_base_is_ancestor``) and pushes the tag without force.

Nothing here imports CAT, touches the deployment, or writes to the network
except the explicit ``git push`` / ``gh`` calls in the acting path.  The only
git writes are ``remote add``, ``push`` and ``tag``; all inspection reuses the
read-only :mod:`gitops` helpers.
"""

from __future__ import annotations

import glob
import json
import os
import re
import subprocess
import sys

from . import gitops
from .install import ResolveError, resolve_repo
from .manifest import Manifest, Repo

_SAFE = ("-c", "safe.directory=*")
_PROTECTED_BRANCHES = frozenset({"main", "master"})
_PYTEST_CONFIG_FILES = ("pytest.ini", "tox.ini", "setup.cfg")

_HTTPS_RE = re.compile(r"^https?://github\.com/([^/]+)/(.+?)(?:\.git)?/?$")
_SSH_RE = re.compile(r"^git@github\.com:([^/]+)/(.+?)(?:\.git)?$")


class PublishError(RuntimeError):
    """Base class for publish/release failures."""

    def __init__(self, message: str, *, detail: str = "") -> None:
        super().__init__(message)
        self.detail = detail


class PublishUsageError(PublishError):
    """A usage error (missing canonical URL/remote, unknown repo); exit 2."""


class PublishAbortError(PublishError):
    """A safety abort (main branch, dirty tree, unmerged, failing tests); exit 3."""


def _git(path: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *_SAFE, "-C", path, *args],
        capture_output=True,
        text=True,
        check=False,
    )


def _resolve(manifest: Manifest | None, repo: str | Repo) -> Repo:
    if isinstance(repo, Repo):
        return repo
    if manifest is None:
        raise PublishUsageError("a manifest is required to resolve a repo by name")
    try:
        return resolve_repo(manifest, repo)
    except ResolveError as exc:
        raise PublishUsageError(str(exc)) from exc


def _canonical_url(resolved: Repo) -> str:
    url = (resolved.canonical_url or "").strip()
    if not url:
        raise PublishUsageError(
            f"{resolved.name}: no canonical_url in the manifest; "
            "cannot publish or release"
        )
    return url


def _default_branch(resolved: Repo) -> str:
    return (resolved.default_branch or "main").strip() or "main"


def _remote_url(path: str, name: str) -> str | None:
    result = _git(path, "remote", "get-url", name)
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def _github_slug(url: str) -> tuple[str, str] | None:
    match = _HTTPS_RE.match(url.strip())
    if match:
        return match.group(1), match.group(2)
    match = _SSH_RE.match(url.strip())
    if match:
        return match.group(1), match.group(2)
    return None


def _compare_url(canonical_url: str, default_branch: str, branch: str) -> str | None:
    slug = _github_slug(canonical_url)
    if slug is None:
        return None
    owner, repo = slug
    return (
        f"https://github.com/{owner}/{repo}/compare/"
        f"{default_branch}...{branch}?expand=1"
    )


def _read_version(path: str) -> str:
    try:
        with open(os.path.join(path, "plugin.json"), "rb") as handle:
            data = json.load(handle)
    except (OSError, ValueError) as exc:
        raise PublishUsageError(
            f"cannot read plugin.json version in {path}: {exc}"
        ) from exc
    if not isinstance(data, dict):
        raise PublishUsageError(f"plugin.json in {path} is not an object")
    version = str(data.get("version", "") or "").strip()
    if not version:
        raise PublishUsageError(f"{path}/plugin.json has no version")
    return version


def _has_pytest_config(path: str) -> bool:
    for filename in _PYTEST_CONFIG_FILES:
        if os.path.exists(os.path.join(path, filename)):
            return True
    pyproject = os.path.join(path, "pyproject.toml")
    if os.path.exists(pyproject):
        try:
            with open(pyproject, encoding="utf-8", errors="replace") as handle:
                return "[tool.pytest" in handle.read()
        except OSError:
            return False
    return False


def _run_tests(path: str, name: str) -> dict:
    """Run ``tests/*.py`` as plain scripts (and pytest when configured).

    Raises :class:`PublishAbortError` on the first failure with the combined
    output in ``detail``.
    """
    ran: list[str] = []
    commands: list[str] = []
    outputs: list[str] = []

    scripts = sorted(glob.glob(os.path.join(path, "tests", "*.py")))
    for script in scripts:
        relative = os.path.relpath(script, path)
        command = [sys.executable, script]
        commands.append(" ".join(command))
        result = subprocess.run(
            command, cwd=path, capture_output=True, text=True, check=False
        )
        ran.append(relative)
        output = (result.stdout or "") + (result.stderr or "")
        outputs.append(f"$ {' '.join(command)}\n{output}")
        if result.returncode != 0:
            raise PublishAbortError(
                f"{name}: test script {relative} failed "
                f"(exit {result.returncode})",
                detail="\n".join(outputs),
            )

    if _has_pytest_config(path):
        command = [sys.executable, "-m", "pytest", "-q"]
        commands.append(" ".join(command))
        result = subprocess.run(
            command, cwd=path, capture_output=True, text=True, check=False
        )
        output = (result.stdout or "") + (result.stderr or "")
        outputs.append(f"$ {' '.join(command)}\n{output}")
        if result.returncode != 0:
            raise PublishAbortError(
                f"{name}: pytest failed (exit {result.returncode})",
                detail="\n".join(outputs),
            )

    return {"ran": ran, "commands": commands, "output": "\n".join(outputs)}


def _base_result(resolved: Repo, path: str) -> dict:
    return {
        "repo": resolved.name,
        "path": path,
        "branch": None,
        "default_branch": _default_branch(resolved),
        "canonical_url": (resolved.canonical_url or "").strip(),
        "remote": "canonical",
        "remote_url": None,
        "status": "dry-run",
        "dry_run": True,
        "blockers": [],
        "commands": [],
        "push_command": None,
        "compare_url": None,
        "pr_command": None,
        "pr_url": None,
        "remote_added": False,
        "tests": None,
        "error_kind": None,
        "stderr": None,
        "returncode": None,
    }


def publish(
    repo: str | Repo,
    *,
    manifest: Manifest | None,
    dry_run: bool = True,
    yes: bool = False,
    open_pr: bool = False,
    add_remote: bool = False,
    run_tests: bool = False,
) -> dict:
    """Push the current feature branch to ``canonical`` and report the PR URL.

    Returns a result dict; raises :class:`PublishUsageError` (exit 2) or
    :class:`PublishAbortError` (exit 3) for a genuine usage/safety failure.  A
    failed push is *returned* as ``status="error"``/``error_kind="push_blocked"``
    with the exact stderr, never retried and never forced.
    """
    resolved = _resolve(manifest, repo)
    path = resolved.effective_path()
    if not gitops.is_repo(path):
        raise PublishUsageError(f"{resolved.name}: {path} is not a git repository")

    canonical_url = _canonical_url(resolved)
    default_branch = _default_branch(resolved)
    acting = yes and not dry_run

    result = _base_result(resolved, path)
    result["dry_run"] = not acting
    result["remote_url"] = _remote_url(path, "canonical")

    branch = gitops.branch(path)
    result["branch"] = branch
    blockers: list[str] = []
    if branch is None:
        blockers.append("HEAD is detached; check out a feat/* branch")
    elif branch in _PROTECTED_BRANCHES:
        blockers.append(
            f"branch {branch!r} is protected; publish from a feat/* branch"
        )
    if gitops.is_dirty(path):
        blockers.append("working tree is dirty; commit before publishing")
    result["blockers"] = blockers

    commands: list[str] = []
    if result["remote_url"] is None:
        if not add_remote:
            raise PublishUsageError(
                f"{resolved.name}: no 'canonical' remote; pass add_remote=True "
                f"to create it from {canonical_url}"
            )
        commands.append(f"git remote add canonical {canonical_url}")

    push_branch = branch or "HEAD"
    push_command = f"git push canonical HEAD:{push_branch}"
    commands.append(push_command)
    compare_url = (
        _compare_url(canonical_url, default_branch, branch) if branch else None
    )
    pr_command = (
        f"gh pr create --base {default_branch} --head {branch} --fill"
        if open_pr and branch
        else None
    )
    if pr_command:
        commands.append(pr_command)

    result["commands"] = commands
    result["push_command"] = push_command
    result["compare_url"] = compare_url
    result["pr_command"] = pr_command

    if not acting:
        result["status"] = "blocked" if blockers else "dry-run"
        return result

    if blockers:
        raise PublishAbortError(
            f"{resolved.name}: " + "; ".join(blockers)
        )

    if result["remote_url"] is None:
        added = _git(path, "remote", "add", "canonical", canonical_url)
        if added.returncode != 0:
            raise PublishAbortError(
                f"{resolved.name}: git remote add canonical failed",
                detail=added.stderr.strip(),
            )
        result["remote_added"] = True

    if run_tests:
        result["tests"] = _run_tests(path, resolved.name)

    pushed = _git(path, "push", "canonical", f"HEAD:{push_branch}")
    result["returncode"] = pushed.returncode
    if pushed.returncode != 0:
        result["status"] = "error"
        result["error_kind"] = "push_blocked"
        result["stderr"] = (pushed.stderr or "").strip()
        return result

    result["status"] = "pushed"

    if pr_command:
        pr_head = branch
        if pr_head is None:
            raise PublishAbortError(f"{resolved.name}: cannot open a PR from a detached HEAD")
        created = subprocess.run(
            [
                "gh",
                "pr",
                "create",
                "--base",
                default_branch,
                "--head",
                pr_head,
                "--fill",
            ],
            cwd=path,
            capture_output=True,
            text=True,
            check=False,
        )
        if created.returncode != 0:
            raise PublishAbortError(
                f"{resolved.name}: gh pr create failed",
                detail=(created.stderr or "").strip(),
            )
        result["pr_url"] = (created.stdout or "").strip() or None

    return result


def release(
    repo: str | Repo,
    *,
    manifest: Manifest | None,
    dry_run: bool = True,
    yes: bool = False,
) -> dict:
    """Tag the merged commit with ``v<plugin.json version>`` and push the tag.

    Aborts unless ``HEAD`` is already an ancestor of ``canonical/<default>``.
    An existing tag is reported as ``already-tagged`` (exit 0) without writing.
    """
    resolved = _resolve(manifest, repo)
    path = resolved.effective_path()
    if not gitops.is_repo(path):
        raise PublishUsageError(f"{resolved.name}: {path} is not a git repository")

    canonical_url = _canonical_url(resolved)
    default_branch = _default_branch(resolved)
    acting = yes and not dry_run

    result = _base_result(resolved, path)
    result["dry_run"] = not acting
    result["canonical_url"] = canonical_url
    result["remote_url"] = _remote_url(path, "canonical")

    if gitops.rev_parse(path, "HEAD") is None:
        raise PublishAbortError(f"{resolved.name}: HEAD does not resolve to a commit")

    tracking = f"canonical/{default_branch}"
    if gitops.rev_parse(path, tracking) is None:
        raise PublishAbortError(
            f"{resolved.name}: {tracking} ref not found; fetch the canonical "
            "default branch before releasing"
        )
    if not gitops.merge_base_is_ancestor(path, "HEAD", tracking):
        raise PublishAbortError(
            f"{resolved.name}: HEAD is not merged into {tracking}; "
            "merge the branch before releasing"
        )

    version = _read_version(path)
    tag = f"v{version}"
    result["version"] = version
    result["tag"] = tag
    result["commands"] = [
        f"git tag {tag} HEAD",
        f"git push canonical refs/tags/{tag}",
    ]

    if gitops.has_tag(path, tag):
        result["status"] = "already-tagged"
        result["dry_run"] = not acting
        return result

    if not acting:
        result["status"] = "dry-run"
        return result

    tagged = _git(path, "tag", tag, "HEAD")
    if tagged.returncode != 0:
        raise PublishAbortError(
            f"{resolved.name}: git tag {tag} failed",
            detail=(tagged.stderr or "").strip(),
        )

    pushed = _git(path, "push", "canonical", f"refs/tags/{tag}")
    result["returncode"] = pushed.returncode
    if pushed.returncode != 0:
        result["status"] = "error"
        result["error_kind"] = "push_blocked"
        result["stderr"] = (pushed.stderr or "").strip()
        return result

    result["status"] = "tagged"
    return result


def render(result: dict) -> str:
    """Render a publish/release result as the human-readable dry-run output."""
    lines = [f"repo: {result['repo']}", f"path: {result['path']}"]
    if result.get("tag"):
        lines.append(f"tag: {result['tag']} (version {result.get('version')})")
    else:
        lines.append(
            f"branch: {result.get('branch')} -> canonical "
            f"({result.get('default_branch')})"
        )
    if result.get("blockers"):
        lines.append("blocked: " + "; ".join(result["blockers"]))
    lines.append("commands:")
    for command in result.get("commands", []):
        lines.append(f"  {command}")
    if result.get("compare_url"):
        lines.append(f"compare: {result['compare_url']}")
    if result.get("error_kind"):
        lines.append(f"error: {result['error_kind']}: {result.get('stderr')}")
    lines.append(f"status: {result.get('status')}")
    return "\n".join(lines)
