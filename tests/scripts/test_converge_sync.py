"""Unit tests for the ``converge`` ``sync-upstream`` module.

Every fixture lives under pytest's ``tmp_path``: the upstream is a local bare
repository, so nothing here touches GitHub, the real fleet, or the network.
Report-only mode must never change a ref, the index, or the working tree.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

_CORE_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS = _CORE_ROOT / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from converge.manifest import Manifest, Repo  # noqa: E402
from converge.sync_upstream import (  # noqa: E402
    SyncAbortError,
    SyncUsageError,
    sync_upstream,
)


def _git(repo: Path, *args: str, check: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=check,
        capture_output=True,
        text=True,
    )


def _run(repo: Path, *args: str) -> str:
    return _git(repo, *args, check=True).stdout


def _commit(repo: Path, filename: str, content: str, message: str) -> None:
    (repo / filename).write_text(content, encoding="utf-8")
    _run(repo, "add", "-A")
    _run(repo, "commit", "-m", message)


def _make_bare(tmp_path: Path) -> Path:
    bare = tmp_path / "remotes" / "cat-foo.git"
    bare.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "init", "--bare", "-b", "main", str(bare)],
        check=True,
        capture_output=True,
        text=True,
    )
    return bare


def _clone(bare: Path, destination: Path) -> Path:
    subprocess.run(
        ["git", "clone", str(bare), str(destination)],
        check=True,
        capture_output=True,
        text=True,
    )
    _run(destination, "config", "user.email", "converge@example.com")
    _run(destination, "config", "user.name", "Converge Test")
    return destination


def _make_repo(
    tmp_path: Path,
    *,
    behind: int = 0,
    local: bool = False,
    conflict: bool = False,
) -> Path:
    """Create a work repo plus ``behind`` upstream commits and an optional local one."""
    bare = _make_bare(tmp_path)
    repo = tmp_path / "src" / "cat-foo"
    repo.mkdir(parents=True)
    _run(repo, "init", "-b", "main")
    _run(repo, "config", "user.email", "converge@example.com")
    _run(repo, "config", "user.name", "Converge Test")
    _commit(repo, "base.txt", "base\n", "initial")
    _run(repo, "remote", "add", "canonical", str(bare))
    _run(repo, "push", "-u", "canonical", "main")

    other = _clone(bare, tmp_path / "other")
    for index in range(behind):
        if conflict:
            _commit(other, "base.txt", f"upstream {index}\n", f"upstream {index}")
        else:
            _commit(other, f"up{index}.txt", f"up {index}\n", f"upstream {index}")
    if behind:
        _run(other, "push", "origin", "main")

    if local:
        if conflict:
            _commit(repo, "base.txt", "local change\n", "local")
        else:
            _commit(repo, "local.txt", "local\n", "local")

    _run(repo, "fetch", "canonical")
    return repo


def _repo(path: Path, name: str = "cat-foo") -> Repo:
    return Repo(
        name=name,
        path=str(path),
        installed_id="cat_foo",
        kind="plugin",
        status="canonical",
        canonical_url="https://github.com/deh-rag/cat-foo",
        default_branch="main",
        managed=True,
    )


def _manifest(tmp_path: Path, repos: list[Repo]) -> Manifest:
    return Manifest(
        path=str(tmp_path / "converge.toml"),
        deployment_root=str(tmp_path / "deploy"),
        repos=repos,
    )


def _head(repo: Path) -> str:
    return _run(repo, "rev-parse", "HEAD").strip()


def _refs(repo: Path) -> str:
    return _run(repo, "for-each-ref", "--format=%(refname) %(objectname)")


def _backup_branches(repo: Path) -> list[str]:
    text = _run(
        repo, "for-each-ref", "--format=%(refname:short)", "refs/heads/converge-backup"
    )
    return [line for line in text.splitlines() if line]


def _rebase_in_progress(repo: Path) -> bool:
    return (repo / ".git" / "rebase-merge").exists() or (
        repo / ".git" / "rebase-apply"
    ).exists()


def test_report_returns_ahead_behind_and_writes_nothing(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path, behind=2, local=True)
    manifest = _manifest(tmp_path, [_repo(repo)])
    before_refs = _refs(repo)
    before_head = _head(repo)
    before_status = _run(repo, "status", "--porcelain")

    result = sync_upstream("cat-foo", manifest=manifest)

    assert result["status"] == "report"
    assert result["repo"] == "cat-foo"
    assert result["path"] == str(repo)
    assert result["branch"] == "main"
    assert result["tracking"] == "canonical/main"
    assert result["ahead"] == 1
    assert result["behind"] == 2
    assert result["commands"] == []
    assert result["backup_branch"] is None
    assert result["error"] is None
    assert result["dry_run"] is True

    assert _refs(repo) == before_refs
    assert _head(repo) == before_head
    assert _run(repo, "status", "--porcelain") == before_status
    assert _backup_branches(repo) == []


def test_report_stays_read_only_even_with_yes_and_no_dry_run(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path, behind=1)
    manifest = _manifest(tmp_path, [_repo(repo)])
    before_refs = _refs(repo)
    before_head = _head(repo)

    result = sync_upstream("cat-foo", manifest=manifest, dry_run=False, yes=True)

    assert result["status"] == "report"
    assert result["ahead"] == 0
    assert result["behind"] == 1
    assert result["commands"] == []
    assert _refs(repo) == before_refs
    assert _head(repo) == before_head


def test_rebase_dry_run_plans_commands_without_writing(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path, behind=1, local=True)
    manifest = _manifest(tmp_path, [_repo(repo)])
    before_refs = _refs(repo)
    before_head = _head(repo)

    result = sync_upstream("cat-foo", manifest=manifest, rebase=True)

    assert result["status"] == "dry-run"
    assert result["dry_run"] is True
    assert result["branch"] == "main"
    assert any(command.startswith("git branch converge-backup/") for command in result["commands"])
    assert "git rebase canonical/main" in result["commands"]
    assert not any("--force" in command for command in result["commands"])
    assert _refs(repo) == before_refs
    assert _head(repo) == before_head
    assert _backup_branches(repo) == []


def test_rebase_with_clean_tree_create_backup_and_replays(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path, behind=1, local=True)
    manifest = _manifest(tmp_path, [_repo(repo)])
    old_head = _head(repo)

    result = sync_upstream(
        "cat-foo", manifest=manifest, rebase=True, dry_run=False, yes=True
    )

    assert result["status"] == "rebase"
    assert result["dry_run"] is False
    assert result["error"] is None
    assert result["backup_branch"] == result["backup_branch"]
    assert result["backup_branch"].startswith("converge-backup/")
    assert not any("--force" in command for command in result["commands"])

    backup_head = _run(repo, "rev-parse", result["backup_branch"]).strip()
    assert backup_head == old_head
    assert _head(repo) != old_head
    assert _git(repo, "merge-base", "--is-ancestor", "canonical/main", "HEAD").returncode == 0
    assert not _rebase_in_progress(repo)
    assert _run(repo, "status", "--porcelain") == ""


def test_rebase_with_dirty_tree_aborts(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path, behind=1, local=True)
    manifest = _manifest(tmp_path, [_repo(repo)])
    (repo / "base.txt").write_text("dirty\n", encoding="utf-8")
    before_head = _head(repo)

    with pytest.raises(SyncAbortError):
        sync_upstream("cat-foo", manifest=manifest, rebase=True, dry_run=False, yes=True)

    assert _head(repo) == before_head
    assert _backup_branches(repo) == []
    assert not _rebase_in_progress(repo)


def test_missing_tracking_ref_is_a_clear_error(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path, behind=1)
    _run(repo, "update-ref", "-d", "refs/remotes/canonical/main")
    manifest = _manifest(tmp_path, [_repo(repo)])
    before_refs = _refs(repo)

    with pytest.raises(SyncUsageError) as excinfo:
        sync_upstream("cat-foo", manifest=manifest)

    message = str(excinfo.value)
    assert "canonical/main" in message
    assert "fetch" in message
    assert _refs(repo) == before_refs


def test_rebase_conflict_aborts_and_keeps_backup(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path, behind=1, local=True, conflict=True)
    manifest = _manifest(tmp_path, [_repo(repo)])
    old_head = _head(repo)

    result = sync_upstream(
        "cat-foo", manifest=manifest, rebase=True, dry_run=False, yes=True
    )

    assert result["status"] == "aborted"
    assert result["dry_run"] is False
    assert result["error"]
    assert result["backup_branch"].startswith("converge-backup/")
    assert "git rebase --abort" in result["commands"]
    assert _run(repo, "rev-parse", result["backup_branch"]).strip() == old_head
    assert _head(repo) == old_head
    assert not _rebase_in_progress(repo)
    assert _run(repo, "status", "--porcelain") == ""
