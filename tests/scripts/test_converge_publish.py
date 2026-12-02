"""Unit tests for the ``converge`` publish/release modules.

Every fixture repo and canonical remote lives under pytest's ``tmp_path``:
the "canonical" remote is a local bare repository, so nothing here touches
GitHub, the real fleet, or the network.  Dry runs must never push, add a
remote, or create a tag.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

_CORE_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS = _CORE_ROOT / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from converge.manifest import Manifest, Repo  # noqa: E402
from converge.publish import (  # noqa: E402
    PublishAbortError,
    PublishUsageError,
    publish,
    release,
    render,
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


def _make_bare(tmp_path: Path, name: str) -> Path:
    bare = tmp_path / "remotes" / f"{name}.git"
    bare.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "init", "--bare", "-b", "main", str(bare)],
        check=True,
        capture_output=True,
        text=True,
    )
    return bare


def _make_repo(
    tmp_path: Path,
    *,
    name: str = "cat-foo",
    version: str = "0.1.0",
    branch: str | None = "feat/x",
    remote: bool = True,
) -> tuple[Path, Path]:
    repo = tmp_path / "src" / name
    repo.mkdir(parents=True)
    subprocess.run(
        ["git", "init", "-b", "main", str(repo)],
        check=True,
        capture_output=True,
        text=True,
    )
    _run(repo, "config", "user.email", "converge@example.com")
    _run(repo, "config", "user.name", "Converge Test")
    (repo / "plugin.json").write_text(
        json.dumps({"id": "cat_foo", "version": version}), encoding="utf-8"
    )
    (repo / "main.py").write_text("VALUE = 1\n", encoding="utf-8")
    _run(repo, "add", "-A")
    _run(repo, "commit", "-m", "initial")

    bare = _make_bare(tmp_path, name)
    if remote:
        _run(repo, "remote", "add", "canonical", str(bare))
        _run(repo, "push", "canonical", "HEAD:main")

    if branch:
        _run(repo, "checkout", "-b", branch)
        (repo / "feature.py").write_text("FEATURE = 1\n", encoding="utf-8")
        _run(repo, "add", "-A")
        _run(repo, "commit", "-m", "feature")
    return repo, bare


def _repo(
    source: Path,
    *,
    name: str = "cat-foo",
    canonical_url: str = "https://github.com/deh-rag/cat-foo",
) -> Repo:
    return Repo(
        name=name,
        path=str(source),
        installed_id="cat_foo",
        kind="plugin",
        status="canonical",
        canonical_url=canonical_url,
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


def test_dry_run_prints_push_line_and_compare_url(tmp_path: Path) -> None:
    repo, bare = _make_repo(tmp_path)
    manifest = _manifest(tmp_path, [_repo(repo)])

    result = publish("cat-foo", manifest=manifest, dry_run=True)

    assert result["status"] == "dry-run"
    assert result["push_command"] == "git push canonical HEAD:feat/x"
    assert result["compare_url"] == (
        "https://github.com/deh-rag/cat-foo/compare/main...feat/x?expand=1"
    )
    assert "git push canonical HEAD:feat/x" in result["commands"]
    assert result["blockers"] == []

    text = render(result)
    assert "git push canonical HEAD:feat/x" in text
    assert result["compare_url"] in text

    refs = _run(bare, "for-each-ref", "--format=%(refname)")
    assert "refs/heads/feat/x" not in refs


def test_yes_pushes_feature_branch(tmp_path: Path) -> None:
    repo, bare = _make_repo(tmp_path)
    head = _head(repo)
    manifest = _manifest(tmp_path, [_repo(repo)])

    result = publish("cat-foo", manifest=manifest, dry_run=False, yes=True)

    assert result["status"] == "pushed"
    assert result["dry_run"] is False
    pushed = _run(bare, "rev-parse", "refs/heads/feat/x").strip()
    assert pushed == head


def test_dry_run_on_main_reports_blocker_without_pushing(tmp_path: Path) -> None:
    repo, bare = _make_repo(tmp_path, branch=None)
    manifest = _manifest(tmp_path, [_repo(repo)])

    result = publish("cat-foo", manifest=manifest, dry_run=True)

    assert result["status"] == "blocked"
    assert any("main" in blocker for blocker in result["blockers"])
    assert result["push_command"] == "git push canonical HEAD:main"
    refs = _run(bare, "for-each-ref", "--format=%(refname)")
    assert "refs/heads/feat/x" not in refs


def test_main_branch_aborts_when_acting(tmp_path: Path) -> None:
    repo, bare = _make_repo(tmp_path, branch=None)
    manifest = _manifest(tmp_path, [_repo(repo)])

    with pytest.raises(PublishAbortError):
        publish("cat-foo", manifest=manifest, dry_run=False, yes=True)

    refs = _run(bare, "for-each-ref", "--format=%(refname)")
    assert "refs/heads/feat/x" not in refs


def test_dirty_tree_aborts_when_acting(tmp_path: Path) -> None:
    repo, _bare = _make_repo(tmp_path)
    (repo / "main.py").write_text("DIRTY = 1\n", encoding="utf-8")
    manifest = _manifest(tmp_path, [_repo(repo)])

    with pytest.raises(PublishAbortError):
        publish("cat-foo", manifest=manifest, dry_run=False, yes=True)


def test_missing_canonical_remote_without_add_remote_is_usage_error(
    tmp_path: Path,
) -> None:
    repo, _bare = _make_repo(tmp_path, remote=False)
    manifest = _manifest(tmp_path, [_repo(repo)])

    with pytest.raises(PublishUsageError):
        publish("cat-foo", manifest=manifest, dry_run=True)

    result = publish("cat-foo", manifest=manifest, dry_run=True, add_remote=True)
    assert any(
        command.startswith("git remote add canonical ")
        for command in result["commands"]
    )
    assert _git(repo, "remote", "get-url", "canonical").returncode != 0


def test_add_remote_creates_remote_when_acting(tmp_path: Path) -> None:
    repo, bare = _make_repo(tmp_path, remote=False)
    manifest = _manifest(tmp_path, [_repo(repo, canonical_url=str(bare))])

    result = publish(
        "cat-foo",
        manifest=manifest,
        dry_run=False,
        yes=True,
        add_remote=True,
    )

    assert result["status"] == "pushed"
    assert result["remote_added"] is True
    assert _run(repo, "remote", "get-url", "canonical").strip() == str(bare)
    assert _git(bare, "rev-parse", "refs/heads/feat/x").returncode == 0


def test_push_failure_is_recorded_as_push_blocked_without_retry(
    tmp_path: Path,
) -> None:
    repo, bare = _make_repo(tmp_path)
    attempts = tmp_path / "attempts.txt"
    hook = bare / "hooks" / "pre-receive"
    hook.write_text(
        "#!/bin/sh\n"
        f"echo x >> {attempts}\n"
        "echo 'denied by policy' >&2\n"
        "exit 1\n",
        encoding="utf-8",
    )
    hook.chmod(0o755)
    manifest = _manifest(tmp_path, [_repo(repo)])

    result = publish("cat-foo", manifest=manifest, dry_run=False, yes=True)

    assert result["status"] == "error"
    assert result["error_kind"] == "push_blocked"
    assert "denied by policy" in result["stderr"]
    assert attempts.read_text(encoding="utf-8").count("x") == 1
    assert _git(bare, "rev-parse", "refs/heads/feat/x").returncode != 0


def test_run_tests_failure_aborts_before_push(tmp_path: Path) -> None:
    repo, bare = _make_repo(tmp_path)
    tests_dir = repo / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_bad.py").write_text(
        "import sys\nprint('boom')\nsys.exit(1)\n", encoding="utf-8"
    )
    _run(repo, "add", "-A")
    _run(repo, "commit", "-m", "add failing test")
    manifest = _manifest(tmp_path, [_repo(repo)])

    with pytest.raises(PublishAbortError) as excinfo:
        publish(
            "cat-foo",
            manifest=manifest,
            dry_run=False,
            yes=True,
            run_tests=True,
        )

    assert "boom" in excinfo.value.detail
    assert _git(bare, "rev-parse", "refs/heads/feat/x").returncode != 0


def test_run_tests_passing_allows_push(tmp_path: Path) -> None:
    repo, bare = _make_repo(tmp_path)
    tests_dir = repo / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_ok.py").write_text("print('ok')\n", encoding="utf-8")
    _run(repo, "add", "-A")
    _run(repo, "commit", "-m", "add passing test")
    manifest = _manifest(tmp_path, [_repo(repo)])

    result = publish(
        "cat-foo",
        manifest=manifest,
        dry_run=False,
        yes=True,
        run_tests=True,
    )

    assert result["status"] == "pushed"
    assert result["tests"]["ran"]
    assert _git(bare, "rev-parse", "refs/heads/feat/x").returncode == 0


def test_missing_canonical_url_is_usage_error(tmp_path: Path) -> None:
    repo, _bare = _make_repo(tmp_path)
    manifest = _manifest(tmp_path, [_repo(repo, canonical_url="")])

    with pytest.raises(PublishUsageError):
        publish("cat-foo", manifest=manifest, dry_run=True)


def test_unknown_repo_is_usage_error(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path, [])

    with pytest.raises(PublishUsageError):
        publish("does-not-exist", manifest=manifest, dry_run=True)


def test_release_aborts_when_branch_not_merged(tmp_path: Path) -> None:
    repo, _bare = _make_repo(tmp_path)
    _run(repo, "fetch", "canonical")
    manifest = _manifest(tmp_path, [_repo(repo)])

    with pytest.raises(PublishAbortError):
        release("cat-foo", manifest=manifest, dry_run=False, yes=True)

    assert _run(repo, "tag", "--list", "v0.1.0").strip() == ""


def test_release_tags_and_pushes_after_merge(tmp_path: Path) -> None:
    repo, bare = _make_repo(tmp_path)
    head = _head(repo)
    _run(repo, "update-ref", "refs/remotes/canonical/main", head)
    manifest = _manifest(tmp_path, [_repo(repo)])

    result = release("cat-foo", manifest=manifest, dry_run=False, yes=True)

    assert result["status"] == "tagged"
    assert result["tag"] == "v0.1.0"
    assert _run(repo, "rev-parse", "refs/tags/v0.1.0").strip() == head
    assert _run(bare, "rev-parse", "refs/tags/v0.1.0").strip() == head


def test_release_reports_already_tagged(tmp_path: Path) -> None:
    repo, bare = _make_repo(tmp_path)
    head = _head(repo)
    _run(repo, "update-ref", "refs/remotes/canonical/main", head)
    _run(repo, "tag", "v0.1.0")
    manifest = _manifest(tmp_path, [_repo(repo)])

    result = release("cat-foo", manifest=manifest, dry_run=False, yes=True)

    assert result["status"] == "already-tagged"
    assert _git(bare, "rev-parse", "refs/tags/v0.1.0").returncode != 0


def test_release_dry_run_plans_without_tag(tmp_path: Path) -> None:
    repo, bare = _make_repo(tmp_path)
    head = _head(repo)
    _run(repo, "update-ref", "refs/remotes/canonical/main", head)
    manifest = _manifest(tmp_path, [_repo(repo)])

    result = release("cat-foo", manifest=manifest, dry_run=True)

    assert result["status"] == "dry-run"
    assert "git tag v0.1.0 HEAD" in result["commands"]
    assert "git push canonical refs/tags/v0.1.0" in result["commands"]
    assert _run(repo, "tag", "--list", "v0.1.0").strip() == ""
    assert _git(bare, "rev-parse", "refs/tags/v0.1.0").returncode != 0
