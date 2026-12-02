"""Unit tests for the deterministic ``converge`` install module.

Every fixture repo and deployment root lives under pytest's ``tmp_path``;
nothing here touches the real fleet, the network, or CAT.  ``os.chown`` is
always monkeypatched so the suite never changes real ownership.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_CORE_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS = _CORE_ROOT / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from converge import install as install_mod  # noqa: E402
from converge.install import (  # noqa: E402
    DirtyTreeError,
    install,
    install_many,
    restore,
)
from converge.manifest import Manifest, Repo  # noqa: E402

_RUNTIME_FILES = {"plugin.json", "main.py", ".gitignore"}
_JUNK = (
    ".venv/lib.py",
    "__pycache__/x.pyc",
    ".omo/note.md",
    ".opencode/x",
    ".idea/ws.xml",
    ".ruff_cache/c",
    "node_modules/pkg/index.js",
    "archive.zip",
    "tests/test_main.py",
)


def _run(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


def _make_repo(tmp_path: Path, *, name: str = "cat-foo") -> Path:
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
        json.dumps({"id": "cat_foo", "version": "0.1.0"}), encoding="utf-8"
    )
    (repo / "main.py").write_text("VALUE = 1\n", encoding="utf-8")
    (repo / ".gitignore").write_text("__pycache__/\n", encoding="utf-8")
    for relative in _JUNK:
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("junk\n", encoding="utf-8")
    _run(repo, "add", "-A", "-f")
    _run(repo, "commit", "-m", "initial")
    return repo


def _commit_change(repo: Path, relative: str, content: str) -> None:
    (repo / relative).write_text(content, encoding="utf-8")
    _run(repo, "add", relative)
    _run(repo, "commit", "-m", f"update {relative}")


def _repo(source: Path, name: str = "cat-foo", **overrides) -> Repo:
    values = dict(
        name=name,
        path=str(source),
        installed_id="cat_foo",
        kind="plugin",
        status="canonical",
        canonical_url="https://example.test/cat-foo",
        default_branch="main",
        managed=True,
    )
    values.update(overrides)
    return Repo(**values)


def _manifest(tmp_path: Path, repos: list[Repo], deployment_root: Path) -> Manifest:
    return Manifest(
        path=str(tmp_path / "converge.toml"),
        deployment_root=str(deployment_root),
        repos=repos,
    )


@pytest.fixture(autouse=True)
def chown_calls(monkeypatch):
    calls: list[tuple[str, int, int]] = []

    def fake_chown(path, uid, gid, **kwargs):
        calls.append((str(path), uid, gid))

    monkeypatch.setattr(install_mod.os, "chown", fake_chown)
    return calls


def _installed_files(target: Path) -> set[str]:
    files: set[str] = set()
    for dirpath, _dirnames, filenames in os.walk(target):
        for filename in filenames:
            absolute = Path(dirpath) / filename
            files.add(str(absolute.relative_to(target)))
    return files


def test_clean_install_excludes_git_tests_and_junk(tmp_path: Path) -> None:
    source = _make_repo(tmp_path)
    deploy = tmp_path / "deploy"
    deploy.mkdir()
    manifest = _manifest(tmp_path, [_repo(source)], deploy)

    result = install(
        "cat-foo",
        str(deploy),
        manifest=manifest,
        dry_run=False,
        yes=True,
        backup_root=str(tmp_path / "backups"),
    )

    target = deploy / "cat_foo"
    assert result["status"] == "installed"
    assert target.is_dir()
    assert not (target / ".git").exists()
    assert not (target / "tests").exists()
    assert _installed_files(target) == _RUNTIME_FILES
    assert (target / "main.py").read_text(encoding="utf-8") == "VALUE = 1\n"
    assert result["changes"]["added"] == len(_RUNTIME_FILES)
    assert result["backup"] is None


def test_second_install_is_idempotent(tmp_path: Path) -> None:
    source = _make_repo(tmp_path)
    deploy = tmp_path / "deploy"
    deploy.mkdir()
    manifest = _manifest(tmp_path, [_repo(source)], deploy)
    kwargs = dict(
        manifest=manifest,
        dry_run=False,
        yes=True,
        backup_root=str(tmp_path / "backups"),
    )

    install("cat-foo", str(deploy), **kwargs)
    second = install("cat-foo", str(deploy), **kwargs)

    assert second["status"] == "installed"
    changes = second["changes"]
    assert (changes["added"], changes["missing"], changes["changed"]) == (0, 0, 0)
    assert second["backup"] is not None
    assert _installed_files(deploy / "cat_foo") == _RUNTIME_FILES


def test_dry_run_makes_no_persistent_writes(tmp_path: Path) -> None:
    source = _make_repo(tmp_path)
    deploy = tmp_path / "deploy"
    deploy.mkdir()
    manifest = _manifest(tmp_path, [_repo(source)], deploy)

    result = install("cat-foo", str(deploy), manifest=manifest)

    assert result["status"] == "dry-run"
    assert result["dry_run"] is True
    assert result["changes"]["added"] == len(_RUNTIME_FILES)
    assert not (deploy / "cat_foo").exists()
    assert [p.name for p in deploy.iterdir() if p.name.startswith(".converge-")] == []


def test_dirty_guard_aborts_without_touching_target(tmp_path: Path) -> None:
    source = _make_repo(tmp_path)
    deploy = tmp_path / "deploy"
    target = deploy / "cat_foo"
    target.mkdir(parents=True)
    (target / "sentinel.txt").write_text("keep\n", encoding="utf-8")
    manifest = _manifest(tmp_path, [_repo(source)], deploy)
    (source / "main.py").write_text("DIRTY = 1\n", encoding="utf-8")

    with pytest.raises(DirtyTreeError):
        install(
            "cat-foo",
            str(deploy),
            manifest=manifest,
            dry_run=False,
            yes=True,
            backup_root=str(tmp_path / "backups"),
        )

    assert (target / "sentinel.txt").read_text(encoding="utf-8") == "keep\n"
    assert sorted(p.name for p in deploy.iterdir()) == ["cat_foo"]


def test_allow_dirty_proceeds_from_head_and_reports_diff(tmp_path: Path) -> None:
    source = _make_repo(tmp_path)
    deploy = tmp_path / "deploy"
    deploy.mkdir()
    manifest = _manifest(tmp_path, [_repo(source)], deploy)
    (source / "main.py").write_text("DIRTY = 1\n", encoding="utf-8")

    result = install(
        "cat-foo",
        str(deploy),
        manifest=manifest,
        dry_run=False,
        yes=True,
        allow_dirty=True,
        backup_root=str(tmp_path / "backups"),
    )

    assert result["status"] == "installed"
    assert result["dirty"] is True
    assert any("main.py" in line for line in result["ignored_changes"])
    assert (deploy / "cat_foo" / "main.py").read_text(encoding="utf-8") == "VALUE = 1\n"


def test_backup_then_restore_returns_previous_tree(tmp_path: Path) -> None:
    source = _make_repo(tmp_path)
    deploy = tmp_path / "deploy"
    deploy.mkdir()
    manifest = _manifest(tmp_path, [_repo(source)], deploy)
    backup_root = str(tmp_path / "backups")
    kwargs = dict(
        manifest=manifest,
        dry_run=False,
        yes=True,
        backup_root=backup_root,
    )

    install("cat-foo", str(deploy), **kwargs)
    _commit_change(source, "main.py", "VALUE = 2\n")
    second = install("cat-foo", str(deploy), **kwargs)

    assert (deploy / "cat_foo" / "main.py").read_text(encoding="utf-8") == "VALUE = 2\n"
    backup_ts = second["backup_ts"]
    assert backup_ts is not None
    backup_dir = Path(backup_root) / backup_ts / "cat_foo"
    assert (backup_dir / "main.py").read_text(encoding="utf-8") == "VALUE = 1\n"

    restored = restore(
        backup_ts,
        str(deploy),
        backup_root=backup_root,
        dry_run=False,
        yes=True,
    )

    assert [item["status"] for item in restored] == ["restored"]
    assert (deploy / "cat_foo" / "main.py").read_text(encoding="utf-8") == "VALUE = 1\n"
    assert not (deploy / "cat_foo" / "tests").exists()


def test_ownership_is_set_to_uid_gid(tmp_path: Path, chown_calls) -> None:
    source = _make_repo(tmp_path)
    deploy = tmp_path / "deploy"
    deploy.mkdir()
    manifest = _manifest(tmp_path, [_repo(source)], deploy)

    result = install(
        "cat-foo",
        str(deploy),
        manifest=manifest,
        dry_run=False,
        yes=True,
        backup_root=str(tmp_path / "backups"),
        uid=1234,
        gid=5678,
    )

    assert result["uid"] == 1234 and result["gid"] == 5678
    target = str(deploy / "cat_foo")
    relevant = [
        (path, uid, gid)
        for path, uid, gid in chown_calls
        if path == target or path.startswith(target + os.sep)
    ]
    chowned = {path for path, _uid, _gid in relevant}
    assert target in chowned
    for relative in _RUNTIME_FILES:
        assert os.path.join(target, relative) in chowned
    assert {uid for _p, uid, _g in relevant} == {1234}
    assert {gid for _p, _u, gid in relevant} == {5678}


def test_export_ignore_warns_but_does_not_fail(tmp_path: Path) -> None:
    source = _make_repo(tmp_path)
    (source / "docs").mkdir()
    (source / "docs" / "secret.txt").write_text("secret\n", encoding="utf-8")
    (source / ".gitattributes").write_text(
        "docs/secret.txt export-ignore\n", encoding="utf-8"
    )
    _run(source, "add", "-A", "-f")
    _run(source, "commit", "-m", "add export-ignore docs")
    deploy = tmp_path / "deploy"
    deploy.mkdir()
    manifest = _manifest(tmp_path, [_repo(source)], deploy)

    result = install("cat-foo", str(deploy), manifest=manifest)

    assert result["status"] == "dry-run"
    assert any("docs/secret.txt" in warning for warning in result["warnings"])
    # tests/ is export-ignore-safe and must not produce a warning.
    assert not any("tests/" in warning for warning in result["warnings"])


def test_external_and_protected_repos_are_skipped(tmp_path: Path) -> None:
    source = _make_repo(tmp_path)
    deploy = tmp_path / "deploy"
    deploy.mkdir()

    external = _repo(source, name="ext", kind="external", installed_id="ext")
    protected = _repo(source, name="prot", installed_id="prot", protected=True)
    manifest = _manifest(tmp_path, [external, protected], deploy)

    external_result = install("ext", str(deploy), manifest=manifest)
    protected_result = install("prot", str(deploy), manifest=manifest)

    assert external_result["status"] == "skipped"
    assert protected_result["status"] == "skipped"
    assert not (deploy / "ext").exists()
    assert not (deploy / "prot").exists()


def test_install_many_shares_one_backup_timestamp(tmp_path: Path) -> None:
    first = _make_repo(tmp_path / "a", name="cat-a")
    second = _make_repo(tmp_path / "b", name="cat-b")
    deploy = tmp_path / "deploy"
    deploy.mkdir()
    manifest = _manifest(
        tmp_path,
        [
            _repo(first, name="cat-a", installed_id="cat_a"),
            _repo(second, name="cat-b", installed_id="cat_b"),
        ],
        deploy,
    )
    backup_root = str(tmp_path / "backups")
    kwargs = dict(
        manifest=manifest, dry_run=False, yes=True, backup_root=backup_root
    )
    install_many(["cat-a", "cat-b"], str(deploy), **kwargs)
    _commit_change(first, "main.py", "VALUE = 2\n")
    _commit_change(second, "main.py", "VALUE = 2\n")

    results = install_many(["cat-a", "cat-b"], str(deploy), **kwargs)

    stamps = {item["backup_ts"] for item in results}
    assert len(stamps) == 1
    stamp = stamps.pop()
    assert (Path(backup_root) / stamp / "cat_a" / "main.py").exists()
    assert (Path(backup_root) / stamp / "cat_b" / "main.py").exists()


def test_install_many_isolates_failures(tmp_path: Path) -> None:
    bad = _make_repo(tmp_path, name="cat-bad")
    good = _make_repo(tmp_path, name="cat-good")
    deploy = tmp_path / "deploy"
    deploy.mkdir()
    bad_repo = _repo(bad, name="cat-bad", installed_id="cat_bad")
    good_repo = _repo(good, name="cat-good", installed_id="cat_good")
    manifest = _manifest(tmp_path, [bad_repo, good_repo], deploy)
    (bad / "main.py").write_text("DIRTY = 1\n", encoding="utf-8")

    results = install_many(
        ["cat-bad", "cat-good"],
        str(deploy),
        manifest=manifest,
        dry_run=False,
        yes=True,
        backup_root=str(tmp_path / "backups"),
    )

    by_repo = {item["repo"]: item for item in results}
    assert by_repo["cat-bad"]["status"] == "error"
    assert by_repo["cat-good"]["status"] == "installed"
    assert not (deploy / "cat_bad").exists()
    assert (deploy / "cat_good").is_dir()


def test_resolve_by_installed_id_and_unknown(tmp_path: Path) -> None:
    source = _make_repo(tmp_path)
    deploy = tmp_path / "deploy"
    deploy.mkdir()
    manifest = _manifest(tmp_path, [_repo(source)], deploy)

    result = install("cat_foo", str(deploy), manifest=manifest)
    assert result["status"] == "dry-run"

    with pytest.raises(install_mod.InstallError):
        install("does-not-exist", str(deploy), manifest=manifest)
