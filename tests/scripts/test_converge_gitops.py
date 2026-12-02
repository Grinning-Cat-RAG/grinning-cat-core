"""Unit tests for the read-only ``converge`` git helpers.

Fixture repos are created under pytest's ``tmp_path``; nothing here touches
the real fleet or the network.
"""

from __future__ import annotations

import io
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

_CORE_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS = _CORE_ROOT / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from converge import gitops  # noqa: E402


def _run(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


def _make_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(
        ["git", "init", "-b", "main", str(repo)],
        check=True,
        capture_output=True,
        text=True,
    )
    _run(repo, "config", "user.email", "converge@example.com")
    _run(repo, "config", "user.name", "Converge Test")
    (repo / "hello.txt").write_text("hi\n", encoding="utf-8")
    _run(repo, "add", "hello.txt")
    _run(repo, "commit", "-m", "initial")
    return repo


def _commit(repo: Path, name: str) -> str:
    (repo / name).write_text(name + "\n", encoding="utf-8")
    _run(repo, "add", name)
    _run(repo, "commit", "-m", f"add {name}")
    return _run(repo, "rev-parse", "HEAD").strip()


def test_is_repo_true_for_repo_false_for_plain_dir(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    plain = tmp_path / "plain"
    plain.mkdir()
    assert gitops.is_repo(repo) is True
    assert gitops.is_repo(plain) is False
    assert gitops.is_repo(tmp_path / "missing") is False


def test_toplevel_and_branch(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    top = gitops.toplevel(repo)
    assert top is not None
    assert os.path.realpath(top) == os.path.realpath(repo)
    assert gitops.branch(repo) == "main"


def test_branch_is_none_when_detached(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    head = _run(repo, "rev-parse", "HEAD").strip()
    _run(repo, "checkout", "--detach", head)
    assert gitops.branch(repo) is None


def test_is_dirty(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    assert gitops.is_dirty(repo) is False
    (repo / "hello.txt").write_text("changed\n", encoding="utf-8")
    assert gitops.is_dirty(repo) is True


def test_rev_parse(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    sha = gitops.rev_parse(repo, "HEAD")
    assert sha is not None
    assert len(sha) == 40
    assert sha == _run(repo, "rev-parse", "HEAD").strip()
    assert gitops.rev_parse(repo, "does-not-exist") is None


def test_ahead_behind_counts(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    first = _run(repo, "rev-parse", "HEAD").strip()
    _commit(repo, "second.txt")

    assert gitops.ahead_behind(repo, "HEAD", first) == (1, 0)
    assert gitops.ahead_behind(repo, first, "HEAD") == (0, 1)
    assert gitops.ahead_behind(repo, "HEAD", "HEAD") == (0, 0)


def test_ahead_behind_missing_upstream_returns_none(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    assert gitops.ahead_behind(repo, "HEAD", "no-such-ref") is None
    assert gitops.ahead_behind(repo, "HEAD", "") is None


def test_archive_bytes_and_ls_tree(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    _commit(repo, "second.txt")

    names = gitops.ls_tree(repo, "HEAD")
    assert names == ["hello.txt", "second.txt"]

    data = gitops.archive_bytes(repo, "HEAD")
    assert isinstance(data, bytes) and data
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tar:
        members = sorted(tar.getnames())
        assert members == ["hello.txt", "second.txt"]
        extracted = tar.extractfile("hello.txt")
        assert extracted is not None
        assert extracted.read() == b"hi\n"


def test_has_tag(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    assert gitops.has_tag(repo, "v1.0.0") is False
    _run(repo, "tag", "v1.0.0")
    assert gitops.has_tag(repo, "v1.0.0") is True


def test_merge_base_is_ancestor(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    first = _run(repo, "rev-parse", "HEAD").strip()
    _commit(repo, "second.txt")

    assert gitops.merge_base_is_ancestor(repo, first, "HEAD") is True
    assert gitops.merge_base_is_ancestor(repo, "HEAD", first) is False
    assert gitops.merge_base_is_ancestor(repo, "nope", "HEAD") is False


def test_resolve_default_branch_main(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    assert gitops.resolve_default_branch(repo) == "main"


def test_resolve_default_branch_master(tmp_path: Path) -> None:
    repo = tmp_path / "masterrepo"
    repo.mkdir()
    subprocess.run(
        ["git", "init", "-b", "master", str(repo)],
        check=True,
        capture_output=True,
        text=True,
    )
    _run(repo, "config", "user.email", "converge@example.com")
    _run(repo, "config", "user.name", "Converge Test")
    (repo / "a.txt").write_text("a\n", encoding="utf-8")
    _run(repo, "add", "a.txt")
    _run(repo, "commit", "-m", "initial")
    assert gitops.resolve_default_branch(repo) == "master"


def test_pre_push_refs_parses_stdin() -> None:
    stdin_text = (
        "refs/heads/feat/x aaa111 refs/heads/feat/x bbb222\n"
        "\n"
        "refs/heads/main ccc333 refs/heads/main 0000000000000000000000000000000000000000\n"
    )
    assert gitops.pre_push_refs(stdin_text) == [
        ("refs/heads/feat/x", "aaa111", "refs/heads/feat/x", "bbb222"),
        (
            "refs/heads/main",
            "ccc333",
            "refs/heads/main",
            "0000000000000000000000000000000000000000",
        ),
    ]


def test_pre_push_refs_ignores_blank_and_truncated_lines() -> None:
    assert gitops.pre_push_refs("") == []
    assert gitops.pre_push_refs("   \n\n") == []
    assert gitops.pre_push_refs("refs/heads/x abc refs/heads/x\n") == []
