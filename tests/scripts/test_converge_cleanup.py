"""Unit tests for ``converge`` obsolete marking and cleanup.

Every repository, remote and destination lives under pytest's ``tmp_path``;
nothing here touches the real fleet, ``/root/git/_obsolete`` or the network.
The upstream is a local bare repository, so the ``canonical/main`` tracking ref
is produced with a normal ``git fetch canonical``.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

_CORE_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS = _CORE_ROOT / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from converge import state as state_mod  # noqa: E402
from converge.manifest import load  # noqa: E402
from converge.obsolete import (  # noqa: E402
    ObsoleteUsageError,
    cleanup,
    mark_obsolete,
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


def _make_fork(tmp_path: Path, *, name: str = "cat-foo", ahead: int = 0) -> Path:
    """Create a work repo whose ``canonical/main`` is a local bare repo."""
    bare = tmp_path / "remotes" / f"{name}.git"
    bare.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "init", "--bare", "-b", "main", str(bare)],
        check=True,
        capture_output=True,
        text=True,
    )
    repo = tmp_path / "plugins" / name
    repo.mkdir(parents=True)
    _run(repo, "init", "-b", "main")
    _run(repo, "config", "user.email", "converge@example.com")
    _run(repo, "config", "user.name", "Converge Test")
    _commit(repo, "base.txt", "base\n", "initial")
    _run(repo, "remote", "add", "canonical", str(bare))
    _run(repo, "push", "-u", "canonical", "main")
    for index in range(ahead):
        _commit(repo, f"local{index}.txt", f"local {index}\n", f"local {index}")
    _run(repo, "fetch", "canonical")
    return repo


def _repo(
    path: Path,
    *,
    name: str = "cat-foo",
    status: str = "obsolete-fork",
    canonical_url: str = "https://github.com/Grinning-Cat-RAG/cat-foo",
) -> dict:
    return {
        "name": name,
        "path": str(path),
        "installed_id": name.replace("-", "_"),
        "kind": "plugin",
        "status": status,
        "canonical_url": canonical_url,
        "default_branch": "main",
    }


def _write_state(path: Path, entries: dict[str, dict]) -> None:
    lines = ["[state]"]
    for name, entry in entries.items():
        lines += ["", f'[state."{name}"]']
        for key, value in entry.items():
            if isinstance(value, bool):
                lines.append(f"{key} = {'true' if value else 'false'}")
            else:
                lines.append(f'{key} = "{value}"')
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _manifest(tmp_path: Path, repos: list[dict], state: dict | None = None):
    deploy = tmp_path / "deploy"
    deploy.mkdir(exist_ok=True)
    lines = ["version = 1", f'deployment_root = "{deploy}"']
    for repo in repos:
        lines += [
            "",
            "[[repos]]",
            f'name = "{repo["name"]}"',
            f'path = "{repo["path"]}"',
            f'installed_id = "{repo["installed_id"]}"',
            f'kind = "{repo["kind"]}"',
            f'status = "{repo["status"]}"',
            f'canonical_url = "{repo["canonical_url"]}"',
            f'default_branch = "{repo["default_branch"]}"',
            "managed = true",
        ]
    manifest_path = tmp_path / "converge.toml"
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    state_path = tmp_path / "converge.state.toml"
    if state is not None:
        _write_state(state_path, state)
    return load(str(manifest_path), str(state_path)), state_path


def _obsolete_root(tmp_path: Path) -> Path:
    return tmp_path / "_obsolete"


def test_mark_then_cleanup_moves_fully_upstreamed_fork(tmp_path: Path) -> None:
    repo_path = _make_fork(tmp_path)
    manifest, state_path = _manifest(tmp_path, [_repo(repo_path)])
    target = _obsolete_root(tmp_path) / "cat-foo"
    marker = repo_path / "OBSOLETE.md"

    plan = mark_obsolete("cat-foo", manifest=manifest)
    assert plan["status"] == "dry-run"
    assert plan["dry_run"] is True
    assert plan["repo"] == "cat-foo"
    assert plan["commands"]
    assert not marker.exists()
    assert state_mod.load_state(str(state_path)) == {}

    marked = mark_obsolete("cat-foo", manifest=manifest, dry_run=False, yes=True)
    assert marked["status"] == "marked"
    assert marked["dry_run"] is False
    assert marker.exists()
    text = marker.read_text(encoding="utf-8")
    assert "https://github.com/Grinning-Cat-RAG/cat-foo" in text
    assert re.search(r"\d{4}-\d{2}-\d{2}", text)
    assert state_mod.load_state(str(state_path))["cat-foo"]["obsolete"] is True

    planned = cleanup(manifest=manifest, obsolete_root=str(_obsolete_root(tmp_path)))
    assert len(planned) == 1
    assert planned[0]["status"] == "dry-run"
    assert planned[0]["dry_run"] is True
    assert planned[0]["moved_to"] is None
    assert repo_path.is_dir()
    assert not target.exists()
    assert "moved_to" not in state_mod.load_state(str(state_path))["cat-foo"]

    moved = cleanup(
        manifest=manifest,
        dry_run=False,
        yes=True,
        obsolete_root=str(_obsolete_root(tmp_path)),
    )
    assert len(moved) == 1
    assert moved[0]["status"] == "moved"
    assert moved[0]["dry_run"] is False
    assert moved[0]["moved_to"] == str(target)
    assert not repo_path.exists()
    assert (target / "OBSOLETE.md").exists()
    assert state_mod.load_state(str(state_path))["cat-foo"]["moved_to"] == str(target)


def test_mark_refuses_fork_with_unupstreamed_commits(tmp_path: Path) -> None:
    repo_path = _make_fork(tmp_path, ahead=1)
    manifest, state_path = _manifest(tmp_path, [_repo(repo_path)])

    result = mark_obsolete("cat-foo", manifest=manifest, dry_run=False, yes=True)

    assert result["status"] == "skipped"
    assert "un-upstreamed" in result["reason"]
    assert not (repo_path / "OBSOLETE.md").exists()
    assert state_mod.load_state(str(state_path)) == {}


def test_mark_refuses_canonical_deh_rag_born_repo(tmp_path: Path) -> None:
    repo_path = _make_fork(tmp_path)
    manifest, _ = _manifest(tmp_path, [_repo(repo_path, status="canonical")])

    with pytest.raises(ObsoleteUsageError):
        mark_obsolete("cat-foo", manifest=manifest, dry_run=False, yes=True)

    assert not (repo_path / "OBSOLETE.md").exists()


def test_mark_missing_tracking_ref_is_a_clear_error(tmp_path: Path) -> None:
    repo_path = _make_fork(tmp_path)
    _run(repo_path, "update-ref", "-d", "refs/remotes/canonical/main")
    manifest, _ = _manifest(tmp_path, [_repo(repo_path)])

    with pytest.raises(ObsoleteUsageError) as excinfo:
        mark_obsolete("cat-foo", manifest=manifest)

    message = str(excinfo.value)
    assert "canonical/main" in message
    assert "fetch" in message


def test_mark_already_obsolete_is_skipped(tmp_path: Path) -> None:
    repo_path = _make_fork(tmp_path)
    manifest, state_path = _manifest(
        tmp_path, [_repo(repo_path)], state={"cat-foo": {"obsolete": True}}
    )

    result = mark_obsolete("cat-foo", manifest=manifest, dry_run=False, yes=True)

    assert result["status"] == "skipped"
    assert "already" in result["reason"]
    assert not (repo_path / "OBSOLETE.md").exists()
    assert state_mod.load_state(str(state_path))["cat-foo"]["obsolete"] is True


def test_cleanup_refuses_dirty_repo(tmp_path: Path) -> None:
    repo_path = _make_fork(tmp_path)
    manifest, state_path = _manifest(
        tmp_path, [_repo(repo_path)], state={"cat-foo": {"obsolete": True}}
    )
    (repo_path / "base.txt").write_text("dirty\n", encoding="utf-8")

    result = cleanup(
        manifest=manifest,
        dry_run=False,
        yes=True,
        obsolete_root=str(_obsolete_root(tmp_path)),
    )

    assert result[0]["status"] == "skipped"
    assert "dirty" in result[0]["reason"]
    assert repo_path.is_dir()
    assert "moved_to" not in state_mod.load_state(str(state_path))["cat-foo"]


def test_cleanup_refuses_unupstreamed_commit(tmp_path: Path) -> None:
    repo_path = _make_fork(tmp_path, ahead=1)
    manifest, _ = _manifest(
        tmp_path, [_repo(repo_path)], state={"cat-foo": {"obsolete": True}}
    )

    result = cleanup(
        manifest=manifest,
        dry_run=False,
        yes=True,
        obsolete_root=str(_obsolete_root(tmp_path)),
    )

    assert result[0]["status"] == "skipped"
    assert "un-upstreamed" in result[0]["reason"]
    assert repo_path.is_dir()


def test_cleanup_refuses_canonical_even_when_state_says_obsolete(tmp_path: Path) -> None:
    repo_path = _make_fork(tmp_path)
    manifest, _ = _manifest(
        tmp_path,
        [_repo(repo_path, status="canonical")],
        state={"cat-foo": {"obsolete": True}},
    )

    result = cleanup(
        manifest=manifest,
        dry_run=False,
        yes=True,
        obsolete_root=str(_obsolete_root(tmp_path)),
    )

    assert result[0]["status"] == "skipped"
    assert "canonical" in result[0]["reason"]
    assert repo_path.is_dir()


def test_cleanup_refuses_existing_target(tmp_path: Path) -> None:
    repo_path = _make_fork(tmp_path)
    manifest, _ = _manifest(
        tmp_path, [_repo(repo_path)], state={"cat-foo": {"obsolete": True}}
    )
    target = _obsolete_root(tmp_path) / "cat-foo"
    target.mkdir(parents=True)
    (target / "keep.txt").write_text("keep\n", encoding="utf-8")

    result = cleanup(
        manifest=manifest,
        dry_run=False,
        yes=True,
        obsolete_root=str(_obsolete_root(tmp_path)),
    )

    assert result[0]["status"] == "skipped"
    assert "target already exists" in result[0]["reason"]
    assert repo_path.is_dir()
    assert (target / "keep.txt").exists()


def test_cleanup_dry_run_writes_nothing(tmp_path: Path) -> None:
    repo_path = _make_fork(tmp_path)
    manifest, state_path = _manifest(
        tmp_path, [_repo(repo_path)], state={"cat-foo": {"obsolete": True}}
    )
    before = state_path.read_text(encoding="utf-8")

    result = cleanup(manifest=manifest, obsolete_root=str(_obsolete_root(tmp_path)))

    assert result[0]["status"] == "dry-run"
    assert result[0]["dry_run"] is True
    assert result[0]["commands"]
    assert repo_path.is_dir()
    assert state_path.read_text(encoding="utf-8") == before


def test_cleanup_is_per_target_isolated(tmp_path: Path) -> None:
    good = _make_fork(tmp_path, name="cat-good")
    dirty = _make_fork(tmp_path, name="cat-dirty")
    (dirty / "base.txt").write_text("dirty\n", encoding="utf-8")
    manifest, state_path = _manifest(
        tmp_path,
        [_repo(good, name="cat-good"), _repo(dirty, name="cat-dirty")],
        state={
            "cat-good": {"obsolete": True},
            "cat-dirty": {"obsolete": True},
        },
    )
    root = _obsolete_root(tmp_path)

    result = cleanup(manifest=manifest, dry_run=False, yes=True, obsolete_root=str(root))

    by_name = {item["repo"]: item for item in result}
    assert by_name["cat-good"]["status"] == "moved"
    assert by_name["cat-dirty"]["status"] == "skipped"
    assert (root / "cat-good").is_dir()
    assert dirty.is_dir()
    state = state_mod.load_state(str(state_path))
    assert state["cat-good"]["moved_to"] == str(root / "cat-good")
    assert "moved_to" not in state["cat-dirty"]


def test_state_writer_preserves_unrelated_entries_and_keys(tmp_path: Path) -> None:
    repo_path = _make_fork(tmp_path)
    manifest, state_path = _manifest(
        tmp_path,
        [_repo(repo_path)],
        state={
            "cat-other": {"obsolete": False, "moved_to": "/tmp/elsewhere"},
            "cat-foo": {"note": "keep me"},
        },
    )

    mark_obsolete("cat-foo", manifest=manifest, dry_run=False, yes=True)

    state = state_mod.load_state(str(state_path))
    assert state["cat-other"] == {
        "obsolete": False,
        "moved_to": "/tmp/elsewhere",
    }
    assert state["cat-foo"]["note"] == "keep me"
    assert state["cat-foo"]["obsolete"] is True


def test_cleanup_result_has_the_documented_keys(tmp_path: Path) -> None:
    repo_path = _make_fork(tmp_path)
    manifest, _ = _manifest(
        tmp_path, [_repo(repo_path)], state={"cat-foo": {"obsolete": True}}
    )

    item = cleanup(
        manifest=manifest,
        dry_run=False,
        yes=True,
        obsolete_root=str(_obsolete_root(tmp_path)),
    )[0]

    for key in ("repo", "status", "commands", "reason", "error", "moved_to", "dry_run"):
        assert key in item
