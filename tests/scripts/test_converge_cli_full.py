"""End-to-end CLI dispatch tests for the converged ``converge`` subcommands.

These exercise the argparse wiring, the ``--json`` contract, the dry-run /
``--yes`` behaviour and the exit-code matrix (0/1/2/3).  Fixtures live under
``tmp_path``; nothing touches the real fleet, the network, or the container.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

import pytest

_CORE_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS = _CORE_ROOT / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from converge import converge, gitops  # noqa: E402

CONVERGE_PY = _SCRIPTS / "converge" / "converge.py"


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


def _make_repo(
    tmp_path: Path,
    *,
    name: str = "cat-foo",
    branch: str = "main",
    version: str | None = "1.0.0",
    tag: bool = True,
) -> Path:
    repo = tmp_path / "src" / name
    repo.mkdir(parents=True)
    subprocess.run(
        ["git", "init", "-b", branch, str(repo)],
        check=True,
        capture_output=True,
        text=True,
    )
    _git(repo, "config", "user.email", "converge@example.com")
    _git(repo, "config", "user.name", "Converge Test")
    if version is not None:
        (repo / "plugin.json").write_text(
            json.dumps({"version": version}) + "\n", encoding="utf-8"
        )
    (repo / "main.py").write_text("print('hello')\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "initial")
    if version is not None and tag:
        _git(repo, "tag", f"v{version}")
    return repo


def _track(repo: Path, ref: str) -> None:
    sha = _git(repo, "rev-parse", "HEAD").strip()
    _git(repo, "update-ref", ref, sha)


def _install_from_head(repo: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    raw = gitops.archive_bytes(repo, "HEAD")
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            target = dest / member.name
            target.parent.mkdir(parents=True, exist_ok=True)
            source = tar.extractfile(member)
            assert source is not None
            target.write_bytes(source.read())


def _entry(
    path: Path,
    *,
    name: str = "cat-foo",
    installed_id: str = "cat_foo",
    kind: str = "plugin",
    status: str = "canonical",
    managed: bool = True,
    protected: bool = False,
    default_branch: str = "main",
) -> dict:
    return {
        "name": name,
        "path": str(path),
        "installed_id": installed_id,
        "kind": kind,
        "status": status,
        "origin_url": "https://github.com/example/cat-foo",
        "canonical_url": "https://github.com/example/cat-foo",
        "upstream_url": "",
        "default_branch": default_branch,
        "managed": managed,
        "protected": protected,
    }


def _toml(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return json.dumps(str(value))


def _write_manifest(
    path: Path,
    deployment_root: Path,
    entries: list[dict],
    *,
    state: dict[str, dict] | None = None,
) -> Path:
    lines = ["version = 1", f"deployment_root = {_toml(deployment_root)}", ""]
    for entry in entries:
        lines.append("[[repos]]")
        for key, value in entry.items():
            lines.append(f"{key} = {_toml(value)}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    if state:
        state_lines = ["[state]", ""]
        for name, fields in state.items():
            state_lines.append(f'[state."{name}"]')
            for key, value in fields.items():
                state_lines.append(f"{key} = {_toml(value)}")
            state_lines.append("")
        (path.parent / "converge.state.toml").write_text(
            "\n".join(state_lines), encoding="utf-8"
        )
    return path


def _tree(root: Path) -> dict[str, bytes]:
    if not root.exists():
        return {}
    tree: dict[str, bytes] = {}
    for base, _dirs, files in os.walk(root):
        for name in files:
            absolute = Path(base) / name
            tree[str(absolute.relative_to(root))] = absolute.read_bytes()
    return tree


def _run(argv: list[str]) -> int:
    return converge.main(argv)


def _json_ok(argv: list[str], capsys) -> Any:
    code = _run(argv)
    payload = json.loads(capsys.readouterr().out)
    assert code == 0, payload
    return payload


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def test_help_lists_every_subcommand(capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        converge.main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    for command in (
        "classify",
        "status",
        "check",
        "install",
        "publish",
        "release",
        "sync-upstream",
        "mark-obsolete",
        "cleanup",
        "hooks",
    ):
        assert command in out


def test_hooks_has_nested_install_uninstall(capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        converge.main(["hooks", "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "install" in out and "uninstall" in out


def test_usage_error_exit_two(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    manifest = _write_manifest(
        tmp_path / "converge.toml", tmp_path / "deploy", [_entry(repo)]
    )
    result = subprocess.run(
        [sys.executable, str(CONVERGE_PY), "check", "--manifest", str(manifest),
         "--repo", "does-not-exist"],
        capture_output=True,
        text=True,
        env={**os.environ},
    )
    assert result.returncode == 2, result.stderr
    assert "matches no manifest entry" in result.stderr


# ---------------------------------------------------------------------------
# Dry-run performs no write
# ---------------------------------------------------------------------------


def test_install_dry_run_no_write(tmp_path: Path, capsys) -> None:
    repo = _make_repo(tmp_path)
    deploy = tmp_path / "deploy"
    _install_from_head(repo, deploy / "cat_foo")
    manifest = _write_manifest(tmp_path / "converge.toml", deploy, [_entry(repo)])

    before_repo = _git(repo, "status", "--porcelain")
    before_tree = _tree(deploy)

    _json_ok(
        ["install", "--manifest", str(manifest), "--repo", "cat-foo", "--json"],
        capsys,
    )
    assert _git(repo, "status", "--porcelain") == before_repo
    assert _tree(deploy) == before_tree


def test_publish_dry_run_no_write(tmp_path: Path, capsys) -> None:
    repo = _make_repo(tmp_path, branch="feat/work", version=None)
    _git(repo, "remote", "add", "canonical", "https://github.com/example/cat-foo")
    manifest = _write_manifest(
        tmp_path / "converge.toml", tmp_path / "deploy", [_entry(repo)]
    )
    head = _git(repo, "rev-parse", "HEAD")
    before = _git(repo, "status", "--porcelain")

    payload = _json_ok(
        ["publish", "--manifest", str(manifest), "--repo", "cat-foo", "--json"],
        capsys,
    )
    assert payload["status"] == "dry-run"
    assert _git(repo, "rev-parse", "HEAD") == head
    assert _git(repo, "status", "--porcelain") == before


def test_release_dry_run_no_write(tmp_path: Path, capsys) -> None:
    repo = _make_repo(tmp_path, version="1.0.0", tag=False)
    _git(repo, "remote", "add", "canonical", "https://github.com/example/cat-foo")
    _track(repo, "refs/remotes/canonical/main")
    manifest = _write_manifest(
        tmp_path / "converge.toml", tmp_path / "deploy", [_entry(repo)]
    )

    payload = _json_ok(
        ["release", "--manifest", str(manifest), "--repo", "cat-foo", "--json"],
        capsys,
    )
    assert payload["status"] == "dry-run"
    assert payload["tag"] == "v1.0.0"
    tags = subprocess.run(
        ["git", "-C", str(repo), "tag"], capture_output=True, text=True, check=True
    ).stdout.split()
    assert "v1.0.0" not in tags


def test_sync_upstream_dry_run_no_write(tmp_path: Path, capsys) -> None:
    repo = _make_repo(tmp_path, version=None)
    _track(repo, "refs/remotes/canonical/main")
    manifest = _write_manifest(
        tmp_path / "converge.toml", tmp_path / "deploy", [_entry(repo)]
    )
    head = _git(repo, "rev-parse", "HEAD")

    payload = _json_ok(
        ["sync-upstream", "--manifest", str(manifest), "--repo", "cat-foo", "--json"],
        capsys,
    )
    assert payload["status"] == "report"
    assert _git(repo, "rev-parse", "HEAD") == head


def test_mark_obsolete_dry_run_no_write(tmp_path: Path, capsys) -> None:
    repo = _make_repo(tmp_path, version=None)
    _track(repo, "refs/remotes/canonical/main")
    manifest = _write_manifest(
        tmp_path / "converge.toml",
        tmp_path / "deploy",
        [_entry(repo, status="obsolete-fork")],
    )

    payload = _json_ok(
        ["mark-obsolete", "--manifest", str(manifest), "--repo", "cat-foo", "--json"],
        capsys,
    )
    assert payload["status"] == "dry-run"
    assert not (repo / "OBSOLETE.md").exists()
    assert not (tmp_path / "converge.state.toml").exists()


def test_cleanup_dry_run_no_write(tmp_path: Path, capsys) -> None:
    repo = _make_repo(tmp_path, version=None)
    _track(repo, "refs/remotes/canonical/main")
    obsolete_root = tmp_path / "_obsolete"
    manifest = _write_manifest(
        tmp_path / "converge.toml",
        tmp_path / "deploy",
        [_entry(repo, status="obsolete-fork")],
        state={"cat-foo": {"obsolete": True}},
    )

    payload = _json_ok(
        ["cleanup", "--manifest", str(manifest), "--obsolete-root", str(obsolete_root), "--json"],
        capsys,
    )
    assert isinstance(payload, list)
    assert payload[0]["status"] == "dry-run"
    assert repo.is_dir()
    assert not obsolete_root.exists()


def test_hooks_install_dry_run_no_write(tmp_path: Path, capsys) -> None:
    repo = _make_repo(tmp_path, version=None)
    hooks_dir = tmp_path / "githooks"
    manifest = _write_manifest(
        tmp_path / "converge.toml", tmp_path / "deploy", [_entry(repo)]
    )

    payload = _json_ok(
        [
            "hooks",
            "install",
            "--manifest",
            str(manifest),
            "--hooks-dir",
            str(hooks_dir),
            "--json",
        ],
        capsys,
    )
    assert payload[0]["status"] == "dry-run"
    assert not hooks_dir.exists()
    configured = subprocess.run(
        ["git", "-C", str(repo), "config", "core.hooksPath"],
        capture_output=True,
        text=True,
    )
    assert configured.returncode != 0


# ---------------------------------------------------------------------------
# --yes behaviour and exit codes
# ---------------------------------------------------------------------------


def test_yes_on_external_target_is_skipped_exit_one(tmp_path: Path, capsys) -> None:
    repo = _make_repo(tmp_path, version=None)
    deploy = tmp_path / "deploy"
    deploy.mkdir()
    manifest = _write_manifest(
        tmp_path / "converge.toml",
        deploy,
        [_entry(repo, kind="external", managed=False)],
    )

    code = _run(
        [
            "install",
            "--manifest",
            str(manifest),
            "--repo",
            "cat-foo",
            "--deployment-root",
            str(deploy),
            "--yes",
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert code == 1
    assert payload[0]["status"] == "skipped"
    assert not (deploy / "cat_foo").exists()


def test_dirty_install_aborts_exit_three(tmp_path: Path, capsys) -> None:
    repo = _make_repo(tmp_path, version=None)
    deploy = tmp_path / "deploy"
    _install_from_head(repo, deploy / "cat_foo")
    manifest = _write_manifest(tmp_path / "converge.toml", deploy, [_entry(repo)])
    (repo / "main.py").write_text("print('changed')\n", encoding="utf-8")

    code = _run(
        [
            "install",
            "--manifest",
            str(manifest),
            "--repo",
            "cat-foo",
            "--deployment-root",
            str(deploy),
            "--yes",
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert code == 3
    assert payload["status"] == "error"
    assert "dirty" in payload["error"]


# ---------------------------------------------------------------------------
# check exit semantics
# ---------------------------------------------------------------------------


def _clean_plugin(tmp_path: Path, *, version: str | None, tag: bool, kind: str = "plugin"):
    repo = _make_repo(tmp_path, version=version, tag=tag)
    _track(repo, "refs/remotes/origin/main")
    deploy = tmp_path / "deploy"
    if kind == "plugin":
        _install_from_head(repo, deploy / "cat_foo")
    manifest = _write_manifest(
        tmp_path / "converge.toml", deploy, [_entry(repo, kind=kind)]
    )
    return repo, deploy, manifest


def test_check_version_not_tagged_does_not_block(tmp_path: Path, capsys) -> None:
    _, _, manifest = _clean_plugin(tmp_path, version="1.0.0", tag=False)
    assert _run(["check", "--manifest", str(manifest)]) == 0
    assert "version_not_tagged" in capsys.readouterr().out


def test_check_installed_content_mismatch_blocks(tmp_path: Path, capsys) -> None:
    _, deploy, manifest = _clean_plugin(tmp_path, version="1.0.0", tag=True)
    (deploy / "cat_foo" / "main.py").write_text("tampered\n", encoding="utf-8")
    assert _run(["check", "--manifest", str(manifest)]) == 1
    assert "installed_content_mismatch" in capsys.readouterr().out


def test_check_dirty_tool_does_not_block(tmp_path: Path, capsys) -> None:
    repo, _, manifest = _clean_plugin(
        tmp_path, version=None, tag=False, kind="tool"
    )
    (repo / "main.py").write_text("print('dirty tool')\n", encoding="utf-8")
    assert _run(["check", "--manifest", str(manifest)]) == 0
    assert "dirty" in capsys.readouterr().out
