"""End-to-end tests for the shared ``converge`` pre-push hook and installer.

Every fixture repo, deployment tree, hook directory and bare remote lives under
pytest's ``tmp_path``.  No real fleet, remote, network or container is touched.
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

from converge import hooks  # noqa: E402
from converge.install import install as install_copy  # noqa: E402
from converge.manifest import Manifest, Repo  # noqa: E402

CONVERGE_PY = _SCRIPTS / "converge" / "converge.py"


def _run(repo: Path, *args: str, env: dict | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        env=env,
    )


def _git(repo: Path, *args: str, env: dict | None = None) -> str:
    result = _run(repo, *args, env=env)
    assert result.returncode == 0, result.stderr
    return result.stdout


def _make_repo(tmp_path: Path, *, name: str = "cat-foo", version: str = "1.0.0") -> Path:
    repo = tmp_path / "src" / name
    repo.mkdir(parents=True)
    subprocess.run(
        ["git", "init", "-b", "main", str(repo)],
        check=True,
        capture_output=True,
        text=True,
    )
    _git(repo, "config", "user.email", "converge@example.com")
    _git(repo, "config", "user.name", "Converge Test")
    (repo / "plugin.json").write_text(
        json.dumps({"version": version}) + "\n", encoding="utf-8"
    )
    (repo / "main.py").write_text("VALUE = 1\n", encoding="utf-8")
    (repo / ".gitignore").write_text("*.pyc\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "initial")
    _git(repo, "tag", f"v{version}")
    return repo


def _commit(repo: Path, name: str = "extra.py") -> None:
    (repo / name).write_text("x\n", encoding="utf-8")
    _git(repo, "add", name)
    _git(repo, "commit", "-m", f"add {name}")


def _bare(tmp_path: Path, name: str = "canonical.git") -> Path:
    bare = tmp_path / name
    subprocess.run(
        ["git", "init", "--bare", str(bare)],
        check=True,
        capture_output=True,
        text=True,
    )
    return bare


def _manifest(tmp_path: Path, repo: Path, deploy: Path, bare: Path) -> Manifest:
    entry = Repo(
        name="cat-foo",
        path=str(repo),
        installed_id="cat_foo",
        kind="plugin",
        status="canonical",
        canonical_url=str(bare),
        default_branch="main",
        managed=True,
    )
    manifest = Manifest(
        path=str(tmp_path / "converge.toml"),
        deployment_root=str(deploy),
        repos=[entry],
    )
    lines = [
        "version = 1",
        f'deployment_root = "{deploy}"',
        "",
        "[[repos]]",
        'name = "cat-foo"',
        f'path = "{repo}"',
        'installed_id = "cat_foo"',
        'kind = "plugin"',
        'status = "canonical"',
        f'canonical_url = "{bare}"',
        'default_branch = "main"',
        "managed = true",
        "",
    ]
    Path(manifest.path).write_text("\n".join(lines), encoding="utf-8")
    return manifest


def _hook_env(manifest: Manifest) -> dict:
    return {
        **os.environ,
        "CONVERGE_PYTHON": sys.executable,
        "CONVERGE_CLI": str(CONVERGE_PY),
        "CONVERGE_MANIFEST": str(manifest.path),
    }


def _push(repo: Path, remote: str, *, env: dict | None = None, extra: tuple[str, ...] = ()):
    return _run(repo, "push", *extra, remote, "main", env=env)


@pytest.fixture
def fleet(tmp_path: Path):
    repo = _make_repo(tmp_path)
    bare = _bare(tmp_path)
    _git(repo, "remote", "add", "canonical", str(bare))
    deploy = tmp_path / "deploy"
    deploy.mkdir()
    manifest = _manifest(tmp_path, repo, deploy, bare)
    install_copy(
        "cat-foo",
        str(deploy),
        manifest=manifest,
        dry_run=False,
        yes=True,
        uid=os.getuid(),
        gid=os.getgid(),
        backup_root=str(tmp_path / "backups"),
    )
    hooks_dir = tmp_path / "githooks"
    results = hooks.install(
        manifest=manifest, dry_run=False, yes=True, hooks_dir=str(hooks_dir)
    )
    assert results[0]["status"] == "installed", results[0]
    return repo, bare, deploy, manifest, hooks_dir


def test_install_sets_core_hooks_path(fleet) -> None:
    repo, _bare_remote, _deploy, _manifest_obj, hooks_dir = fleet
    assert _git(repo, "config", "--get", "core.hooksPath").strip() == str(hooks_dir)
    assert (hooks_dir / "pre-push").is_file()
    assert os.access(hooks_dir / "pre-push", os.X_OK)


def test_install_is_dry_run_by_default(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    deploy = tmp_path / "deploy"
    manifest = _manifest(tmp_path, repo, deploy, _bare(tmp_path))
    hooks_dir = tmp_path / "githooks"
    results = hooks.install(manifest=manifest, hooks_dir=str(hooks_dir))
    assert results[0]["status"] == "dry-run"
    assert not hooks_dir.exists()
    assert _run(repo, "config", "--get", "core.hooksPath").returncode != 0


def test_push_succeeds_when_installed_matches_head(fleet) -> None:
    repo, bare, _deploy, manifest, _hooks_dir = fleet
    result = _push(repo, "canonical", env=_hook_env(manifest))
    assert result.returncode == 0, result.stderr
    ahead = _git(repo, "ls-remote", "canonical", "refs/heads/main").split()[0]
    assert ahead == _git(repo, "rev-parse", "HEAD").strip()


def test_modified_deployed_file_blocks_push(fleet) -> None:
    repo, bare, deploy, manifest, _hooks_dir = fleet
    (deploy / "cat_foo" / "main.py").write_text("tampered\n", encoding="utf-8")
    _commit(repo)

    result = _push(repo, "canonical", env=_hook_env(manifest))

    assert result.returncode != 0
    assert "installed_content_mismatch" in result.stderr
    assert "converge install cat-foo --yes" in result.stderr
    assert "git push --no-verify" in result.stderr
    assert _run(repo, "ls-remote", "canonical", "refs/heads/main").returncode == 0
    # The commit never reached the canonical remote.
    remote_sha = _git(repo, "ls-remote", "canonical", "refs/heads/main").strip()
    assert remote_sha == ""


def test_no_verify_bypasses_the_hook(fleet) -> None:
    repo, bare, deploy, manifest, _hooks_dir = fleet
    (deploy / "cat_foo" / "main.py").write_text("tampered\n", encoding="utf-8")
    _commit(repo)

    result = _push(repo, "canonical", env=_hook_env(manifest), extra=("--no-verify",))

    assert result.returncode == 0, result.stderr
    assert _git(repo, "ls-remote", "canonical", "refs/heads/main").strip()


def test_converge_skip_bypasses_the_hook(fleet) -> None:
    repo, bare, deploy, manifest, _hooks_dir = fleet
    (deploy / "cat_foo" / "main.py").write_text("tampered\n", encoding="utf-8")
    _commit(repo)

    env = {**_hook_env(manifest), "CONVERGE_SKIP": "1"}
    result = _push(repo, "canonical", env=env)

    assert result.returncode == 0, result.stderr
    assert _git(repo, "ls-remote", "canonical", "refs/heads/main").strip()


def test_preexisting_pre_push_still_runs(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    marker = tmp_path / "user-hook-ran"
    user_hook = repo / ".git" / "hooks" / "pre-push"
    user_hook.write_text(
        "#!/bin/sh\n" f'touch "{marker}"\n' "exit 0\n", encoding="utf-8"
    )
    user_hook.chmod(0o755)
    bare = _bare(tmp_path)
    _git(repo, "remote", "add", "canonical", str(bare))
    deploy = tmp_path / "deploy"
    deploy.mkdir()
    manifest = _manifest(tmp_path, repo, deploy, bare)
    install_copy(
        "cat-foo",
        str(deploy),
        manifest=manifest,
        dry_run=False,
        yes=True,
        uid=os.getuid(),
        gid=os.getgid(),
        backup_root=str(tmp_path / "backups"),
    )
    hooks_dir = tmp_path / "githooks"
    hooks.install(manifest=manifest, dry_run=False, yes=True, hooks_dir=str(hooks_dir))
    assert (hooks_dir / "pre-push.local").is_file()

    result = _push(repo, "canonical", env=_hook_env(manifest))

    assert result.returncode == 0, result.stderr
    assert marker.is_file()


def test_uninstall_restores_prior_hooks_path_and_removes_local_copies(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    bare = _bare(tmp_path)
    _git(repo, "remote", "add", "canonical", str(bare))
    prior = str(tmp_path / "prior-hooks")
    _git(repo, "config", "core.hooksPath", prior)
    user_hook = repo / ".git" / "hooks" / "commit-msg"
    user_hook.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    user_hook.chmod(0o755)
    deploy = tmp_path / "deploy"
    manifest = _manifest(tmp_path, repo, deploy, bare)
    hooks_dir = tmp_path / "githooks"

    hooks.install(manifest=manifest, dry_run=False, yes=True, hooks_dir=str(hooks_dir))
    assert _git(repo, "config", "--get", "core.hooksPath").strip() == str(hooks_dir)
    assert (hooks_dir / "commit-msg.local").is_file()

    results = hooks.uninstall(
        manifest=manifest, dry_run=False, yes=True, hooks_dir=str(hooks_dir)
    )

    assert results[0]["status"] == "uninstalled", results[0]
    assert _git(repo, "config", "--get", "core.hooksPath").strip() == prior
    assert _run(repo, "config", "--get", hooks.PREVIOUS_KEY).returncode != 0
    assert not (hooks_dir / "commit-msg.local").exists()


def test_uninstall_default_is_dry_run(fleet) -> None:
    repo, _bare_remote, _deploy, manifest, hooks_dir = fleet
    before = _git(repo, "config", "--get", "core.hooksPath").strip()
    results = hooks.uninstall(manifest=manifest, hooks_dir=str(hooks_dir))
    assert results[0]["status"] == "dry-run"
    assert _git(repo, "config", "--get", "core.hooksPath").strip() == before


def test_push_to_non_canonical_remote_is_skipped(fleet, tmp_path: Path) -> None:
    repo, _bare_remote, deploy, manifest, _hooks_dir = fleet
    other = _bare(tmp_path, "other.git")
    _git(repo, "remote", "add", "other", str(other))
    (deploy / "cat_foo" / "main.py").write_text("tampered\n", encoding="utf-8")
    _commit(repo)

    result = _push(repo, "other", env=_hook_env(manifest))

    assert result.returncode == 0, result.stderr
    assert _git(repo, "ls-remote", "other", "refs/heads/main").strip()
