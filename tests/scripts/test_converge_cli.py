"""Unit + subprocess tests for the ``converge status``/``check`` CLI.

Fixture repos and deployment trees live under pytest's ``tmp_path``; nothing
here touches the real fleet, the network, or the running container.
"""

from __future__ import annotations

import io
import json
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

from converge import cli, converge, gitops  # noqa: E402
from converge.manifest import Repo  # noqa: E402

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
    (repo / ".gitignore").write_text("*.pyc\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "initial")
    if version is not None:
        _git(repo, "tag", f"v{version}")
    return repo


def _commit(repo: Path, name: str) -> None:
    (repo / name).write_text(name + "\n", encoding="utf-8")
    _git(repo, "add", name)
    _git(repo, "commit", "-m", f"add {name}")


def _set_remote_ref(repo: Path, remote: str = "origin") -> None:
    sha = _git(repo, "rev-parse", "HEAD").strip()
    branch = _git(repo, "rev-parse", "--abbrev-ref", "HEAD").strip()
    _git(repo, "update-ref", f"refs/remotes/{remote}/{branch}", sha)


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


def _repo_entry(
    path: Path,
    *,
    name: str = "cat-foo",
    installed_id: str = "cat_foo",
    kind: str = "plugin",
    status: str = "canonical",
    managed: bool = True,
    protected: bool = False,
    canonical_url: str = "https://github.com/example/cat-foo",
    default_branch: str = "main",
) -> dict:
    return {
        "name": name,
        "path": str(path),
        "installed_id": installed_id,
        "kind": kind,
        "status": status,
        "origin_url": "https://github.com/example/cat-foo",
        "canonical_url": canonical_url,
        "upstream_url": "",
        "default_branch": default_branch,
        "managed": managed,
        "protected": protected,
    }


def _toml_value(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return json.dumps(str(value))


def _write_manifest(path: Path, deployment_root: Path, entries: list[dict]) -> Path:
    lines = [
        "version = 1",
        f"deployment_root = {_toml_value(deployment_root)}",
        "",
    ]
    for entry in entries:
        lines.append("[[repos]]")
        for key, value in entry.items():
            lines.append(f"{key} = {_toml_value(value)}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _clean_fixture(tmp_path: Path, *, version: str | None = "1.0.0"):
    repo = _make_repo(tmp_path, version=version)
    _set_remote_ref(repo)
    deploy = tmp_path / "deploy"
    _install_from_head(repo, deploy / "cat_foo")
    manifest = _write_manifest(
        tmp_path / "converge.toml", deploy, [_repo_entry(repo)]
    )
    return repo, deploy, manifest


def _run(argv: list[str]) -> int:
    return converge.main(argv)


def test_clean_check_exits_zero(tmp_path: Path, capsys) -> None:
    _, _, manifest = _clean_fixture(tmp_path)
    assert _run(["check", "--manifest", str(manifest)]) == 0
    out = capsys.readouterr().out
    assert "summary: ok" in out


def test_drift_check_exits_one(tmp_path: Path, capsys) -> None:
    _, deploy, manifest = _clean_fixture(tmp_path)
    (deploy / "cat_foo" / "main.py").write_text("tampered\n", encoding="utf-8")
    assert _run(["check", "--manifest", str(manifest)]) == 1
    out = capsys.readouterr().out
    assert "error installed_content_mismatch cat-foo:" in out


def test_info_only_exits_zero(tmp_path: Path, capsys) -> None:
    _, deploy, manifest = _clean_fixture(tmp_path)
    (deploy / "cat_foo" / "local.tmp").write_text("extra\n", encoding="utf-8")
    assert _run(["check", "--manifest", str(manifest)]) == 0
    out = capsys.readouterr().out
    assert "info installed_extra cat-foo:" in out
    assert "summary: ok" in out


def test_strict_push_excludes_unpushed(tmp_path: Path, capsys) -> None:
    repo = _make_repo(tmp_path, version=None)
    _set_remote_ref(repo)
    _commit(repo, "extra.py")
    deploy = tmp_path / "deploy"
    _install_from_head(repo, deploy / "cat_foo")
    manifest = _write_manifest(
        tmp_path / "converge.toml", deploy, [_repo_entry(repo)]
    )

    assert _run(["check", "--manifest", str(manifest)]) == 1
    assert "unpushed" in capsys.readouterr().out

    assert _run(["check", "--manifest", str(manifest), "--strict-push"]) == 0
    assert "unpushed" not in capsys.readouterr().out


def test_strict_push_tolerates_missing_version_tag(tmp_path: Path, capsys) -> None:
    repo = _make_repo(tmp_path, version=None)
    (repo / "plugin.json").write_text(
        json.dumps({"version": "1.0.0"}) + "\n", encoding="utf-8"
    )
    _git(repo, "add", "plugin.json")
    _git(repo, "commit", "-m", "add version")
    _set_remote_ref(repo)
    deploy = tmp_path / "deploy"
    _install_from_head(repo, deploy / "cat_foo")
    manifest = _write_manifest(
        tmp_path / "converge.toml", deploy, [_repo_entry(repo)]
    )

    assert _run(["check", "--manifest", str(manifest), "--strict-push"]) == 0
    assert "version_not_tagged" not in capsys.readouterr().out

    # Release hygiene is reported but never blocks a managed plugin either.
    assert _run(["check", "--manifest", str(manifest)]) == 0
    assert "version_not_tagged" in capsys.readouterr().out


def test_json_payloads_are_parseable(tmp_path: Path, capsys) -> None:
    _, deploy, manifest = _clean_fixture(tmp_path)

    assert _run(["status", "--manifest", str(manifest), "--json"]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["summary"] == {
        "ok": True,
        "errors": 0,
        "warnings": 0,
        "info": 0,
    }
    assert len(status["repos"]) == 1
    assert status["repos"][0]["name"] == "cat-foo"
    assert status["repos"][0]["managed"] is True
    assert status["repos"][0]["findings"] == []
    assert "remote_url" in status

    (deploy / "cat_foo" / "main.py").write_text("tampered\n", encoding="utf-8")
    assert _run(["check", "--manifest", str(manifest), "--json"]) == 1
    check = json.loads(capsys.readouterr().out)
    assert check["ok"] is False
    assert check["findings"][0]["check"] == "installed_content_mismatch"


def test_remote_url_is_echoed_but_not_used(tmp_path: Path, capsys) -> None:
    _, _, manifest = _clean_fixture(tmp_path)
    assert (
        _run(
            [
                "check",
                "--manifest",
                str(manifest),
                "--json",
                "--remote-url",
                "git@github.com:example/cat-foo.git",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["remote_url"] == "git@github.com:example/cat-foo.git"


def test_filters_match_name_id_and_normalized(tmp_path: Path, capsys) -> None:
    repo = _make_repo(tmp_path, name="cat-graphrag")
    _set_remote_ref(repo)
    deploy = tmp_path / "deploy"
    _install_from_head(repo, deploy / "cat_graphrag")
    entry = _repo_entry(
        repo, name="cat-graphrag", installed_id="cat_graphrag"
    )
    other = _make_repo(tmp_path, name="cat-other")
    _set_remote_ref(other)
    _install_from_head(other, deploy / "cat_other")
    other_entry = _repo_entry(other, name="cat-other", installed_id="cat_other")
    manifest = _write_manifest(
        tmp_path / "converge.toml", deploy, [entry, other_entry]
    )

    for needle_args in (
        ["--repo", "cat-graphrag"],
        ["--plugin", "cat_graphrag"],
        ["--plugin", "cat-graphrag"],
        ["--repo", "cat_graphrag"],
    ):
        assert _run(["status", "--manifest", str(manifest), "--json", *needle_args]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert [r["name"] for r in payload["repos"]] == ["cat-graphrag"], needle_args


def test_unknown_filter_exits_two(tmp_path: Path, capsys) -> None:
    _, _, manifest = _clean_fixture(tmp_path)
    assert _run(["check", "--manifest", str(manifest), "--plugin", "does-not-exist"]) == 2
    captured = capsys.readouterr()
    assert "matches no manifest entry" in captured.err
    assert "Traceback" not in captured.err


def test_external_repo_listed_without_findings(tmp_path: Path, capsys) -> None:
    _, deploy, manifest_path = _clean_fixture(tmp_path)
    external_dir = deploy / "example_consumer_skills_plugin"
    external_dir.mkdir()
    (external_dir / "plugin.json").write_text("{}\n", encoding="utf-8")

    repo_entry = _repo_entry(
        tmp_path / "src" / "cat-foo",
        name="cat-foo",
    )
    external_entry = _repo_entry(
        external_dir,
        name="example_consumer_skills_plugin",
        installed_id="example_consumer_skills_plugin",
        kind="external",
        status="third-party",
        managed=False,
        protected=True,
        canonical_url="",
        default_branch="",
    )
    _write_manifest(manifest_path, deploy, [repo_entry, external_entry])

    assert _run(["status", "--manifest", str(manifest_path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    by_name = {entry["name"]: entry for entry in payload["repos"]}
    assert by_name["example_consumer_skills_plugin"]["findings"] == []
    assert by_name["example_consumer_skills_plugin"]["kind"] == "external"

    assert _run(["check", "--manifest", str(manifest_path)]) == 0


def test_status_human_table_columns(tmp_path: Path, capsys) -> None:
    _, deploy, manifest = _clean_fixture(tmp_path)
    assert _run(["status", "--manifest", str(manifest)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split() == ["NAME", "KIND", "STATUS", "MANAGED", "WORST", "N"]
    assert lines[1].split() == ["cat-foo", "plugin", "canonical", "yes", "-", "0"]
    assert lines[-1].startswith("summary: ok ")

    (deploy / "cat_foo" / "main.py").write_text("tampered\n", encoding="utf-8")
    assert _run(["status", "--manifest", str(manifest)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[1].split() == ["cat-foo", "plugin", "canonical", "yes", "error", "1"]
    assert lines[-1].startswith("summary: drift ")


def test_select_repos_rejects_unknown() -> None:
    repo = Repo(
        name="cat-foo",
        path="/nonexistent/cat-foo",
        installed_id="cat_foo",
        kind="plugin",
        status="canonical",
        canonical_url="https://example/cat-foo",
        default_branch="main",
    )
    from converge.manifest import Manifest

    manifest = Manifest(path="/tmp/converge.toml", repos=[repo])
    assert cli.select_repos(manifest, plugin="cat-foo") == [repo]
    with pytest.raises(cli.FilterError):
        cli.select_repos(manifest, repo="nope")


def test_subprocess_status_json_and_check_exit(tmp_path: Path) -> None:
    _, deploy, manifest = _clean_fixture(tmp_path)

    status = subprocess.run(
        [sys.executable, str(CONVERGE_PY), "status", "--json", "--manifest", str(manifest)],
        capture_output=True,
        text=True,
        env={**os.environ},
    )
    assert status.returncode == 0, status.stderr
    payload = json.loads(status.stdout)
    assert payload["summary"]["ok"] is True
    assert payload["repos"][0]["name"] == "cat-foo"

    (deploy / "cat_foo" / "main.py").unlink()
    check = subprocess.run(
        [sys.executable, str(CONVERGE_PY), "check", "--manifest", str(manifest)],
        capture_output=True,
        text=True,
        env={**os.environ},
    )
    assert check.returncode == 1, check.stderr
    assert "installed_missing" in check.stdout
