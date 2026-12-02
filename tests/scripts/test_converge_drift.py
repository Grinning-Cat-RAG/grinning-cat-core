"""Unit tests for the read-only ``converge`` drift comparison logic.

Fixture repos/deployment trees live under pytest's ``tmp_path``; nothing here
touches the real fleet, the network, or the running container.
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

_CORE_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS = _CORE_ROOT / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from converge import drift, gitops  # noqa: E402
from converge.manifest import Manifest, Repo  # noqa: E402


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
    min_cat_version: str | None = None,
    tag: str | None = None,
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
        metadata: dict[str, object] = {"version": version}
        if min_cat_version is not None:
            metadata["min_cat_version"] = min_cat_version
        (repo / "plugin.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
    (repo / "main.py").write_text("print('hello')\n", encoding="utf-8")
    (repo / ".gitignore").write_text("*.pyc\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "initial")
    if tag is None and version is not None:
        tag = f"v{version}"
    if tag:
        _git(repo, "tag", tag)
    return repo


def _commit(repo: Path, name: str) -> None:
    (repo / name).write_text(name + "\n", encoding="utf-8")
    _git(repo, "add", name)
    _git(repo, "commit", "-m", f"add {name}")


def _set_remote_ref(repo: Path, remote: str, ref: str = "HEAD") -> None:
    sha = _git(repo, "rev-parse", ref).strip()
    _git(repo, "update-ref", f"refs/remotes/{remote}/{_git(repo, 'rev-parse', '--abbrev-ref', 'HEAD').strip()}", sha)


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


def _repo(repo_path: Path, **overrides) -> Repo:
    fields = dict(
        name="cat-foo",
        path=str(repo_path),
        installed_id="cat_foo",
        kind="plugin",
        status="canonical",
        canonical_url="https://github.com/example/cat-foo",
        default_branch="main",
        managed=True,
    )
    fields.update(overrides)
    return Repo(**fields)


def _checks(findings: list[drift.Finding]) -> set[str]:
    return {finding.check for finding in findings}


def _by_check(findings: list[drift.Finding], check: str) -> drift.Finding:
    matches = [finding for finding in findings if finding.check == check]
    assert len(matches) == 1, (check, findings)
    return matches[0]


def test_excludes_and_strict_push_contract() -> None:
    assert drift.EXCLUDES == frozenset(
        {
            "tests/",
            ".git/",
            ".venv/",
            "__pycache__/",
            ".omo/",
            ".opencode/",
            ".idea/",
            ".ruff_cache/",
            "node_modules/",
            "*.zip",
        }
    )
    assert drift.STRICT_PUSH_CHECKS == frozenset(
        {
            "dirty",
            "detached",
            "branch",
            "installed_content_mismatch",
            "installed_missing",
        }
    )


def test_clean_fixture_yields_no_findings(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    _set_remote_ref(repo, "origin")
    deploy = tmp_path / "deploy"
    _install_from_head(repo, deploy / "cat_foo")

    findings = drift.findings_for_repo(_repo(repo), str(deploy))
    assert findings == []


def test_dirty_tree_is_warning(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    _set_remote_ref(repo, "origin")
    deploy = tmp_path / "deploy"
    _install_from_head(repo, deploy / "cat_foo")
    (repo / "main.py").write_text("changed\n", encoding="utf-8")

    findings = drift.findings_for_repo(_repo(repo), str(deploy))
    assert _by_check(findings, "dirty").severity == "warning"


def test_detached_head_is_warning(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    head = _git(repo, "rev-parse", "HEAD").strip()
    _git(repo, "checkout", "--detach", head)
    deploy = tmp_path / "deploy"
    _install_from_head(repo, deploy / "cat_foo")

    findings = drift.findings_for_repo(_repo(repo), str(deploy))
    assert _by_check(findings, "detached").severity == "warning"


def test_unexpected_branch_is_warning_feat_is_allowed(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    _git(repo, "checkout", "-b", "weird-branch")
    deploy = tmp_path / "deploy"
    _install_from_head(repo, deploy / "cat_foo")

    findings = drift.findings_for_repo(_repo(repo), str(deploy))
    assert _by_check(findings, "branch").severity == "warning"

    _git(repo, "checkout", "-b", "feat/something")
    findings = drift.findings_for_repo(_repo(repo), str(deploy))
    assert "branch" not in _checks(findings)


def test_unpushed_commits_are_warning(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    _set_remote_ref(repo, "origin")
    _commit(repo, "extra.py")
    deploy = tmp_path / "deploy"
    _install_from_head(repo, deploy / "cat_foo")

    findings = drift.findings_for_repo(_repo(repo), str(deploy))
    finding = _by_check(findings, "unpushed")
    assert finding.severity == "warning"
    assert "1" in finding.detail


def test_missing_upstream_is_info(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    deploy = tmp_path / "deploy"
    _install_from_head(repo, deploy / "cat_foo")

    findings = drift.findings_for_repo(_repo(repo), str(deploy))
    finding = _by_check(findings, "unpushed")
    assert finding.severity == "info"
    assert "upstream" in finding.detail


def test_installed_missing_is_error(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    _set_remote_ref(repo, "origin")
    deploy = tmp_path / "deploy"
    _install_from_head(repo, deploy / "cat_foo")
    (deploy / "cat_foo" / "main.py").unlink()

    findings = drift.findings_for_repo(_repo(repo), str(deploy))
    finding = _by_check(findings, "installed_missing")
    assert finding.severity == "error"
    assert "main.py" in finding.detail


def test_installed_content_mismatch_is_error(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    _set_remote_ref(repo, "origin")
    deploy = tmp_path / "deploy"
    _install_from_head(repo, deploy / "cat_foo")
    (deploy / "cat_foo" / "main.py").write_text("tampered\n", encoding="utf-8")

    findings = drift.findings_for_repo(_repo(repo), str(deploy))
    finding = _by_check(findings, "installed_content_mismatch")
    assert finding.severity == "error"
    assert "main.py" in finding.detail


def test_runtime_mutated_files_are_ignored_by_drift(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    for name in ("pyproject.toml", "uv.lock", ".requirements_hash"):
        (repo / name).write_text(f"source-{name}\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "add runtime-mutated files")
    _set_remote_ref(repo, "origin")
    deploy = tmp_path / "deploy"
    _install_from_head(repo, deploy / "cat_foo")
    for name in ("pyproject.toml", "uv.lock", ".requirements_hash"):
        (deploy / "cat_foo" / name).write_text(
            f"loader-rewrote-{name}\n", encoding="utf-8"
        )

    findings = drift.findings_for_repo(_repo(repo), str(deploy))
    assert findings == []


def test_real_source_difference_still_flags_mismatch(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    for name in ("pyproject.toml", "uv.lock", ".requirements_hash"):
        (repo / name).write_text(f"source-{name}\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "add runtime-mutated files")
    _set_remote_ref(repo, "origin")
    deploy = tmp_path / "deploy"
    _install_from_head(repo, deploy / "cat_foo")
    for name in ("pyproject.toml", "uv.lock", ".requirements_hash"):
        (deploy / "cat_foo" / name).write_text(
            f"loader-rewrote-{name}\n", encoding="utf-8"
        )
    (deploy / "cat_foo" / "main.py").write_text("tampered\n", encoding="utf-8")

    findings = drift.findings_for_repo(_repo(repo), str(deploy))
    finding = _by_check(findings, "installed_content_mismatch")
    assert "main.py" in finding.detail
    assert "pyproject.toml" not in finding.detail


def test_installed_extra_is_info_not_drift(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    _set_remote_ref(repo, "origin")
    deploy = tmp_path / "deploy"
    _install_from_head(repo, deploy / "cat_foo")
    (deploy / "cat_foo" / "local.tmp").write_text("extra\n", encoding="utf-8")

    findings = drift.findings_for_repo(_repo(repo), str(deploy))
    finding = _by_check(findings, "installed_extra")
    assert finding.severity == "info"
    assert "local.tmp" in finding.detail


def test_excluded_junk_is_not_reported_as_extra(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    _set_remote_ref(repo, "origin")
    deploy = tmp_path / "deploy"
    _install_from_head(repo, deploy / "cat_foo")
    for relative in (
        ".venv/lib/x.py",
        "__pycache__/x.pyc",
        ".omo/notes.md",
        ".opencode/x.json",
        ".idea/workspace.xml",
        ".ruff_cache/x",
        "node_modules/pkg/index.js",
        "bundle.zip",
    ):
        target = deploy / "cat_foo" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("junk\n", encoding="utf-8")

    findings = drift.findings_for_repo(_repo(repo), str(deploy))
    assert "installed_extra" not in _checks(findings)


def test_installed_has_git_is_error(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    _set_remote_ref(repo, "origin")
    deploy = tmp_path / "deploy"
    _install_from_head(repo, deploy / "cat_foo")
    (deploy / "cat_foo" / ".git").mkdir()
    (deploy / "cat_foo" / ".git" / "HEAD").write_text("ref: refs/heads/main\n")

    findings = drift.findings_for_repo(_repo(repo), str(deploy))
    assert _by_check(findings, "installed_has_git").severity == "error"


def test_installed_has_tests_is_error(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    _set_remote_ref(repo, "origin")
    deploy = tmp_path / "deploy"
    _install_from_head(repo, deploy / "cat_foo")
    (deploy / "cat_foo" / "tests").mkdir()
    (deploy / "cat_foo" / "tests" / "test_x.py").write_text("")

    findings = drift.findings_for_repo(_repo(repo), str(deploy))
    assert _by_check(findings, "installed_has_tests").severity == "error"


def test_version_not_tagged_is_warning(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path, version="9.9.9", tag="")
    _set_remote_ref(repo, "origin")
    deploy = tmp_path / "deploy"
    _install_from_head(repo, deploy / "cat_foo")

    findings = drift.findings_for_repo(_repo(repo), str(deploy))
    finding = _by_check(findings, "version_not_tagged")
    assert finding.severity == "warning"
    assert "9.9.9" in finding.detail


def test_min_cat_version_greater_than_core_is_error(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path, min_cat_version="99.0.0")
    _set_remote_ref(repo, "origin")
    deploy = tmp_path / "deploy"
    _install_from_head(repo, deploy / "cat_foo")

    findings = drift.findings_for_repo(
        _repo(repo), str(deploy), core_version="1.0.0"
    )
    finding = _by_check(findings, "min_cat_version")
    assert finding.severity == "error"
    assert "99.0.0" in finding.detail


def test_min_cat_version_satisfied_is_clean(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path, min_cat_version="1.0.0")
    _set_remote_ref(repo, "origin")
    deploy = tmp_path / "deploy"
    _install_from_head(repo, deploy / "cat_foo")

    findings = drift.findings_for_repo(
        _repo(repo), str(deploy), core_version="1.0.0"
    )
    assert "min_cat_version" not in _checks(findings)


def test_obsolete_fork_unupstreamed_is_warning(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path, version=None)
    base = _git(repo, "rev-parse", "HEAD").strip()
    _git(repo, "update-ref", "refs/remotes/canonical/main", base)
    _commit(repo, "upstream_me.py")

    findings = drift.findings_for_repo(
        _repo(repo, status="obsolete-fork", installed_id=""), str(tmp_path / "deploy")
    )
    finding = _by_check(findings, "obsolete_fork_unupstreamed")
    assert finding.severity == "warning"
    assert "1" in finding.detail


def test_obsolete_fork_without_canonical_ref_is_info(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path, version=None)

    findings = drift.findings_for_repo(
        _repo(repo, status="obsolete-fork", installed_id=""), str(tmp_path / "deploy")
    )
    finding = _by_check(findings, "obsolete_fork_unupstreamed")
    assert finding.severity == "info"


def test_manifest_reports_unmanaged_installed_dirs(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    _set_remote_ref(repo, "origin")
    deploy = tmp_path / "deploy"
    _install_from_head(repo, deploy / "cat_foo")
    (deploy / "stray_plugin").mkdir()
    (deploy / "stray_plugin" / "plugin.json").write_text("{}")

    manifest = Manifest(
        path=str(tmp_path / "converge.toml"),
        deployment_root=str(deploy),
        repos=[_repo(repo)],
    )
    findings = drift.findings_for_manifest(manifest)
    unmanaged = [f for f in findings if f.check == "unmanaged_installed"]
    assert [f.detail.split()[0] for f in unmanaged] == ["stray_plugin"]
    assert unmanaged[0].severity == "info"


def test_manifest_skips_moved_repo(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    deploy = tmp_path / "deploy"
    _install_from_head(repo, deploy / "cat_foo")
    moved = _repo(repo, moved_to=str(tmp_path / "_obsolete" / "cat-foo"))

    manifest = Manifest(
        path=str(tmp_path / "converge.toml"),
        deployment_root=str(deploy),
        repos=[moved],
    )
    assert drift.findings_for_manifest(manifest) == []


def test_manifest_skips_protected_repo(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    deploy = tmp_path / "deploy"
    _install_from_head(repo, deploy / "cat_foo")
    protected = _repo(repo, protected=True, kind="third-party")

    manifest = Manifest(
        path=str(tmp_path / "converge.toml"),
        deployment_root=str(deploy),
        repos=[protected],
    )
    assert drift.findings_for_manifest(manifest) == []
