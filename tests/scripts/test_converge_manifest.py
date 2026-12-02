"""Unit tests for the ``converge`` manifest loader/validator.

These are plain pytest modules (the tool lives in ``scripts/``, not inside a
plugin folder, so the plugin import-safety rules do not apply).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

_CORE_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS = _CORE_ROOT / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from converge.manifest import ManifestError, load, validate  # noqa: E402


def _valid_manifest(tmp_path: Path, *, installed_id: str = "cat_foo") -> str:
    repo_path = tmp_path / "src" / "cat-foo"
    repo_path.mkdir(parents=True)
    deploy = tmp_path / "deploy"
    (deploy / installed_id).mkdir(parents=True)
    return f"""\
version = 1
deployment_root = "{deploy}"

[[repos]]
name = "cat-foo"
path = "{repo_path}"
installed_id = "{installed_id}"
kind = "plugin"
status = "canonical"
canonical_url = "https://github.com/example/cat-foo"
default_branch = "main"
managed = true
"""


def _write(tmp_path: Path, manifest_text: str, state_text: str | None = None) -> tuple[str, str]:
    manifest_path = tmp_path / "converge.toml"
    manifest_path.write_text(manifest_text, encoding="utf-8")
    state_path = tmp_path / "converge.state.toml"
    if state_text is not None:
        state_path.write_text(state_text, encoding="utf-8")
    return str(manifest_path), str(state_path)


def test_load_merges_state_and_exposes_helpers(tmp_path: Path) -> None:
    manifest_path, state_path = _write(
        tmp_path,
        _valid_manifest(tmp_path),
        """\
[state]

[state."cat-foo"]
obsolete = true
moved_to = "/root/git/_obsolete/cat-foo"
""",
    )

    manifest = load(manifest_path, state_path)

    assert manifest.version == 1
    assert len(manifest.repos) == 1
    repo = manifest.by_name("cat-foo")
    assert repo is not None
    assert repo.kind == "plugin"
    assert repo.managed is True
    assert repo.obsolete is True
    assert repo.is_skipped() is True
    assert repo.effective_path() == "/root/git/_obsolete/cat-foo"
    assert manifest.managed_plugins() == [repo]


def test_by_name_unknown_returns_none(tmp_path: Path) -> None:
    manifest_path, state_path = _write(tmp_path, _valid_manifest(tmp_path))
    manifest = load(manifest_path, state_path)
    assert manifest.by_name("does-not-exist") is None


def test_load_rejects_malformed_toml(tmp_path: Path) -> None:
    manifest_path, state_path = _write(tmp_path, "this is not = valid [ toml\n")
    with pytest.raises(ManifestError) as excinfo:
        load(manifest_path, state_path)
    assert "invalid TOML" in str(excinfo.value)


def test_load_rejects_duplicate_installed_id(tmp_path: Path) -> None:
    repo_a = tmp_path / "src" / "a"
    repo_b = tmp_path / "src" / "b"
    repo_a.mkdir(parents=True)
    repo_b.mkdir(parents=True)
    text = f"""\
version = 1

[[repos]]
name = "a"
path = "{repo_a}"
installed_id = "dup_id"
kind = "plugin"
status = "canonical"
canonical_url = "https://github.com/example/a"
default_branch = "main"
managed = true

[[repos]]
name = "b"
path = "{repo_b}"
installed_id = "dup_id"
kind = "plugin"
status = "canonical"
canonical_url = "https://github.com/example/b"
default_branch = "main"
managed = true
"""
    manifest_path, state_path = _write(tmp_path, text)
    with pytest.raises(ManifestError) as excinfo:
        load(manifest_path, state_path)
    message = str(excinfo.value)
    assert "installed_id" in message
    assert "dup_id" in message


def test_load_allows_repeated_empty_installed_id(tmp_path: Path) -> None:
    repo_a = tmp_path / "src" / "a"
    repo_b = tmp_path / "src" / "b"
    repo_a.mkdir(parents=True)
    repo_b.mkdir(parents=True)
    text = f"""\
version = 1

[[repos]]
name = "a"
path = "{repo_a}"
installed_id = ""
kind = "tool"
status = "canonical"
canonical_url = "https://github.com/example/a"
default_branch = "main"

[[repos]]
name = "b"
path = "{repo_b}"
installed_id = ""
kind = "tool"
status = "canonical"
canonical_url = "https://github.com/example/b"
default_branch = "main"
"""
    manifest_path, state_path = _write(tmp_path, text)
    manifest = load(manifest_path, state_path)
    assert len(manifest.repos) == 2


@pytest.mark.parametrize(
    "missing",
    ["path", "installed_id", "kind", "status", "canonical_url", "default_branch"],
)
def test_load_rejects_missing_required_field(tmp_path: Path, missing: str) -> None:
    lines = {
        "name": '"cat-foo"',
        "path": f'"{tmp_path}"',
        "installed_id": '"cat_foo"',
        "kind": '"plugin"',
        "status": '"canonical"',
        "canonical_url": '"https://github.com/example/cat-foo"',
        "default_branch": '"main"',
    }
    lines.pop(missing)
    body = "\n".join(f"{key} = {value}" for key, value in lines.items())
    text = f"version = 1\n\n[[repos]]\n{body}\n"
    manifest_path, state_path = _write(tmp_path, text)
    with pytest.raises(ManifestError) as excinfo:
        load(manifest_path, state_path)
    assert missing in str(excinfo.value)


def test_validate_skips_moved_repo_but_flags_vanished_path(tmp_path: Path) -> None:
    repo_path = tmp_path / "src" / "gone"
    text = f"""\
version = 1

[[repos]]
name = "cat-gone"
path = "{repo_path}"
installed_id = ""
kind = "tool"
status = "canonical"
canonical_url = "https://github.com/example/cat-gone"
default_branch = "main"
"""
    manifest_path, state_path = _write(tmp_path, text)

    manifest = load(manifest_path, state_path)
    errors = validate(manifest)
    assert any("does not exist" in error for error in errors)

    state_path_moved = tmp_path / "moved.state.toml"
    state_path_moved.write_text(
        f'[state]\n[state."cat-gone"]\nmoved_to = "{tmp_path / "_obsolete" / "cat-gone"}"\n',
        encoding="utf-8",
    )
    moved = load(manifest_path, str(state_path_moved))
    assert moved.by_name("cat-gone").is_skipped() is True
    assert validate(moved) == []


def test_validate_rejects_invalid_kind_and_status(tmp_path: Path) -> None:
    text = _valid_manifest(tmp_path).replace('kind = "plugin"', 'kind = "bogus"')
    text = text.replace('status = "canonical"', 'status = "bogus"')
    manifest_path, state_path = _write(tmp_path, text)
    manifest = load(manifest_path, state_path)
    errors = validate(manifest)
    assert any("invalid kind" in error for error in errors)
    assert any("invalid status" in error for error in errors)


def test_acceptance_package_import_with_package_dir_on_pythonpath() -> None:
    """Lock the documented acceptance command.

    ``PYTHONPATH=<core>/scripts/converge`` must still allow
    ``from converge.manifest import load`` even though ``converge.py`` sits in
    that same directory.
    """
    real_manifest = Path("/root/git/plugins/converge.toml")
    if not real_manifest.exists():
        pytest.skip("generated manifest is absent on this host")

    env = dict(os.environ)
    env["PYTHONPATH"] = str(_SCRIPTS / "converge")
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from converge.manifest import load; "
            f"load({str(real_manifest)!r})",
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.returncode == 0, result.stderr
