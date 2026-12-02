"""Unit tests for the ``converge`` classifier's remote-existence probing.

The three-outcome contract is what matters here: ``exists`` -> obsolete-fork,
``missing`` -> canonical (DEH-RAG-born), ``error`` -> unresolved.  A network or
auth failure must never be reported as "no upstream counterpart".

Fixtures use a fake cache / monkeypatched ``_run``; nothing touches the real
fleet, the network, or the running container.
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

from converge import classify, drift, obsolete  # noqa: E402
from converge import cli  # noqa: E402
from converge.manifest import Manifest, Repo, validate  # noqa: E402

_DEH_ORIGIN = "git@github.com:DEH-RAG/cat-foo.git"
_GCR_ORIGIN = "git@github.com:Grinning-Cat-RAG/cat-foo.git"
_UPSTREAM_SSH = "git@github.com:Grinning-Cat-RAG/cat-foo.git"


class FakeCache:
    """Stand-in for :class:`classify.NetworkCache` with canned probe results."""

    def __init__(self, outcomes: dict[str, str]) -> None:
        self.outcomes = outcomes
        self.warnings: list[str] = []

    def remote_probe(self, url: str) -> str:
        return self.outcomes.get(url, "error")

    def warn(self, message: str) -> None:
        self.warnings.append(message)


# ---------------------------------------------------------------------------
# _classify_status: three outcomes per origin
# ---------------------------------------------------------------------------


def test_deh_origin_with_existing_upstream_is_obsolete_fork() -> None:
    cache = FakeCache({_UPSTREAM_SSH: "exists"})
    status, canonical, upstream = classify._classify_status(
        "cat-foo", _DEH_ORIGIN, cache
    )
    assert status == "obsolete-fork"
    assert canonical == "https://github.com/Grinning-Cat-RAG/cat-foo"
    assert upstream == canonical
    assert cache.warnings == []


def test_deh_origin_with_definitively_absent_upstream_is_canonical() -> None:
    cache = FakeCache({_UPSTREAM_SSH: "missing"})
    status, canonical, upstream = classify._classify_status(
        "cat-foo", _DEH_ORIGIN, cache
    )
    assert status == "canonical"
    assert canonical == "https://github.com/DEH-RAG/cat-foo"
    assert upstream == ""


def test_deh_origin_probe_error_is_unresolved_not_canonical() -> None:
    cache = FakeCache({_UPSTREAM_SSH: "error"})
    status, canonical, upstream = classify._classify_status(
        "cat-foo", _DEH_ORIGIN, cache
    )
    assert status == "unresolved"
    assert canonical == ""
    assert upstream == "https://github.com/Grinning-Cat-RAG/cat-foo"
    assert cache.warnings, "an unresolved probe must warn"


def test_grinning_cat_origin_existing_is_canonical() -> None:
    cache = FakeCache({_GCR_ORIGIN: "exists"})
    status, canonical, _upstream = classify._classify_status(
        "cat-foo", _GCR_ORIGIN, cache
    )
    assert status == "canonical"
    assert canonical == "https://github.com/Grinning-Cat-RAG/cat-foo"


def test_grinning_cat_origin_missing_is_unresolved() -> None:
    cache = FakeCache({_GCR_ORIGIN: "missing"})
    status, canonical, _upstream = classify._classify_status(
        "cat-foo", _GCR_ORIGIN, cache
    )
    assert status == "unresolved"
    assert canonical == ""


def test_grinning_cat_origin_error_is_unresolved() -> None:
    cache = FakeCache({_GCR_ORIGIN: "error"})
    status, canonical, _upstream = classify._classify_status(
        "cat-foo", _GCR_ORIGIN, cache
    )
    assert status == "unresolved"
    assert canonical == ""


def test_foreign_origin_is_third_party() -> None:
    cache = FakeCache({})
    status, canonical, upstream = classify._classify_status(
        "cat-foo", "https://github.com/someone/cat-foo.git", cache
    )
    assert status == "third-party"
    assert canonical == ""
    assert upstream == ""


def test_no_origin_is_third_party() -> None:
    cache = FakeCache({})
    assert classify._classify_status("cat-foo", "", cache)[0] == "third-party"


# ---------------------------------------------------------------------------
# NetworkCache.remote_probe: distinguishing missing from error
# ---------------------------------------------------------------------------


def _completed(args, code, stdout="", stderr=""):
    return subprocess.CompletedProcess(args, code, stdout, stderr)


def test_probe_exists_when_ssh_succeeds(monkeypatch) -> None:
    monkeypatch.setattr(
        classify,
        "_run",
        lambda args, timeout=25: _completed(args, 0, stdout="sha\tHEAD\n"),
    )
    assert classify.NetworkCache().remote_probe(_UPSTREAM_SSH) == "exists"


def test_probe_missing_when_gh_reports_404(monkeypatch) -> None:
    def fake_run(args, timeout=25):
        if args[0] == "git":
            return _completed(args, 128, stderr="ERROR: Repository not found.")
        return _completed(
            args,
            1,
            stderr="Could not resolve to a Repository with the name 'x/y'.",
        )

    monkeypatch.setattr(classify, "_run", fake_run)
    assert classify.NetworkCache().remote_probe(_UPSTREAM_SSH) == "missing"


def test_probe_error_when_gh_auth_fails(monkeypatch) -> None:
    def fake_run(args, timeout=25):
        if args[0] == "git":
            return _completed(
                args, 128, stderr="Permission denied (publickey)."
            )
        return _completed(args, 1, stderr="HTTP 401: Bad credentials")

    monkeypatch.setattr(classify, "_run", fake_run)
    assert classify.NetworkCache().remote_probe(_UPSTREAM_SSH) == "error"


def test_probe_exists_when_gh_confirms_despite_ssh_failure(monkeypatch) -> None:
    def fake_run(args, timeout=25):
        if args[0] == "git":
            return _completed(args, 128, stderr="ssh: connect: timed out")
        return _completed(args, 0, stdout="name\n")

    monkeypatch.setattr(classify, "_run", fake_run)
    assert classify.NetworkCache().remote_probe(_UPSTREAM_SSH) == "exists"


# ---------------------------------------------------------------------------
# Manifest validation, drift reporting and mark-obsolete refusal
# ---------------------------------------------------------------------------


def _unresolved_repo(tmp_path: Path) -> Repo:
    return Repo(
        name="cat-foo",
        path=str(tmp_path),
        installed_id="",
        kind="unmanaged",
        status="unresolved",
        canonical_url="",
        default_branch="main",
    )


def test_manifest_validation_accepts_unresolved(tmp_path: Path) -> None:
    repo = _unresolved_repo(tmp_path)
    manifest = Manifest(path=str(tmp_path / "converge.toml"), repos=[repo])
    assert validate(manifest) == []


def test_drift_reports_unresolved_as_warning(tmp_path: Path) -> None:
    findings = drift.findings_for_repo(
        _unresolved_repo(tmp_path), str(tmp_path / "deploy")
    )
    finding = next(f for f in findings if f.check == "status_unresolved")
    assert finding.severity == "warning"


def test_unresolved_finding_does_not_block_check() -> None:
    finding = drift.Finding("cat-foo", "status_unresolved", "warning", "probe failed")
    assert cli.blocking_findings([finding], {"cat-foo"}) == []


def test_mark_obsolete_refuses_unresolved(tmp_path: Path) -> None:
    repo = _unresolved_repo(tmp_path)
    manifest = Manifest(path=str(tmp_path / "converge.toml"), repos=[repo])
    with pytest.raises(obsolete.ObsoleteUsageError) as exc:
        obsolete.mark_obsolete("cat-foo", manifest=manifest, dry_run=True)
    assert "unresolved" in str(exc.value)
