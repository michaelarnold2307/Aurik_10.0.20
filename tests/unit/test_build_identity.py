"""Tests der Build-Identität (N8): Commit-Hash und Dirty-Flag neben der Versionsnummer."""

from __future__ import annotations

import subprocess
from pathlib import Path

from backend.core.version import __version__
from scripts.build_identity import build_identity


def _git(root: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.org", *args],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    return done.stdout.strip()


def _repo(tmp_path: Path) -> Path:
    (tmp_path / "backend" / "core").mkdir(parents=True)
    (tmp_path / "backend" / "core" / "version.py").write_text('__version__ = "9.9.9"\n', encoding="utf-8")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    return tmp_path


def test_identity_of_a_clean_checkout(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    assert build_identity(root) == {"version": "9.9.9", "commit": _git(root, "rev-parse", "HEAD"), "dirty": False}


def test_a_modified_tracked_file_marks_the_identity_dirty_but_untracked_files_do_not(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    (root / "notiz.txt").write_text("ungetrackt", encoding="utf-8")
    assert build_identity(root)["dirty"] is False
    (root / "backend" / "core" / "version.py").write_text('__version__ = "9.9.10"\n', encoding="utf-8")
    identity = build_identity(root)
    assert identity["dirty"] is True and identity["version"] == "9.9.10"


def test_without_git_the_commit_is_unknown_and_the_state_counts_as_dirty(tmp_path: Path) -> None:
    identity = build_identity(tmp_path)
    assert identity["commit"] == "unbekannt" and identity["dirty"] is True and identity["version"] == "unbekannt"


def test_the_real_repository_identity_reports_the_current_version() -> None:
    assert build_identity()["version"] == __version__
