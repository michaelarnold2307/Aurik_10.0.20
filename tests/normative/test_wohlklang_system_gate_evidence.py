"""Normativ-Pin (N9, Parallelbetrieb): das Wohlklang-System-Gate liest nur getrackte Evidenz, nach Commit statt Dateiname.

Befund 2026-12-04: ein Vergleichslauf (Basis ohne SMR-FF, 2 Voll-Rollbacks) trug den kanonischen Dateinamen und machte
das Gate im Hauptbaum rot, obwohl die Evidenz des Fix-Laufs grün war; vorher hatte eine ungetrackte Arbeitskopie der
laufenden Kampagne dasselbe getan. Diese Tests laufen gegen ein temporäres Git-Repository.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
from pathlib import Path
from types import ModuleType

import pytest

pytestmark = pytest.mark.normative

_GATE = Path(__file__).resolve().parents[2] / "scripts" / "wohlklang_system_gate.py"
_GREEN = json.dumps({"violiert": False, "voll_rollback": False}) + "\n"
_RED = json.dumps({"violiert": False, "voll_rollback": True}) + "\n"


def _git(root: Path, *args: str, date: str | None = None) -> None:
    env = dict(os.environ)
    if date:
        env["GIT_AUTHOR_DATE"] = env["GIT_COMMITTER_DATE"] = date
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.org", *args],
        cwd=root,
        check=True,
        capture_output=True,
        env=env,
    )


def _commit(root: Path, name: str, content: str, date: str) -> Path:
    path = root / "docs" / "reports" / "current" / name
    path.write_text(content, encoding="utf-8")
    _git(root, "add", str(path.relative_to(root)))
    _git(root, "commit", "-q", "-m", f"evidence {name}", date=date)
    return path


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / "docs" / "reports" / "current").mkdir(parents=True)
    _git(tmp_path, "init", "-q")
    return tmp_path


def _gate(root: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("wohlklang_system_gate_under_test", _GATE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module._ROOT = root
    module._REPORT_DIR = root / "docs" / "reports" / "current"
    return module


def test_untracked_work_in_progress_does_not_turn_the_gate_red(repo: Path) -> None:
    _commit(repo, "2026-12-01_wohlklang_ordnungs_sweep.jsonl", _GREEN, "2026-12-01T10:00:00")
    (repo / "docs/reports/current/2026-12-09_wohlklang_ordnungs_sweep.jsonl").write_text(_RED, encoding="utf-8")
    assert _gate(repo).main() == 0


def test_newest_commit_wins_not_the_newest_file_name(repo: Path) -> None:
    _commit(repo, "zz_wohlklang_ordnungs_sweep.jsonl", _RED, "2026-12-01T10:00:00")
    _commit(repo, "aa_wohlklang_ordnungs_sweep.jsonl", _GREEN, "2026-12-02T10:00:00")
    assert _gate(repo).main() == 0, "nach Dateiname wäre zz_… der jüngste Beleg"


def test_a_staged_new_evidence_file_is_the_newest_and_can_fail(repo: Path) -> None:
    _commit(repo, "2026-12-01_wohlklang_ordnungs_sweep.jsonl", _GREEN, "2026-12-01T10:00:00")
    staged = repo / "docs/reports/current/2026-12-02_wohlklang_ordnungs_sweep.jsonl"
    staged.write_text(_RED, encoding="utf-8")
    _git(repo, "add", str(staged.relative_to(repo)))
    assert _gate(repo).main() == 1


@pytest.mark.parametrize(
    "name", ["2026-12-03_basis_wohlklang_ordnungs_sweep.jsonl", "2026-12-03_wohlklang_ordnungs_sweep_baseline.jsonl"]
)
def test_comparison_runs_by_name_are_not_gate_evidence(repo: Path, name: str) -> None:
    _commit(repo, "2026-12-01_wohlklang_ordnungs_sweep.jsonl", _GREEN, "2026-12-01T10:00:00")
    _commit(repo, name, _RED, "2026-12-02T10:00:00")
    assert _gate(repo).main() == 0


def test_comparison_runs_can_be_declared_in_the_manifest_but_only_with_a_reason(repo: Path) -> None:
    _commit(repo, "2026-12-01_wohlklang_ordnungs_sweep.jsonl", _GREEN, "2026-12-01T10:00:00")
    red = "2026-12-03_wohlklang_ordnungs_sweep.jsonl"
    _commit(repo, red, _RED, "2026-12-02T10:00:00")
    manifest = repo / "docs/reports/current/wohlklang_sweep_vergleichslaeufe.txt"

    manifest.write_text(f"{red}\n", encoding="utf-8")  # ohne Grund zählt die Zeile nicht
    assert _gate(repo).main() == 1

    manifest.write_text(f"# Kommentar\n{red} — Basis ohne Fix als Vergleichsbasis\n", encoding="utf-8")
    assert _gate(repo).main() == 0


def test_the_legacy_mode_reads_untracked_files_again(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _commit(repo, "2026-12-01_wohlklang_ordnungs_sweep.jsonl", _GREEN, "2026-12-01T10:00:00")
    (repo / "docs/reports/current/2026-12-09_wohlklang_ordnungs_sweep.jsonl").write_text(_RED, encoding="utf-8")
    monkeypatch.setenv("AURIK_GATE_INCLUDE_UNTRACKED", "1")
    assert _gate(repo).main() == 1


def test_without_any_evidence_the_gate_stays_silent_and_green(repo: Path) -> None:
    assert _gate(repo).main() == 0
