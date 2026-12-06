"""Tests des Dokumentations-Konsistenz-Gates (N12): Dokumentzahlen und tote Links bleiben wahr."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts import check_doc_consistency as dc


def test_the_repository_documents_are_consistent() -> None:
    issues = [
        *dc.check_version_consistency(),
        *dc.check_phase_count_consistency(),
        *dc.check_dead_links(),
        *dc.check_precommit_scripts(),
        *dc.check_compliance_rule_count(),
    ]
    assert issues == [], "\n".join(f"[{i['type']}] {i['file']}: {i['detail']}" for i in issues)


def _fake_repo(tmp_path: Path, agents_text: str, rules: str) -> None:
    (tmp_path / "scripts").mkdir()
    (tmp_path / "AGENTS.md").write_text(agents_text, encoding="utf-8")
    (tmp_path / "scripts" / "compliance_check.py").write_text(rules, encoding="utf-8")


def test_a_stale_rule_count_in_agents_md_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_repo(tmp_path, "Regeln (R01–R20) werden geprüft", 'RULES = {"R01": 1, "R20": 2, "R21": 3}\n')
    monkeypatch.setattr(dc, "REPO_ROOT", tmp_path)
    issues = dc.check_compliance_rule_count()
    assert len(issues) == 1 and "R01–R20" in issues[0]["detail"] and "R01–R21" in issues[0]["detail"]


def test_a_matching_rule_count_passes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_repo(tmp_path, "Regeln (R01–R21) werden geprüft", 'RULES = {"R01": 1, "R21": 3}\n')
    monkeypatch.setattr(dc, "REPO_ROOT", tmp_path)
    assert dc.check_compliance_rule_count() == []
