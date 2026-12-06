"""Tests des Commit-Nachrichten-Vertrags (N7/N9): SKIP nur begründet, Abnahme-Tier als Warnung."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts import commit_msg_contract as contract

_REASON = "Pre-Commit-Auslassung (SKIP, begründet): aurik-unit-smoke (Last durch parallele Session)"


def test_skipped_hooks_reads_comma_and_space_separated_ids() -> None:
    assert contract.skipped_hooks("a,b c") == ["a", "b", "c"]
    assert contract.skipped_hooks("") == [] and contract.skipped_hooks(None) == []


def test_a_documented_skip_passes() -> None:
    assert contract.missing_skip_reasons(f"fix(x): etwas\n\n{_REASON}\n", ["aurik-unit-smoke"]) == []


def test_several_hooks_can_share_one_line() -> None:
    line = f"{_REASON}, aurik-compliance (9 R21-Altlasten auf main)"
    assert contract.missing_skip_reasons(line, ["aurik-unit-smoke", "aurik-compliance"]) == []


@pytest.mark.parametrize(
    "message",
    [
        "fix(x): etwas ganz anderes",
        "Pre-Commit-Auslassung (SKIP, begründet): aurik-unit-smoke (kurz)",
        "Pre-Commit-Auslassung (SKIP, begründet): aurik-compliance (9 R21-Altlasten auf main)",
        "aurik-unit-smoke (Last durch parallele Session) ohne das Zeilenpräfix",
    ],
)
def test_an_undocumented_skip_is_reported(message: str) -> None:
    problems = contract.missing_skip_reasons(message, ["aurik-unit-smoke"])
    assert len(problems) == 1 and "Begründung fehlt" in problems[0]


def test_a_hook_name_that_is_only_a_prefix_does_not_count() -> None:
    message = "Pre-Commit-Auslassung (SKIP, begründet): aurik-unit-smoke-extra (Last durch parallele Session)"
    assert contract.missing_skip_reasons(message, ["aurik-unit-smoke"])


def test_the_contract_gate_cannot_skip_itself() -> None:
    problems = contract.missing_skip_reasons(_REASON, [contract.HOOK_ID])
    assert len(problems) == 1 and "nicht selbst auslassen" in problems[0]


def test_tier_warning_only_for_production_changes_without_a_tier_line() -> None:
    staged = ["backend/core/x.py", "docs/a.md"]
    assert "Abnahme-Tier" in (contract.tier_warning("fix(x): etwas", staged) or "")
    assert contract.tier_warning("fix(x): etwas\n\nAbnahme-Tier: 0 (Gate)", staged) is None
    assert contract.tier_warning("fix(x): etwas", ["docs/a.md", "tests/unit/test_a.py"]) is None


def test_main_blocks_an_undocumented_skip_and_only_warns_on_the_tier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    message = tmp_path / "COMMIT_EDITMSG"
    message.write_text("fix(x): etwas Sinnvolles\n", encoding="utf-8")
    monkeypatch.setattr(contract, "staged_files", lambda: ["backend/core/x.py"])

    monkeypatch.delenv("SKIP", raising=False)
    assert contract.main([str(message)]) == 0
    assert "Abnahme-Tier" in capsys.readouterr().err

    monkeypatch.setenv("SKIP", "aurik-unit-smoke")
    assert contract.main([str(message)]) == 1
    assert "SKIP ohne Begründung" in capsys.readouterr().err

    message.write_text(f"fix(x): etwas Sinnvolles\n\n{_REASON}\n", encoding="utf-8")
    assert contract.main([str(message)]) == 0
