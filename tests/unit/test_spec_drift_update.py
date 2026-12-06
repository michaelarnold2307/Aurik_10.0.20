"""Tests des Spec-Drift-Gates (N12): `--update` zieht die Baseline nach, Drift ohne Update bricht (Exit 3)."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts import spec_drift_check as drift


@pytest.fixture
def watched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    spec = tmp_path / "spec.md"
    spec.write_text("Regel A\n", encoding="utf-8")
    monkeypatch.setattr(drift, "ROOT", tmp_path)
    monkeypatch.setattr(drift, "WATCHED_FILES", ["spec.md"])
    monkeypatch.setattr(drift, "BASELINE", tmp_path / "reports" / "baseline.json")
    monkeypatch.setattr(drift, "OUT", tmp_path / "reports" / "report.json")
    return spec


def test_update_sets_the_baseline_and_the_check_then_passes(watched: Path) -> None:
    assert drift.main(["--update"]) == 0
    assert drift.main([]) == 0


def test_a_changed_watched_file_drifts_until_the_baseline_is_updated(
    watched: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    drift.main(["--update"])
    watched.write_text("Regel B\n", encoding="utf-8")
    assert drift.main([]) == 3
    assert "--update" in capsys.readouterr().out
    assert drift.main(["--update"]) == 0
    assert drift.main([]) == 0
