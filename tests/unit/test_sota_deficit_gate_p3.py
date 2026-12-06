"""Pins für P3 im SOTA-Defizit-Gate (D-K4-12): jeder `use_*`-Schalter ist gebucht.

Sichert `validate_flag_coverage` gegen die drei kanonischen Buchungs-Quellen
(Register-Zeile, Paritäts-Zeile, B3-Beschluss-Beleg mit Feld ``flag``) an
einer minimalen Fake-Repo-Struktur — ohne echte Modelle/Audio-Daten.
"""

from __future__ import annotations

import json
from pathlib import Path

from scripts.sota_deficit_gate import validate_flag_coverage

FLAG_DATEI = """\
use_alpha: bool = False  # ungebucht
use_beta: bool = False   # Register-Zeile
use_gamma: bool = False  # Paritäts-Zeile
use_delta: bool = False  # B3-Beschluss-Beleg
"""


def _fake_root(tmp_path: Path) -> Path:
    (tmp_path / "backend" / "core").mkdir(parents=True)
    (tmp_path / ".github").mkdir(parents=True)
    (tmp_path / "docs" / "reports" / "current").mkdir(parents=True)
    (tmp_path / "backend" / "core" / "music_model_flags.py").write_text(FLAG_DATEI, encoding="utf-8")
    (tmp_path / ".github" / "SOTA_DEFICIT_REGISTER.md").write_text(
        "| D-K4-99 | x | K4 | — | Beleg `use_beta` | offen | — | `x` |\n", encoding="utf-8"
    )
    (tmp_path / ".github" / "WETTBEWERBS_PARITAET.md").write_text(
        "Zeile erwähnt `use_gamma` namentlich.\n", encoding="utf-8"
    )
    beleg = tmp_path / "docs" / "reports" / "current" / "b3_objektivbeschluss_test.json"
    beleg.write_text(json.dumps({"flag": "use_delta", "ergebnis": "ABGELEHNT"}), encoding="utf-8")
    return tmp_path


def test_ungebuchter_schalter_ist_verstoss(tmp_path: Path) -> None:
    probleme = validate_flag_coverage(_fake_root(tmp_path))
    assert len(probleme) == 1
    assert "use_alpha" in probleme[0]
    assert "D-K4-12" in probleme[0]


def test_register_parity_b3_decken_ab(tmp_path: Path) -> None:
    probleme = validate_flag_coverage(_fake_root(tmp_path))
    assert not any(flag in p for flag in ("use_beta", "use_gamma", "use_delta") for p in probleme)


def test_ohne_flag_datei_nichts_zu_pruefen(tmp_path: Path) -> None:
    assert validate_flag_coverage(tmp_path) == []


def test_abgelehnter_b3_beschluss_zaehlt_als_buchung(tmp_path: Path) -> None:
    # Der Beleg im Fake-Root trägt "ergebnis": "ABGELEHNT" — Buchung ist
    # Namens-Nachweis, kein Aktivierungs-Nachweis (D-K4-12-Kriterium).
    probleme = validate_flag_coverage(_fake_root(tmp_path))
    assert not any("use_delta" in p for p in probleme)


def test_p4_phase_coverage(tmp_path: Path) -> None:
    from scripts.sota_deficit_gate import validate_phase_coverage

    root = _fake_root(tmp_path)
    phasen_dir = root / "backend" / "core" / "phases"
    phasen_dir.mkdir(parents=True)
    (phasen_dir / "phase_99_gebucht.py").write_text("pass", encoding="utf-8")
    (phasen_dir / "phase_98_ungebucht.py").write_text("pass", encoding="utf-8")
    (root / ".github" / "SOTA_DEFICIT_REGISTER.md").write_text(
        "| D-K4-99 | x | K4 | — | Phase phase_99_gebucht aktiv | offen | — | `x` |\n", encoding="utf-8"
    )
    probleme = validate_phase_coverage(root)
    assert len(probleme) == 1
    assert "phase_98_ungebucht" in probleme[0]
    assert "D-K4-12" in probleme[0]


def test_p4_ohne_phasen_verzeichnis_nichts_zu_pruefen(tmp_path: Path) -> None:
    from scripts.sota_deficit_gate import validate_phase_coverage

    assert validate_phase_coverage(_fake_root(tmp_path)) == []
