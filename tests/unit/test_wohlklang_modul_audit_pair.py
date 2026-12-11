"""Vertragstests D-K4-14 Paar-Ablation (scripts/wohlklang_modul_audit_pair.py).

Pinnt: deterministische Titel-Auswahl (EINE Quelle im Audit-Skript), die
fail-closed-Neutral-Regel, den Resume-Schlüssel (stamm, sortierte
Auslassung) und den AURIK_PHASE_AUSLASSEN-set/restore-Vertrag (§G5 (GEBOTE.md)
(copilot-instructions.md), research-only D-K3-110).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

import scripts.wohlklang_modul_audit as audit
import scripts.wohlklang_modul_audit_pair as pair

_ENV = "AURIK_PHASE_AUSLASSEN"


def _dummy_wavs(tmp_path: Path, namen: list[str]) -> None:
    for name in namen:
        wavfile.write(str(tmp_path / name), 8000, np.zeros(800, dtype=np.int16))


def test_waehle_titel_deterministisch_und_begrenzt(tmp_path: Path) -> None:
    namen = [f"t{n:02d} (mp3_128).wav" for n in range(12)]
    _dummy_wavs(tmp_path, namen)
    a = audit.waehle_titel(tmp_path, set(), 6, 42)
    b = audit.waehle_titel(tmp_path, set(), 6, 42)
    assert a == b, "gleiche Eingaben ⇒ gleiche Auswahl (§G5 (GEBOTE.md))"
    assert len(a) == 6
    assert len({p.name for p in a}) == 6, "keine Duplikate"
    assert [p.name for p in a] == sorted(p.name for p in a), "Auswahl sortiert"


def test_waehle_titel_rezept_filter(tmp_path: Path) -> None:
    _dummy_wavs(tmp_path, ["a (vinyl).wav", "b (mp3_128).wav", "c (vinyl).wav"])
    auswahl = audit.waehle_titel(tmp_path, {"vinyl"}, 5, 42)
    assert {p.name for p in auswahl} == {"a (vinyl).wav", "c (vinyl).wav"}


def test_bewerte_paar_neutral_unter_schwelle() -> None:
    basis = {"p1": {"waerme": 0.010, "brillanz": 0.020}}
    abl = {"p1": {"waerme": 0.0104, "brillanz": 0.0197}}
    neutral, max_delta = pair.bewerte_paar_neutral(basis, abl, {"p2", "p3"}, False, False)
    assert neutral is True
    assert max_delta < 0.001


def test_bewerte_paar_neutral_ueber_schwelle() -> None:
    basis = {"p1": {"waerme": 0.010}}
    abl = {"p1": {"waerme": 0.0115}}
    neutral, max_delta = pair.bewerte_paar_neutral(basis, abl, {"p2"}, False, False)
    assert neutral is False
    assert max_delta >= 0.001


def test_bewerte_paar_neutral_verletzung_schlaegt_neutral() -> None:
    basis = {"p1": {"waerme": 0.010}}
    abl = {"p1": {"waerme": 0.0101}}
    neutral, max_delta = pair.bewerte_paar_neutral(basis, abl, {"p2"}, True, False)
    assert neutral is False
    assert max_delta == float("inf")


def test_bewerte_paar_neutral_ausgelassene_ignoriert() -> None:
    # Die ausgelassenen Phasen selbst dürfen fehlen/abweichen — gemessen wird
    # die Wirkung AUF die übrigen Phasen.
    basis = {"p1": {"waerme": 0.010}, "p2": {"waerme": 0.5}}
    abl = {"p1": {"waerme": 0.0102}}
    neutral, _ = pair.bewerte_paar_neutral(basis, abl, {"p2", "p3"}, False, False)
    assert neutral is True


def test_bewerte_paar_neutral_fehlende_basis() -> None:
    neutral, max_delta = pair.bewerte_paar_neutral({}, {"p1": {"waerme": 0.01}}, set(), False, False)
    assert neutral is None
    assert max_delta == 0.0


def test_resume_schluessel_stamm_plus_sortierte_auslassung(tmp_path: Path) -> None:
    p = tmp_path / "resume.jsonl"
    p.write_text(
        json.dumps({"stamm": "t (vinyl).wav", "auslassung": "p1,p2", "neutral": True}) + "\n",
        encoding="utf-8",
    )
    fertig = pair._resume_laden(p)
    assert ("t (vinyl).wav", "p1,p2") in fertig, "(stamm, sortierte Auslassung) im Schlüssel"


def test_main_setzt_env_und_schreibt_beleg(tmp_path: Path, monkeypatch) -> None:
    _dummy_wavs(tmp_path, ["t01 (vinyl).wav", "t02 (mp3_128).wav"])
    basis = tmp_path / "basis.jsonl"
    basis.write_text(
        json.dumps(
            {
                "stamm": "t01 (vinyl).wav",
                "rezept": "vinyl",
                "phase_deltas": {"p1": {"waerme": 0.01}},
                "violiert": False,
                "voll_rollback": False,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    ausgang = tmp_path / "paare.jsonl"
    gesetzt: list[str] = []

    def fake_messe(pfad: Path, _fenster: float) -> dict:
        gesetzt.append(str(pair.os.environ.get(_ENV, "")))
        return {
            "stamm": pfad.name,
            "rezept": "vinyl",
            "material": "",
            "phase_deltas": {"p1": {"waerme": 0.0102}},
            "wohlklang_ordnung": {"status": "PASS"},
            "wohlklang_ordnung_enforcement": {},
            "violiert": False,
            "voll_rollback": False,
        }

    monkeypatch.setattr(pair, "messe_titel", fake_messe)
    rc = pair.main(
        [
            "--basis",
            str(basis),
            "--verzeichnis",
            str(tmp_path),
            "--ausgang",
            str(ausgang),
            "--phasen",
            "p2,p3",
            "--paare",
            "1",
        ]
    )
    assert rc == 0
    assert gesetzt and gesetzt[0] == "p2,p3", "env vor der Messung gesetzt"
    zeilen = [json.loads(l) for l in ausgang.read_text(encoding="utf-8").splitlines()]
    assert len(zeilen) == 1
    assert zeilen[0]["neutral"] is True
    assert zeilen[0]["phasen"] == ["p2", "p3"]
    assert pair.os.environ.get(_ENV, "") == "", "env nach dem Lauf restauriert"


def test_quelle_volltitel_guard_im_docstring() -> None:
    # D-K4-14-Auflagen: Paar-Ablation misst Volltitel (--fenster Default 0)
    # und läuft NICHT parallel zum Wohlklang-Sweep/DRT-12.
    text = Path(pair.__file__).read_text(encoding="utf-8")
    assert "default=0.0" in text, "--fenster Default = Volltitel"
    assert "NICHT parallel" in text
