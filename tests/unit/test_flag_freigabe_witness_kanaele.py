"""Vertragstests der Witness-Kanal-Flag-Träger im SOTA-Defizit-Register (2026-12-02, D-K3-113).

Befund 28.11.: `flag_freigabe.finde_register_zeile` fand für die gate-bestandenen
Witness-Kanäle keine offene Register-Zeile — ein legaler §4-Flip brach fail-closed
ab. Fix (Register-Seite, kein Flag-Flip): jeder der 10 Kanäle trägt eine EIGENE
offene D-K3-Zeile (D-K3-114…D-K3-123), die genau dieses Flag nennt — eine Buchung
schließt nur den eigenen Kanal (§G9 (copilot-instructions.md) — eine Quelle;
`flag_freigabe.py` Weg A). Diese Tests pinnen den Vertrag modell-frei.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.flag_freigabe import REGISTER, buche_register, finde_register_zeile

WITNESS_FLAGS: tuple[str, ...] = (
    "use_witness_kopf_compression_artifacts",
    "use_witness_kopf_dynamic_compression_excess",
    "use_witness_kopf_groove_echo",
    "use_witness_kopf_hum",
    "use_witness_kopf_phase_rotation",
    "use_witness_kopf_sibilance",
    "use_witness_kopf_sticky_shed_residue",
    "use_witness_kopf_tape_head_clog",
    "use_witness_kopf_transport_bump",
    "use_witness_kopf_wow",
)


def _register_text() -> str:
    return REGISTER.read_text(encoding="utf-8")


def _status_zelle(line: str) -> str:
    """Status-Zelle wie in finde_register_zeile (7. Spalte der Rohzeile)."""
    return line.split("|")[6].strip()


@pytest.mark.parametrize("flag", WITNESS_FLAGS)
def test_jeder_witness_flag_findet_eine_offene_register_zeile(flag: str) -> None:
    treffer = finde_register_zeile(_register_text(), flag)
    assert treffer is not None, f"{flag}: keine offene Register-Zeile gefunden"
    idx, line = treffer
    assert line.startswith("| D-K3-"), f"{flag}: Träger (Zeile {idx}) ist keine D-K3-Zeile"
    assert flag in line, f"{flag}: Träger-Zeile nennt das Flag nicht"
    assert _status_zelle(line) == "offen", f"{flag}: Träger ist nicht offen"


def test_jeder_witness_flag_traegt_eine_eigene_zeile() -> None:
    text = _register_text()
    zeilennummern: dict[str, int] = {}
    for flag in WITNESS_FLAGS:
        treffer = finde_register_zeile(text, flag)
        assert treffer is not None, f"{flag}: keine offene Register-Zeile gefunden"
        zeilennummern[flag] = treffer[0]
    assert len(set(zeilennummern.values())) == len(WITNESS_FLAGS), (
        "Mehrere Flags teilen sich eine Register-Zeile — die erste Buchung würde fremde Kanäle mitschließen"
    )


def test_buchung_eines_kanals_schliesst_nur_den_eigenen_traeger() -> None:
    text = _register_text()
    flag = WITNESS_FLAGS[0]
    gebucht = buche_register(
        text,
        flag,
        Path("docs/reports/current/verdikt_beispiel.json"),
        Path("docs/reports/current/signoff_beispiel.md"),
    )
    # Der gebuchte Kanal ist geschlossen — kein offener Träger mehr (erwartet).
    assert finde_register_zeile(gebucht, flag) is None
    # Alle anderen Kanäle behalten ihren offenen Träger.
    for anderer in WITNESS_FLAGS[1:]:
        treffer = finde_register_zeile(gebucht, anderer)
        assert treffer is not None, f"{anderer}: Träger durch fremde Buchung verloren"
        assert _status_zelle(treffer[1]) == "offen", f"{anderer}: Träger nicht mehr offen"
