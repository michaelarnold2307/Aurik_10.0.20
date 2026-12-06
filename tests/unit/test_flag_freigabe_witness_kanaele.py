"""Vertragstests der Witness-Kanal-Flag-Träger im SOTA-Defizit-Register (2026-12-02, D-K3-113; fortgeschrieben 2026-12-06).

Befund 28.11.: `flag_freigabe.finde_register_zeile` fand für die gate-bestandenen
Witness-Kanäle keine offene Register-Zeile — ein legaler §4-Flip brach fail-closed
ab. Fix (Register-Seite, kein Flag-Flip): jeder der 10 Kanäle trägt eine EIGENE
D-K3-Zeile (D-K3-114…D-K3-123), die genau dieses Flag nennt — eine Buchung
schließt nur den eigenen Kanal (§G9 (copilot-instructions.md) — eine Quelle;
`flag_freigabe.py` Weg A). Diese Tests pinnen den Vertrag modell-frei.

Fortschreibung 2026-12-06 (Hör-Sitzung 2026-12-05, D-K3-113): drei Kanäle
(groove_echo, hum, sticky_shed_residue) tragen ein signifikantes HÖR-ERGEBNIS
(„Kandidat A bevorzugt, KEIN Flag-Flip“) und sind damit per §4 entschieden
geschlossen — für sie gibt es legal KEINE offene Träger-Zeile mehr (ein späterer
Flip-Versuch MUSS fail-closed abbrechen). Der Vertrag lautet daher: jeder Flag
hat genau EINE D-K3-Träger-Zeile, die entweder `offen` (Buchung möglich) oder
`geschlossen` MIT gebuchtem Hör-Verdikt-Beleg (entschieden) ist.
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


def _traeger(text: str, flag: str) -> list[tuple[int, str]]:
    """Alle D-K3-Zeilen, die dieses Flag namentlich tragen."""
    return [
        (i, line) for i, line in enumerate(text.splitlines()) if line.strip().startswith("| D-K3-") and flag in line
    ]


def _ist_entschieden(line: str) -> bool:
    """Geschlossen mit gebuchtem Hör-Verdikt-Beleg = §4 entschieden (kein Flip)."""
    return _status_zelle(line) == "geschlossen" and "hoer_verdikt" in line


@pytest.mark.parametrize("flag", WITNESS_FLAGS)
def test_jeder_witness_flag_hat_genau_eine_buchbare_oder_entschiedene_zeile(flag: str) -> None:
    text = _register_text()
    traeger = _traeger(text, flag)
    assert len(traeger) == 1, f"{flag}: erwartet genau 1 Träger-Zeile, gefunden {len(traeger)}"
    idx, line = traeger[0]
    assert line.startswith("| D-K3-"), f"{flag}: Träger (Zeile {idx}) ist keine D-K3-Zeile"
    assert flag in line, f"{flag}: Träger-Zeile nennt das Flag nicht"
    buchbar = _status_zelle(line) == "offen"
    entschieden = _ist_entschieden(line)
    assert buchbar or entschieden, (
        f"{flag}: Träger ist weder offen noch per Hör-Verdikt entschieden "
        f"(Status {_status_zelle(line)!r}) — eine geschlossene Zeile ohne Verdikt-Beleg "
        f"blockiert die §4-Buchung fail-closed ohne Entscheidung"
    )


def test_jeder_witness_flag_traegt_eine_eigene_zeile() -> None:
    text = _register_text()
    zeilennummern: dict[str, int] = {}
    for flag in WITNESS_FLAGS:
        traeger = _traeger(text, flag)
        assert len(traeger) == 1, f"{flag}: Träger-Zeile fehlt oder mehrdeutig"
        zeilennummern[flag] = traeger[0][0]
    assert len(set(zeilennummern.values())) == len(WITNESS_FLAGS), (
        "Mehrere Flags teilen sich eine Register-Zeile — die erste Buchung würde fremde Kanäle mitschließen"
    )


def test_buchung_eines_kanals_schliesst_nur_den_eigenen_traeger() -> None:
    text = _register_text()
    flag = WITNESS_FLAGS[0]  # compression_artifacts — offen (§4-Urteil steht aus)
    assert _status_zelle(_traeger(text, flag)[0][1]) == "offen", f"{flag}: Voraussetzung offen"
    gebucht = buche_register(
        text,
        flag,
        Path("docs/reports/current/verdikt_beispiel.json"),
        Path("docs/reports/current/signoff_beispiel.md"),
    )
    # Der gebuchte Kanal ist geschlossen — kein offener Träger mehr (erwartet).
    assert finde_register_zeile(gebucht, flag) is None
    # Alle anderen Kanäle behalten ihren Träger: offen ODER per Hör-Verdikt entschieden.
    for anderer in WITNESS_FLAGS[1:]:
        traeger = _traeger(gebucht, anderer)
        assert len(traeger) == 1, f"{anderer}: Träger durch fremde Buchung verloren"
        line = traeger[0][1]
        assert _status_zelle(line) == "offen" or _ist_entschieden(line), (
            f"{anderer}: Träger weder offen noch entschieden nach fremder Buchung"
        )
