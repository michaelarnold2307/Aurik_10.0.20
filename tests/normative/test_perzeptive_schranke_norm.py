"""Normative Durchsetzung der perzeptiven Schranken (D-K3-155).

Zielformel-Verdrahtungs-Vertrag (2026-12-08, D-K3-154): Defekt-Energie-
Metriken sind Zeugen, nie Entscheider. Diese Pins sichern fail-closed, dass
(a) die Normtexte den Vertrag tragen und (b) das Witness-Annahme-Gate die
perzeptive Schranke real verdrahtet hat — ein stilles Zurückdrehen der Norm
blockt den Commit (Muster: Ratchet-Tests des N-Programms).
"""

from __future__ import annotations

import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _text(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def test_zielformel_verdrahtungsvertrag_pin() -> None:
    text = _text(".github/copilot-instructions.md")
    assert "Maschinen-Verdrahtungs-Vertrag der Zielformel" in text
    for marker in (
        "Zeugen, nie Entscheider",
        "Perzeptiver Never-worsen",
        "Audibility-Trigger",
        "Volltitel-gepaarte Messung",
        "Gegenprobe",
        "Diskrepanz-Regel",
    ):
        assert marker in text, f"Zielformel-Marker fehlt: {marker}"


def test_hoerordnung_diskrepanzregel_pin() -> None:
    text = _text(".github/instructions/hoerordnung.instructions.md")
    assert "Metrik-Ohr-Diskrepanz-Regel" in text
    assert "neu kalibriert" in text


def test_witness_gate_perzeptive_schranke_verdrahtet() -> None:
    text = _text("scripts/verify_witness_kopf_gate.py")
    assert "perzeptiv_bestanden" in text
    assert "aurik.hoerbeleg/1" in text
    assert "gegenprobe" in text and "D-K3-161" in text
    anker = [m.start() for m in re.finditer(r'gate_bestanden"\s*\]\s*=', text)]
    assert anker, "keine gate_bestanden-Berechnung gefunden"
    for pos in anker:
        umfeld = text[pos : pos + 400]
        assert "perzeptiv_bestanden" in umfeld, "gate_bestanden ohne perzeptive Schranke verdrahtet (D-K3-155)"


def test_alle_annahme_gates_verdrahten_perzeptive_schranke() -> None:
    """D-K3-155: kein Annahme-Gate entscheidet ohne Blind-Paar-Hörbefund."""
    erwartet = {
        "scripts/verify_aspade_declipper_gate.py": "gate = bool(objektiv and perzeptiv_bestanden and volltitel_bestanden)",
        "scripts/verify_bigvgan_d3_gate.py": '"bestanden": bool(objektiv_gesamt and perzeptiv_bestanden and volltitel_bestanden)',
        "scripts/verify_cantus_gate.py": "bestanden = (",
        "scripts/verify_m9_gate.py": "bestanden = never_worsen and vorteile >= BENEFIT_MIN_TRACKS and perzeptiv_bestanden and volltitel_bestanden",
    }
    for pfad, muster in erwartet.items():
        text = _text(pfad)
        assert "pruefe_hoerbeleg(" in text, f"{pfad}: Schranke nicht importiert"
        assert "perzeptiv_bestanden" in text, f"{pfad}: perzeptiv_bestanden fehlt"
        assert muster in text, f"{pfad}: Entscheidung ohne perzeptive Schranke (D-K3-155)"


def test_perzeptive_schranke_modul_pin() -> None:
    text = _text("scripts/perzeptive_schranke.py")
    assert "aurik.hoerbeleg/1" in text
    assert "MIN_PAARE = 6" in text
    assert "signifikant" in text and "richtung" in text
    assert "gegenprobe" in text and "D-K3-161" in text


def test_hoerbeleg_schreiber_pin() -> None:
    text = _text("scripts/hoersitzung.py")
    assert 'SCHEMA_HOERBELEG = "aurik.hoerbeleg/1"' in text
    assert "def _hoerbeleg_kanal" in text


def test_versions_kopplung_fehler_meldung_pin() -> None:
    """D-K3-159: die Gate-Fehlermeldung bei Versions-Mismatch benennt Ursache und
    Gegenmaßnahme explizit (statt generischem Belegversions-Fehler)."""
    text = _text("scripts/wohlklang_system_gate.py")
    assert "VERSION GEÄNDERT" in text
    assert "D-K3-159" in text
    assert "Neu-Sweep unter der neuen Version einplanen" in text


def test_doc_consistency_hook_pin() -> None:
    """D-K3-153/N12: der Doku-Hook ist mit existierendem Skript wieder verdrahtet
    (Ratchet auf tote Links, fail-closed)."""
    config = _text(".pre-commit-config.yaml")
    assert "id: aurik-doc-consistency" in config
    assert "scripts/check_doc_consistency.py" in config
    skript = _text("scripts/check_doc_consistency.py")
    assert "aurik.doc_links/1" in skript
    baseline = _text("reports/doc_links_baseline.json")
    assert "anzahl_tote_links" in baseline


# ── Verhaltens-Pins der Schranke (fail-closed) ──────────────────────────────


def test_pruefe_hoerbeleg_akzeptiert_gueltigen_beleg(tmp_path: pathlib.Path) -> None:
    from scripts.perzeptive_schranke import pruefe_hoerbeleg

    beleg = tmp_path / "hb.json"
    beleg.write_text(
        json.dumps(
            {
                "kanal": "d3",
                "n": 6,
                "kandidat": 6,
                "bestand": 0,
                "signifikant": True,
                "richtung": "kandidat",
                "gegenprobe": {"n": 6, "kandidat": 6, "bestand": 0, "signifikant": True, "richtung": "kandidat"},
            }
        ),
        encoding="utf-8",
    )
    ok, status = pruefe_hoerbeleg(beleg, "d3")
    assert ok and status.startswith("bestanden")


def test_pruefe_hoerbeleg_fail_closed(tmp_path: pathlib.Path) -> None:
    from scripts.perzeptive_schranke import pruefe_hoerbeleg

    ok, status = pruefe_hoerbeleg(None, "d3")
    assert not ok and "fehlt" in status

    beleg = tmp_path / "hb.json"
    daten = {"kanal": "d3", "n": 6, "kandidat": 6, "bestand": 0, "signifikant": True, "richtung": "kandidat"}
    beleg.write_text(json.dumps(daten), encoding="utf-8")
    assert not pruefe_hoerbeleg(beleg, "andere")[0]  # Kanal-Mismatch

    daten["kanal"] = "d3"
    daten["n"] = 5
    beleg.write_text(json.dumps(daten), encoding="utf-8")
    assert not pruefe_hoerbeleg(beleg, "d3")[0]  # nicht entscheidungsreif (n < 6)

    daten["n"] = 6
    daten["richtung"] = "bestand"
    beleg.write_text(json.dumps(daten), encoding="utf-8")
    assert not pruefe_hoerbeleg(beleg, "d3")[0]  # Richtung gegen den Kandidaten

    daten["richtung"] = "kandidat"
    daten["signifikant"] = False
    beleg.write_text(json.dumps(daten), encoding="utf-8")
    assert not pruefe_hoerbeleg(beleg, "d3")[0]  # nicht signifikant

    daten["signifikant"] = True
    daten.pop("gegenprobe", None)
    beleg.write_text(json.dumps(daten), encoding="utf-8")
    ok_gp, status_gp = pruefe_hoerbeleg(beleg, "d3")
    assert not ok_gp and "Gegenprobe fehlt" in status_gp  # D-K3-161: Pflichtfeld

    daten["gegenprobe"] = {"n": 5, "kandidat": 5, "bestand": 0, "signifikant": True, "richtung": "kandidat"}
    beleg.write_text(json.dumps(daten), encoding="utf-8")
    assert not pruefe_hoerbeleg(beleg, "d3")[0]  # Gegenprobe nicht entscheidungsreif (n < 6)

    daten["gegenprobe"] = {"n": 6, "kandidat": 0, "bestand": 6, "signifikant": True, "richtung": "bestand"}
    beleg.write_text(json.dumps(daten), encoding="utf-8")
    assert not pruefe_hoerbeleg(beleg, "d3")[0]  # Gegenprobe Richtung Bestand
