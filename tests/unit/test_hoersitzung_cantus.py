"""Vertragstests D-K4-16 Cantus-Blöcke in scripts/hoersitzung.py.

Pins ohne Audio-Modelle: _lade_cantus lädt A=wiener_basis/B=cantus_v3-Paare
aus dem Erzeuger-Layout, Rollen-Verletzung ist fail-closed (ValueError),
lade_bloecke integriert cantus + cantus_gegenprobe, und der Hoerbeleg-Kanal
ist "cantus" (verify_cantus_gate prüft kanal == "cantus").
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import scripts.hoersitzung as hs


def _paar_ordner(proben: Path, unterordner: str, stamm: str, a_rolle: str = "wiener_basis") -> Path:
    ordner = proben / unterordner / stamm
    ordner.mkdir(parents=True)
    (ordner / "probe01_a.wav").write_bytes(b"a")
    (ordner / "probe01_b.wav").write_bytes(b"b")
    (ordner / "manifest.jsonl").write_text(
        json.dumps(
            {
                "schema": "aurik.hoerproben_cantus/1",
                "stamm": stamm,
                "a_rolle": a_rolle,
                "b_rolle": "cantus_v3",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return ordner


def test_lade_cantus_laedt_paare(tmp_path: Path) -> None:
    _paar_ordner(tmp_path, "cantus", "Titel A")
    block = hs._lade_cantus(tmp_path, "cantus", "cantus", "B", "N")
    assert block is not None
    assert block.id == "cantus"
    assert len(block.paare) == 1
    paar = block.paare[0]
    assert paar.bestand.name == "probe01_a.wav", "A = wiener_basis = Bestand"
    assert paar.kandidat.name == "probe01_b.wav", "B = cantus_v3 = Kandidat"


def test_lade_cantus_rollen_fail_closed(tmp_path: Path) -> None:
    _paar_ordner(tmp_path, "cantus", "Titel B", a_rolle="schaden")
    with pytest.raises(ValueError, match="Rollen nicht konform"):
        hs._lade_cantus(tmp_path, "cantus", "cantus", "B", "N")


def test_lade_cantus_ohne_ordner_none(tmp_path: Path) -> None:
    assert hs._lade_cantus(tmp_path, "cantus", "cantus", "B", "N") is None


def test_lade_bloecke_integriert_cantus_und_gegenprobe(tmp_path: Path) -> None:
    _paar_ordner(tmp_path, "cantus", "Titel C")
    _paar_ordner(tmp_path, "cantus_gegenprobe", "Fremder Song")
    bloecke = hs.lade_bloecke(proben=tmp_path)
    ids = [b.id for b in bloecke]
    assert "cantus" in ids
    assert "cantus_gegenprobe" in ids
    idx_cantus = ids.index("cantus")
    assert hs._hoerbeleg_kanal("cantus") == "cantus", "Gate-Kanal ist 'cantus'"


def test_hoerbeleg_kanal_cantus() -> None:
    assert hs._hoerbeleg_kanal("cantus") == "cantus"
    assert hs._hoerbeleg_kanal("witness_d3") == "d3"


def _amtstraeger_ordner(proben: Path, kanal: str, paare: list[tuple[str, str]]) -> None:
    import json as _json

    ordner = proben / f"amtstraeger_{kanal}"
    ordner.mkdir(parents=True, exist_ok=True)
    key: dict[str, str] = {}
    for stamm, zuordnung in paare:
        (ordner / f"{stamm}_A.wav").write_bytes(b"a")
        (ordner / f"{stamm}_B.wav").write_bytes(b"b")
        key[stamm] = zuordnung
    (ordner / "schluessel.json").write_text(_json.dumps(key), encoding="utf-8")


def test_lade_amtstraeger_rollen_mapping(tmp_path: Path) -> None:
    """A=amtstraeger_aktiv ist Kandidat, A=pass_through ist Bestand; unbekannte
    Zuordnung wirft (fail-closed)."""
    kanal = "phase_12_wow_flutter_fix"
    _amtstraeger_ordner(tmp_path, kanal, [("T1", "A=amtstraeger_aktiv"), ("T2", "A=pass_through")])
    block = hs._lade_amtstraeger(tmp_path, kanal)
    assert block is not None and block.id == f"amtstraeger_{kanal}"
    assert block.paare[0].kandidat.name.endswith("_A.wav")
    assert block.paare[0].bestand.name.endswith("_B.wav")
    assert block.paare[1].bestand.name.endswith("_A.wav")
    assert block.paare[1].kandidat.name.endswith("_B.wav")


def test_lade_amtstraeger_unbekannte_zuordnung_wirft(tmp_path: Path) -> None:
    _amtstraeger_ordner(tmp_path, "phase_02_hum_removal", [("T1", "A=unbekannt")])
    import pytest as _pytest

    with _pytest.raises(ValueError):
        hs._lade_amtstraeger(tmp_path, "phase_02_hum_removal")


def test_lade_bloecke_integriert_amtstraeger(tmp_path: Path) -> None:
    _amtstraeger_ordner(tmp_path, "phase_12_wow_flutter_fix", [("T1", "A=amtstraeger_aktiv")])
    _amtstraeger_ordner(tmp_path, "phase_02_hum_removal", [("T2", "A=pass_through")])
    ids = [b.id for b in hs.lade_bloecke(proben=tmp_path)]
    assert "amtstraeger_phase_12_wow_flutter_fix" in ids
    assert "amtstraeger_phase_02_hum_removal" in ids
