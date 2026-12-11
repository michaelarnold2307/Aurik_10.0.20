"""Vertragstests D-K4-11 Schritt 1 — Anti-Entartung des Preference-Paarsatzes.

Befund (2026-12-09, Worker-Analyse): der 149-Paar-Erstbeleg war richtungsfest
(A=Original-Rolle, 88 % A) — die Content-Rolle hing an der a/b-Position.
Gegenmaßnahmen: (1) deterministische Seiten-Balancierung IM Manifest
(abwechselnde Zuordnung über die schaden_vs_restauriert-Paare, kein RNG,
§G5 (copilot-instructions.md); Seed-42-Münzwurf ergab 33,3 % < 35 % und
löste den Guard aus) + Rollen-Metadatum je Paar, (2) Anti-Entartungs-
Guard im Generator (Seiten-Balance 35–65 %, fail-closed Exit 1) und im
Trainer (Mehrheits-Gewinner > 70 % ⇒ Exit 3), (3) `random_state=42` im
BT-Kopf (vorher None — nicht-deterministisch).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest


def _monkey_schaden_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Legt einen Mini-`data/schadens_proben/`-Bestand an und pinnt die Pfade."""
    import scripts.erstelle_balancierte_pref_paare as mod

    schaden = tmp_path / "schadens_proben"
    schaden.mkdir()
    for stamm, rezept in (("T1", "vinyl"), ("T2", "kassette")):
        (schaden / f"{stamm} ({rezept}).wav").write_bytes(b"x")
        (schaden / f"{stamm} ({rezept})_restauriert.wav").write_bytes(b"y")
    monkeypatch.setattr(mod, "SCHADEN_DIR", schaden)
    monkeypatch.setattr(mod, "OUT", tmp_path / "paare.jsonl")


def test_generator_rollen_und_seiten_balance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Jedes Paar trägt a_rolle/b_rolle; die restauriert-Rolle ist über beide
    Seiten verteilt (deterministische Balancierung, Guard grün)."""
    import scripts.erstelle_balancierte_pref_paare as mod

    _monkey_schaden_dir(tmp_path, monkeypatch)
    assert mod.main([]) == 0
    paare = [json.loads(l) for l in (tmp_path / "paare.jsonl").read_text().splitlines()]
    assert len(paare) == 2
    for p in paare:
        assert p["a_rolle"] in {"schaden", "restauriert", "vinyl", "kassette"}
        assert p["b_rolle"] in {"schaden", "restauriert", "vinyl", "kassette"}
        assert (p["a_rolle"], p["b_rolle"]) != (p["b_rolle"], p["a_rolle"]) or p["a_rolle"] == p["b_rolle"]
    n_rest_unter_a = sum(1 for p in paare if p["a_rolle"] == "restauriert")
    assert 0.35 <= n_rest_unter_a / len(paare) <= 0.65


def test_generator_determinismus_zweitlauf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Zwei Läufe erzeugen byte-identische Manifeste (§G5 (GEBOTE.md))."""
    import scripts.erstelle_balancierte_pref_paare as mod

    _monkey_schaden_dir(tmp_path, monkeypatch)
    assert mod.main([]) == 0
    erste = (tmp_path / "paare.jsonl").read_bytes()
    assert mod.main([]) == 0
    zweite = (tmp_path / "paare.jsonl").read_bytes()
    assert erste == zweite


def test_generator_balance_regel_deterministisch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Abwechselnde Zuordnung: bei 2 schaden_vs_restauriert-Paaren wird genau
    eines getauscht (restauriert 1/2 = 50 % unter a), zweitlauf-identisch."""
    import scripts.erstelle_balancierte_pref_paare as mod

    _monkey_schaden_dir(tmp_path, monkeypatch)
    assert mod.main([]) == 0
    paare = [json.loads(l) for l in (tmp_path / "paare.jsonl").read_text().splitlines()]
    rollen_a = [p["a_rolle"] for p in paare]
    assert sorted(rollen_a) == ["restauriert", "schaden"]
    src = Path(mod.__file__).read_text(encoding="utf-8")
    assert "0.35 <= anteil <= 0.65" in src  # Guard bleibt fail-closed verdrahtet


def test_trainer_random_state_und_guard_pins() -> None:
    """Quelltext-Pins: expliziter random_state=42 und der fail-closed-Guard
    (Mehrheits-Gewinner > 70 % ⇒ Exit 3) sind verdrahtet."""
    import scripts.train_preference_orakel as mod

    src = Path(mod.__file__).read_text(encoding="utf-8")
    assert "random_state=42" in src
    assert "mehrheits_anteil > 0.70" in src
    assert "return 3" in src
    assert "Paarsatz entartet" in src


def test_loader_pref_rollen_mapping(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """hoersitzung-Loader: schaden_vs_restauriert mappt bestand/kandidat über
    a_rolle/b_rolle (auch bei vertauschter a-Seite); rezept_kontrast nutzt die
    Manifest-Reihenfolge (bestand=a, kandidat=b)."""
    import scripts.hoersitzung as hs

    manifest = tmp_path / "pref.jsonl"
    schaden = tmp_path / "s.wav"
    rest = tmp_path / "r.wav"
    k_a = tmp_path / "ka.wav"
    k_b = tmp_path / "kb.wav"
    manifest.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "bal-001",
                        "klasse": "schaden_vs_restauriert",
                        "titel": "T",
                        "a": str(rest),
                        "b": str(schaden),
                        "a_rolle": "restauriert",
                        "b_rolle": "schaden",
                    }
                ),
                json.dumps(
                    {
                        "id": "bal-002",
                        "klasse": "rezept_kontrast",
                        "titel": "T",
                        "a": str(k_a),
                        "b": str(k_b),
                        "a_rolle": "mp3_128",
                        "b_rolle": "vinyl",
                    }
                ),
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(hs, "PREF_MANIFEST", manifest)
    block = hs._lade_pref_balanciert()
    assert block is not None and block.id == "pref_balanciert"
    assert len(block.paare) == 2
    assert block.paare[0].bestand == schaden
    assert block.paare[0].kandidat == rest
    assert block.paare[1].bestand == k_a
    assert block.paare[1].kandidat == k_b


def test_loader_pref_rolle_fehlt_abbruch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail-closed: schaden_vs_restauriert-Paar ohne 'restauriert'-Rolle wirft."""
    import scripts.hoersitzung as hs

    manifest = tmp_path / "pref.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "id": "bal-001",
                "klasse": "schaden_vs_restauriert",
                "titel": "T",
                "a": str(tmp_path / "s.wav"),
                "b": str(tmp_path / "r.wav"),
                "a_rolle": "schaden",
                "b_rolle": "schaden",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(hs, "PREF_MANIFEST", manifest)
    with pytest.raises(ValueError):
        hs._lade_pref_balanciert()


def test_loader_dither_powr_rollen_mapping(tmp_path: Path) -> None:
    """Dither-Loader (D-K3-134): A=bestand_powr → bestand=A-Datei, kandidat=B-Datei."""
    import scripts.hoersitzung as hs

    ordner = tmp_path / "dither_powr"
    ordner.mkdir()
    (ordner / "T_A.wav").write_bytes(b"a")
    (ordner / "T_B.wav").write_bytes(b"b")
    (ordner / "schluessel.json").write_text('{"T": "A=bestand_powr"}', encoding="utf-8")
    block = hs._lade_dither_powr(tmp_path)
    assert block is not None and block.id == "dither_powr"
    assert len(block.paare) == 1
    assert block.paare[0].bestand.name == "T_A.wav"
    assert block.paare[0].kandidat.name == "T_B.wav"


def test_loader_dither_powr_unbekannter_schluessel_wirft(tmp_path: Path) -> None:
    """Fail-closed: unbekannte Dither-Schlüssel-Zuordnung wirft."""
    import scripts.hoersitzung as hs

    ordner = tmp_path / "dither_powr"
    ordner.mkdir()
    (ordner / "T_A.wav").write_bytes(b"a")
    (ordner / "T_B.wav").write_bytes(b"b")
    (ordner / "schluessel.json").write_text('{"T": "A=flag_an"}', encoding="utf-8")
    with pytest.raises(ValueError):
        hs._lade_dither_powr(tmp_path)


def test_titel_aus_aime_gruppiert_ueber_track() -> None:
    """D-K4-11 AIME-Überführung: GroupKFold gruppiert über den TRACK,
    nicht über das 10-s-Fenster (ex-ante-Holdout gegen Track-Leckage)."""
    from scripts.train_preference_orakel import _titel_aus

    assert _titel_aus("aime_t05331__000053__000103.wav") == "aime_t05331"
    assert _titel_aus("aime_t00009__000000__000010.wav") == "aime_t00009"


def test_titel_aus_bestehende_varianten_unveraendert() -> None:
    """Regressions-Schutz: die bestehende Varianten-Kürzung bleibt intakt."""
    from scripts.train_preference_orakel import _titel_aus

    assert _titel_aus("/x/Elke__bandlimit.wav") == "Elke"
    assert _titel_aus("/x/Titel__rausch.wav") == "Titel"
    assert _titel_aus("/x/Titel__saettigung.wav") == "Titel"
    assert _titel_aus("/x/Elke.wav") == "Elke.wav"


def test_aime_norm_id_fuenfstellig() -> None:
    """Survey-int-IDs (9…6494) → 5-stellige Audio-IDs mit führenden Nullen."""
    import importlib

    skript = importlib.import_module("scripts.erstelle_aime_bt_paare")
    assert skript._norm_id("5331") == "05331"
    assert skript._norm_id(9) == "00009"
    assert skript._norm_id("06494") == "06494"


def test_baseline_max_paare_deterministisches_subset(monkeypatch, tmp_path: Path) -> None:
    """`--baseline-max-paare N`: die musik_mos-Baseline misst exakt die ersten
    N Paare in Manifest-Reihenfolge (§G5 (GEBOTE.md), kein RNG) — Subset-Betrieb schützt
    vor ~1 Tag CPU auf 7.788 Paaren."""
    import scripts.train_preference_orakel as tr

    aufrufe: list[str] = []

    def _fake_mos(pfad):
        aufrufe.append(str(pfad))
        return 4.0 if len(aufrufe) % 2 == 1 else 5.0  # abwechselnd ≠ je Paar

    monkeypatch.setattr(tr, "_mos_fuer", _fake_mos)
    monkeypatch.setattr(tr, "_embedding_fuer", lambda pfad: np.zeros(1024, dtype=np.float32))

    n = 24
    daten = tmp_path / "t"
    daten.mkdir()
    for i in range(n):
        (daten / f"{i}a.wav").write_bytes(b"RIFF")
        (daten / f"{i}b.wav").write_bytes(b"RIFF")
    manifest = {
        "pairs": [
            {"a": str(daten / f"{i}a.wav"), "b": str(daten / f"{i}b.wav"), "choice": "A" if i % 2 == 0 else "B"}
            for i in range(n)
        ]
    }
    man = tmp_path / "urteile.json"
    man.write_text(json.dumps(manifest), encoding="utf-8")
    aus = tmp_path / "befund.json"
    rc = tr.main(["--urteile", str(man), "--ausgang", str(aus), "--baseline-max-paare", "8", "--folds", "2"])
    assert rc in (0, 3)  # Guard-Grenzen sind hier nicht der Testgegenstand
    # Exakt die ersten 8 Paare × 2 Seiten wurden gemessen.
    erwartet = [str(daten / f"{i}{s}.wav") for i in range(8) for s in ("a", "b")]
    assert aufrufe == erwartet
    d = json.loads(aus.read_text(encoding="utf-8"))
    assert d["baseline_mos_proxy"]["max_paare"] == 8
    assert d["baseline_mos_proxy"]["n"] == 8


def test_aime_fenster_passt_kurzer_track() -> None:
    """Survey-Anomalie: 0–10-s-Fenster auf einem 3,84-s-Track passt nicht
    ⇒ deterministische Verwerfung (Fehlerquote-Schranke im main, D-K4-11)."""
    import importlib

    skript = importlib.import_module("scripts.erstelle_aime_bt_paare")
    assert skript._fenster_passt(int(3.84 * 48000), 0, 10, 48000) is False
    assert skript._fenster_passt(int(30 * 48000), 0, 10, 48000) is True
    assert skript._fenster_passt(int(30 * 48000), 0, 30, 48000) is True
