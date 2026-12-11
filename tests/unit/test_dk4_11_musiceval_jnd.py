"""§0b / D-K4-11: MusicEval-JND-Überführung — Determinismus, JND, Balancierung.

Pins für `scripts/erstelle_musiceval_jnd_bt_paare.py` (JND ≥ 0,5 laut
Register-Design „MusicEval nur mit JND-Differenzschwelle“).
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf


def _synth_audio(sr: int = 16000, sek: float = 1.0) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.zeros(int(sr * sek), dtype=np.float32), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


@pytest.fixture
def synth_items() -> list:
    # 40 Items, MOS 1,0…4,9 — JND-Paare sicher vorhanden.
    return [(_synth_audio(), 1.0 + 0.1 * k, k) for k in range(40)]


def test_musiceval_jnd_deterministisch_und_balanciert(monkeypatch, tmp_path, synth_items) -> None:
    import scripts.erstelle_musiceval_jnd_bt_paare as mod

    monkeypatch.setattr(mod, "_lade_items", lambda: synth_items)
    monkeypatch.setattr(mod, "SEG_DIR", tmp_path / "seg")
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    assert mod.main(["--max-paare", "60", "--ausgang", str(a)]) == 0
    assert mod.main(["--max-paare", "60", "--ausgang", str(b)]) == 0

    ma = json.loads(a.read_text(encoding="utf-8"))
    mb = json.loads(b.read_text(encoding="utf-8"))
    assert ma["pairs"] == mb["pairs"]  # §G5 (GEBOTE.md): gleicher Seed ⇒ identisch
    assert 0.35 <= ma["choice_a_anteil"] <= 0.65  # Anti-Entartung
    for p in ma["pairs"]:
        assert abs(p["mos_a"] - p["mos_b"]) >= 0.5  # JND-Schwelle eingehalten
        # choice muss zur MOS-Seite passen (a_besser ⇔ mos_a > mos_b)
        assert (p["choice"] == "A") == (p["mos_a"] > p["mos_b"])
        assert Path(p["a"]).is_file() and Path(p["b"]).is_file()


def test_musiceval_jnd_guard_fail_closed(monkeypatch, tmp_path, synth_items) -> None:
    """Anti-Entartungs-Guard: ein Satz, der zwangsläufig einseitig wird, bricht ab."""
    import scripts.erstelle_musiceval_jnd_bt_paare as mod

    # Nur ein Item-Paar — Seed-Balancierung kann die A-Seite nicht ausgleichen,
    # wenn alle JND-Differenzen dieselbe Richtung haben und der Satz zu klein ist:
    # Guard prüft 0,35–0,65 ⇒ bei 1 Paar ist der Anteil 0 oder 1 ⇒ Exit 1.
    monkeypatch.setattr(mod, "_lade_items", lambda: [synth_items[0], synth_items[10]])
    monkeypatch.setattr(mod, "SEG_DIR", tmp_path / "seg")
    ziel = tmp_path / "entartet.json"
    rc = mod.main(["--max-paare", "1", "--ausgang", str(ziel)])
    assert rc == 1
    assert not ziel.is_file()
