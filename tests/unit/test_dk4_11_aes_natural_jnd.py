"""§0b / D-K4-11: AES_natural_music-JND-Überführung — Pfad-Filter, JND, Determinismus.

Pins für `scripts/erstelle_aes_natural_jnd_bt_paare.py` (JND ≥ 0,5,
Production_Quality, nur MUSDB18-Stems mit lokalem Pendant).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest


def _schreibe_jsonl(tmp_path: Path, n: int = 40) -> Path:
    import numpy as np
    import soundfile as sf

    jl = tmp_path / "AES_natural_music.jsonl"
    zeilen = []
    for k in range(n):
        wert = 1.0 + 0.1 * k  # 1,0 … 4,9
        stem = tmp_path / "test" / f"track{k}" / "bass.wav"
        stem.parent.mkdir(parents=True, exist_ok=True)
        sf.write(stem, np.zeros(16000, dtype=np.float32), 16000, subtype="PCM_16")
        zeilen.append(
            json.dumps(
                {
                    "data_path": f"/your_path/MUSDB18/test/track{k}/bass.wav",
                    "Production_Quality": [wert] * 10,
                }
            )
        )
    # Ein Item ohne lokales Pendant (MusicCaps-Muster) muss entfallen.
    zeilen.append(
        json.dumps(
            {
                "data_path": "/your_path/MusicCaps/xyz.wav",
                "Production_Quality": [9.0] * 10,
            }
        )
    )
    jl.write_text("\n".join(zeilen) + "\n", encoding="utf-8")
    return jl


def test_aes_pfad_filter_und_determinismus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import scripts.erstelle_aes_natural_jnd_bt_paare as mod

    jl = _schreibe_jsonl(tmp_path)
    monkeypatch.setattr(mod, "AES_JSONL", jl)
    monkeypatch.setattr(mod, "MUSDB_TEST", tmp_path / "test")
    monkeypatch.setattr(mod, "SEG_DIR", tmp_path / "seg")

    assert len(mod._lade_items()) == 40  # MusicCaps-Item entfällt deterministisch

    a, b = tmp_path / "a.json", tmp_path / "b.json"
    assert mod.main(["--max-paare", "60", "--ausgang", str(a)]) == 0
    assert mod.main(["--max-paare", "60", "--ausgang", str(b)]) == 0
    ma = json.loads(a.read_text(encoding="utf-8"))
    mb = json.loads(b.read_text(encoding="utf-8"))
    assert ma["pairs"] == mb["pairs"]  # §G5 (GEBOTE.md)
    assert 0.35 <= ma["choice_a_anteil"] <= 0.65
    for p in ma["pairs"]:
        assert abs(p["mos_a"] - p["mos_b"]) >= 0.5
        assert (p["choice"] == "A") == (p["mos_a"] > p["mos_b"])
        assert Path(p["a"]).is_file() and Path(p["b"]).is_file()


def test_aes_guard_fail_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Anti-Entartungs-Guard: 1 Paar ⇒ A-Anteil 0 oder 1 ⇒ Exit 1."""
    import scripts.erstelle_aes_natural_jnd_bt_paare as mod

    jl = _schreibe_jsonl(tmp_path)
    monkeypatch.setattr(mod, "AES_JSONL", jl)
    monkeypatch.setattr(mod, "MUSDB_TEST", tmp_path / "test")
    monkeypatch.setattr(mod, "SEG_DIR", tmp_path / "seg")
    ziel = tmp_path / "entartet.json"
    assert mod.main(["--max-paare", "1", "--ausgang", str(ziel)]) == 1
    assert not ziel.is_file()
