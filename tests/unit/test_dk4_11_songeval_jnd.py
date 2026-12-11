"""§0b / D-K4-11: SongEval-JND-Überführung — Determinismus, JND, Balancierung.

Pins für `scripts/erstelle_songeval_jnd_bt_paare.py` (JND ≥ 0,5 laut
Register-Design „SongEval nur mit JND-Differenzschwelle“).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest


def _schreibe_meta(tmp_path: Path, n: int = 40) -> Path:
    import io

    import numpy as np
    import soundfile as sf

    meta = tmp_path / "metadata.jsonl"
    zeilen = []
    for k in range(n):
        wert = 1.0 + 0.1 * k  # 1,0 … 4,9
        pfad = tmp_path / "mp3" / f"{k}.wav"
        pfad.parent.mkdir(parents=True, exist_ok=True)
        sf.write(pfad, np.zeros(16000, dtype=np.float32), 16000, subtype="PCM_16")
        ann = [
            {"annotator": "a01", "Clarity": wert, "Naturalness": wert},
            {"annotator": "a02", "Clarity": wert, "Naturalness": wert},
        ]
        zeilen.append(json.dumps({"file_name": f"mp3/{k}.wav", "annotation": ann}))
    meta.write_text("\n".join(zeilen) + "\n", encoding="utf-8")
    return meta


def test_songeval_jnd_deterministisch_und_balanciert(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import scripts.erstelle_songeval_jnd_bt_paare as mod

    meta = _schreibe_meta(tmp_path)
    monkeypatch.setattr(mod, "SONGEVAL_META", meta)
    monkeypatch.setattr(mod, "SONGEVAL_DATA", tmp_path)
    monkeypatch.setattr(mod, "SEG_DIR", tmp_path / "seg")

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


def test_songeval_jnd_guard_fail_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Anti-Entartungs-Guard: 1 Paar ⇒ A-Anteil 0 oder 1 ⇒ Exit 1."""
    import scripts.erstelle_songeval_jnd_bt_paare as mod

    meta = _schreibe_meta(tmp_path, n=40)  # 40 Items ⇒ JND-Paare vorhanden
    monkeypatch.setattr(mod, "SONGEVAL_META", meta)
    monkeypatch.setattr(mod, "SONGEVAL_DATA", tmp_path)
    monkeypatch.setattr(mod, "SEG_DIR", tmp_path / "seg")
    ziel = tmp_path / "entartet.json"
    assert mod.main(["--max-paare", "1", "--ausgang", str(ziel)]) == 1
    assert not ziel.is_file()
