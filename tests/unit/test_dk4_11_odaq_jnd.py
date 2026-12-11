"""§0b / D-K4-11: ODAQ-JND-Überführung — Musik-Filter, JND, Content-Gleichheit.

Pins für `scripts/erstelle_odaq_jnd_bt_paare.py`. Betreiber-Vorgabe
„Kein Speech trainieren“ (2026-12-10): Sprach-/Sprach-Musik-Trials sind
hart ausgeschlossen (fail-closed).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest


def test_musik_filter_schliesst_speech_hart_aus() -> None:
    import scripts.erstelle_odaq_jnd_bt_paare as mod

    assert mod._ist_musik("DE_Meridian_remix1_LD3") is True
    assert mod._ist_musik("DE_female_speech_music_1_LD0") is False
    assert mod._ist_musik("SH_AmateurOnPurpose") is False
    assert mod._ist_musik("SH20_MS") is False


def test_speech_muster_im_manifest_dokumentiert() -> None:
    import scripts.erstelle_odaq_jnd_bt_paare as mod

    # Jedes SPEECH_MUSTER muss tatsächlich in den ausgeschlossenen Trials
    # vorkommen (der Ausschluss darf nie ins Leere laufen).
    for muster in mod.SPEECH_MUSTER:
        assert any(muster in t for t in mod.MUSIK_TRIALS) is False


def test_manifest_paare_content_gleich_und_jnd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Synthetischer Smoke: Paare nur INNERHALB eines Trials, |Δ| ≥ JND,
    Seiten balanciert, deterministisch (Seed 42 ⇒ identisch)."""
    import scripts.erstelle_odaq_jnd_bt_paare as mod

    scores = {
        ("T1", "reference.wav"): [100.0, 100.0],
        ("T1", "sysA.wav"): [40.0, 44.0],
        ("T1", "sysB.wav"): [90.0, 86.0],
        ("T2", "reference.wav"): [100.0, 100.0],
        ("T2", "sysA.wav"): [20.0, 24.0],
        ("T2", "sysB.wav"): [80.0, 76.0],
    }
    monkeypatch.setattr(mod, "_lade_scores", lambda: scores)
    monkeypatch.setattr(mod, "MUSIK_TRIALS", ("T1", "T2"))
    monkeypatch.setattr(mod, "SEG_DIR", tmp_path / "seg")
    monkeypatch.setattr(mod, "RAW_DIR", tmp_path / "raw")

    import numpy as np
    import soundfile as sf

    for trial in ("T1", "T2"):
        (tmp_path / "raw" / trial).mkdir(parents=True)
        for f in ("reference.wav", "sysA.wav", "sysB.wav"):
            sf.write(
                tmp_path / "raw" / trial / f,
                np.zeros(16000, dtype=np.float32),
                16000,
                subtype="PCM_16",
            )

    a, b = tmp_path / "a.json", tmp_path / "b.json"
    assert mod.main(["--ausgang", str(a)]) == 0
    assert mod.main(["--ausgang", str(b)]) == 0
    ma = json.loads(a.read_text(encoding="utf-8"))
    mb = json.loads(b.read_text(encoding="utf-8"))
    assert ma["pairs"] == mb["pairs"]  # §G5 (GEBOTE.md)
    assert 0.35 <= ma["choice_a_anteil"] <= 0.65
    for p in ma["pairs"]:
        trial = p["trial"]
        a_name = Path(p["a"]).name
        b_name = Path(p["b"]).name
        # Content-Gleichheit: beide Segmente stammen aus demselben Trial.
        assert a_name.startswith(f"odaq_{trial}__")
        assert b_name.startswith(f"odaq_{trial}__")
        # JND: die mittleren Scores der beiden Systeme liegen ≥ 10 auseinander.
        sys_a = a_name.split("__", 1)[1]
        sys_b = b_name.split("__", 1)[1]
        mean_a = float(np.mean(scores[(trial, sys_a)]))
        mean_b = float(np.mean(scores[(trial, sys_b)]))
        assert abs(mean_a - mean_b) >= 10.0
        # choice konsistent zur Score-Seite.
        assert (p["choice"] == "A") == (mean_a > mean_b)
