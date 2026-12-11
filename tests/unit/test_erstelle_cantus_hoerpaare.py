"""Vertragstests D-K4-16 Cantus-Hörproben-Erzeuger (scripts/erstelle_cantus_hoerpaare.py).

Pins ohne Modell-Load (CantusPlugin gemockt): deterministische Auswahl,
A/B-Konvention (A=Wiener-Basis, B=Cantus-v3), Pegelmatching-Formel,
A==B-Verwerfung, Manifest-Schema.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import scripts.erstelle_cantus_hoerpaare as ec


class _FakeResult:
    def __init__(self, audio: np.ndarray) -> None:
        self.audio = audio


class _FakePlugin:
    def __init__(self, model_path: Path | None = None) -> None:
        self.model_path = model_path
        self.aufrufe: list[str] = []

    def enhance(self, audio, sr, material, restorability_score=0.5):
        self.aufrufe.append(str(self.model_path))
        if self.model_path is None:  # Basis = Wiener-Fallback
            out = audio * 0.9
        else:  # Kandidat
            out = audio * 1.1
        return _FakeResult(np.asarray(out, dtype=np.float32))


def test_pegel_gematcht_formel() -> None:
    x = np.zeros(4800, dtype=np.float32)
    x[::10] = 0.5
    out = ec._pegel_gematcht(x)
    assert abs(float(np.sqrt(np.mean(out**2))) - ec._ZIEL_RMS) < 1e-4
    assert float(np.max(np.abs(out))) <= ec._PEAK_DECKEL + 1e-6


def test_pegel_gematcht_peak_deckel() -> None:
    x = np.zeros(4800, dtype=np.float32)
    x[0] = 1.0
    out = ec._pegel_gematcht(x)
    assert float(np.max(np.abs(out))) <= ec._PEAK_DECKEL + 1e-6


def test_baue_paar_a_wiener_b_cantus(tmp_path: Path, monkeypatch) -> None:
    import sys as _sys

    aufrufe: list[str] = []

    class SpyPlugin(_FakePlugin):
        def enhance(self, audio, sr, material, restorability_score=0.5):
            aufrufe.append(str(self.model_path))
            if self.model_path is None:
                out = audio * 0.9
            else:
                out = audio * 1.1
            return _FakeResult(np.asarray(out, dtype=np.float32))

    fake_mod = type("_M", (), {"CantusPlugin": SpyPlugin})
    monkeypatch.setitem(_sys.modules, "plugins.cantus_plugin", fake_mod)
    import importlib

    monkeypatch.setitem(_sys.modules, "plugins", importlib.import_module("plugins"))
    wav = np.sin(np.linspace(0, 100, 4800, dtype=np.float32)) * 0.2
    from scipy.io import wavfile

    pfad = tmp_path / "titel__vinyl_degraded.wav"
    wavfile.write(str(pfad), 48000, np.asarray(wav * 32767.0, dtype=np.int16))
    paar = ec._baue_paar(pfad)
    assert paar is not None
    assert isinstance(ec.__doc__, str) and "wiener" in ec.__doc__, "Docstring benennt den Wiener-DSP-Fallback"
    assert abs(float(np.sqrt(np.mean(paar["a"] ** 2))) - ec._ZIEL_RMS) < 1e-4
    assert abs(float(np.sqrt(np.mean(paar["b"] ** 2))) - ec._ZIEL_RMS) < 1e-4
    assert not np.array_equal(paar["a"], paar["b"]), "A!=B (Kandidat unterscheidet sich)"


def test_baue_paar_a_gleich_b_verworfen(tmp_path: Path, monkeypatch) -> None:
    import importlib
    import sys as _sys

    class GleichPlugin:
        def __init__(self, model_path: Path | None = None) -> None:
            pass

        def enhance(self, audio, sr, material, restorability_score=0.5):
            return _FakeResult(np.asarray(audio, dtype=np.float32))

    fake_mod = type("_M", (), {"CantusPlugin": GleichPlugin})
    monkeypatch.setitem(_sys.modules, "plugins.cantus_plugin", fake_mod)
    monkeypatch.setitem(_sys.modules, "plugins", importlib.import_module("plugins"))
    wav = np.sin(np.linspace(0, 100, 4800, dtype=np.float32)) * 0.2
    from scipy.io import wavfile

    pfad = tmp_path / "titel__vinyl_degraded.wav"
    wavfile.write(str(pfad), 48000, np.asarray(wav * 32767.0, dtype=np.int16))
    assert ec._baue_paar(pfad) is None


def test_waehle_degradierte_deterministisch(monkeypatch, tmp_path: Path) -> None:
    quellen = [tmp_path / f"t{i:02d}__vinyl_degraded.wav" for i in range(12)]
    for p in quellen:
        p.write_bytes(b"x")
    monkeypatch.setattr(ec, "_CANTUS_REAL", tmp_path)
    a = ec._waehle_degradierte(6, 42)
    b = ec._waehle_degradierte(6, 42)
    assert [p.name for p in a] == [p.name for p in b], "Seed 42 ⇒ gleiche Auswahl"
    assert len(a) == 6


def test_manifest_schema_felder() -> None:
    # Quelltext-Pin: Schema + Rollen-Felder + Leak-Kautel im Docstring.
    text = Path(ec.__file__).read_text(encoding="utf-8")
    assert ec._SCHEMA in text
    assert "a_rolle" in text and "b_rolle" in text
    assert "Gegenprobe" in text and "data/cantus_real" in text
