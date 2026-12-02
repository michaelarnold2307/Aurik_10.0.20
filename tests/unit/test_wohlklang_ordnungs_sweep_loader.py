"""Regression-Pins für ``scripts/wohlklang_ordnungs_sweep.lade_wav_mono``.

Befund 2026-12-01 (§F-Kollaps): Die frühere Inline-Ladelogik des Sweeps
konvertierte int16-Rohwerte VOR der Skalen-Prüfung nach float32
(``np.asarray(roh[1], np.float32)``) — der Folge-Check
``d.dtype != np.float32`` war danach immer False, die /32768-Normierung
lief nie. Die Pipeline bekam ein ±32000-Signal, jede Probe galt als
Clipping (Schwelle 0.99), der ReparaturDenker interpolierte das GESAMTE
Signal zu Rampen (Dekorrelation rms 0.55, peak 1.0) → Voll-Rollbacks
und für die Hör-Instanz verzerrte Kandidaten.

Diese Tests pinnten die Defektklasse (analog zum Generator-Pin in
``test_wo_ordnung_hoerpaare.py``): Integer-Samples werden VOR der
float32-Konvertierung auf ±1 normiert; float32 bleibt Pass-Through;
Stereo wird auf Mono gemischt; das Fenster schneidet aus der Mitte.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.wohlklang_ordnungs_sweep import lade_wav_mono


@pytest.fixture()
def _schreibe_wav(tmp_path):
    def _schreibe(daten, sr=48000):
        pfad = tmp_path / "t.wav"
        wavfile.write(str(pfad), sr, np.asarray(daten))
        return pfad

    return _schreibe


def test_int16_wird_vor_konvertierung_normiert(_schreibe_wav):
    roh = np.array([0, 16384, -16384, 32767, -32768], dtype=np.int16)
    pfad = _schreibe_wav(roh)
    sr, d = lade_wav_mono(pfad)
    assert sr == 48000
    assert d.dtype == np.float32
    assert np.allclose(d, roh.astype(np.float64) / 32768.0, atol=1e-6)
    assert float(np.abs(d).max()) > 0.5  # Skala wirklich normiert, nicht geclippt


def test_int32_wird_auf_fp32_normiert(_schreibe_wav):
    roh = np.array([0, 1073741824], dtype=np.int32)
    pfad = _schreibe_wav(roh)
    _, d = lade_wav_mono(pfad)
    assert np.allclose(d, [0.0, 0.5], atol=1e-6)


def test_float32_bleibt_pass_through(_schreibe_wav):
    roh = np.array([0.0, 0.5, -0.25], dtype=np.float32)
    pfad = _schreibe_wav(roh)
    _, d = lade_wav_mono(pfad)
    assert np.allclose(d, roh, atol=1e-6)


def test_stereo_wird_auf_mono_gemischt(_schreibe_wav):
    roh = np.array([[16384, 16384], [0, 0]], dtype=np.int16)
    pfad = _schreibe_wav(roh)
    _, d = lade_wav_mono(pfad)
    assert d.shape == (2,)
    assert np.allclose(d, [0.5, 0.0], atol=1e-6)


def test_fenster_schneidet_aus_der_mitte(_schreibe_wav):
    roh = (np.arange(48000 * 2, dtype=np.int64) % 30000).astype(np.int16)
    pfad = _schreibe_wav(roh, sr=48000)
    _, d = lade_wav_mono(pfad, fenster_s=1.0)
    assert len(d) == 48000
    start = len(roh) // 2
    assert np.allclose(d, roh[start : start + 48000].astype(np.float64) / 32768.0, atol=1e-6)
