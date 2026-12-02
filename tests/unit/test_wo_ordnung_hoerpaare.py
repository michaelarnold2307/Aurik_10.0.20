"""Vertragstests: §5b.4-Hoerpaar-Generator (erstelle_wo_ordnung_hoerpaare.py).

Pinnt die Defektklasse vom 28./29.11.: `np.asarray(x, np.float32)` VOR der
Skalen-Pruefung liess die /32768-Normierung nie laufen; `np.clip` schnitt
Roh-int16-Werte auf ±1 — die Hoer-Instanz hoerte Rechteckwellen
(477.000/480.000 Samples > 0,97, Befund 2026-11-29).
"""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from scripts.erstelle_wo_ordnung_hoerpaare import (
    lade_mono_pcm,
    p25,
    schreibe_float32_pcm,
)


def _tmp() -> str:
    return tempfile.mkdtemp(prefix="wo_hoerpaare_test_")


def test_int16_wird_normiert_kein_clip():
    """Die Kern-Defektklasse: int16 muss auf [-1,1] normiert werden (peak <= 1)."""
    d = _tmp()
    pfad = os.path.join(d, "int16.wav")
    rng = np.random.default_rng(42)
    roh = (rng.uniform(-0.9, 0.9, 4800) * 32767).astype(np.int16)
    wavfile.write(pfad, 48000, roh)
    x, sr = lade_mono_pcm(pfad)
    assert sr == 48000
    assert float(np.abs(x).max()) <= 1.0
    assert float(np.abs(x).max()) > 0.5  # Inhalt wirklich vorhanden (kein stiller Null-Clip)


def test_float32_passthrough_unveraendert():
    d = _tmp()
    pfad = os.path.join(d, "float.wav")
    rng = np.random.default_rng(7)
    roh = rng.uniform(-0.8, 0.8, 2400).astype(np.float32)
    wavfile.write(pfad, 48000, roh)
    x, sr = lade_mono_pcm(pfad)
    assert sr == 48000
    assert float(np.abs(x).max()) <= 0.8 + 1e-4
    assert np.allclose(x, roh, atol=1e-6)


def test_unbekannter_dtype_fail_closed():
    d = _tmp()
    pfad = os.path.join(d, "uint8.wav")
    rng = np.random.default_rng(3)
    wavfile.write(pfad, 48000, rng.integers(0, 255, 1200).astype(np.uint8))
    try:
        lade_mono_pcm(pfad)
        raise AssertionError("uint8 muss fail-closed abgelehnt werden")
    except ValueError:
        pass


def test_schreiber_lehnt_ueberlauf_ab():
    d = _tmp()
    pfad = os.path.join(d, "zu_laut.wav")
    try:
        schreibe_float32_pcm(pfad, 48000, np.full(100, 1.5, np.float32))
        raise AssertionError("|x|>1 muss fail-closed abgelehnt werden")
    except SystemExit:
        pass
    assert not os.path.isfile(pfad)


def test_schreiber_erzeugt_keinen_clip():
    d = _tmp()
    pfad = os.path.join(d, "ok.wav")
    rng = np.random.default_rng(11)
    schreibe_float32_pcm(pfad, 48000, rng.uniform(-0.95, 0.95, 4800).astype(np.float32))
    _, roh = wavfile.read(pfad)
    assert float(np.abs(roh).max()) <= 0.95 + 1e-4


def test_p25_gain_invariant_und_stabil():
    rng = np.random.default_rng(5)
    x = rng.uniform(-1.0, 1.0, 48000).astype(np.float32)
    p1 = p25(x)
    p2 = p25(x * 0.5)
    assert abs(p1 - 2.0 * p2) < 1e-5
