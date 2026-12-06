"""Pins für den N4-Dither-Kern `powr_dither.apply_powr_dither_feedback` (D-K3-134).

Sichert den research-only-Kern (kein Produktions-Swap): Determinismus (§G5 (copilot-instructions.md)),
Kleinsignal-Gain ≥ 0,9 (N4), A-/ATH-gewichtetes Rauschen ≤ TPDF (N4),
Bit-Tiefen-Vertrag, Stereo-Trennung (Song-Isolation der Rückkopplung je Kanal).
"""

from __future__ import annotations

import numpy as np

from backend.core.dsp.powr_dither import apply_powr_dither_feedback

SR = 48000
SEED = 42


def _fehler(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    return y - x


def _a_weighted_db(e: np.ndarray, sr: int) -> float:
    freqs = np.fft.rfftfreq(len(e), 1.0 / sr)
    f2 = freqs**2
    ra = (12194.0**2 * f2**2) / ((f2 + 20.6**2) * np.sqrt((f2 + 107.7**2) * (f2 + 737.9**2)) * (f2 + 12194.0**2))
    a_db = 20.0 * np.log10(np.maximum(ra, 1e-12)) + 2.0
    psd = np.abs(np.fft.rfft(e * np.hanning(len(e)))) ** 2
    return float(10.0 * np.log10(np.sum(psd * 10.0 ** (a_db / 10.0)) + 1e-30))


def _tpdf_referenz(x: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.RandomState(seed)
    lsb = 2.0 / (2**16)
    dither = (rng.uniform(-0.5, 0.5, len(x)) + rng.uniform(-0.5, 0.5, len(x))) * lsb
    scale = 32768.0
    return np.rint(np.clip(x + dither, -1.0, 1.0) * scale) / scale


def test_determinismus_gleiche_eingabe_gleiche_ausgabe() -> None:
    x = np.sin(2 * np.pi * 440.0 * np.arange(SR) / SR).astype(np.float32) * 0.1
    a = apply_powr_dither_feedback(x, SR, 16, seed=SEED)
    b = apply_powr_dither_feedback(x, SR, 16, seed=SEED)
    assert np.array_equal(a, b)


def test_kleinsignal_gain_mindestens_0_9() -> None:
    # 0,3-LSB-Sinus — nackte Rundung verliert ihn vollständig (Gain 0),
    # der N4-Kern muss ihn ≥ 0,9 linearisieren. Schätzer = kohärente
    # Projektion wie im Messwerkzeug `dither_abnahme_messung` (eine
    # Mess-Quelle, §G9 (copilot-instructions.md)).
    seconds = 2
    n = np.arange(SR * seconds)
    ref = np.sin(2 * np.pi * 1000.0 * n / SR)
    sig = (0.3 / 32767.0 * ref).astype(np.float32)
    y = apply_powr_dither_feedback(sig, SR, 16, seed=SEED)
    out_lsb = np.rint(np.clip(y, -1.0, 1.0) * 32767.0)
    gain = float(np.dot(out_lsb - out_lsb.mean(), ref) / np.dot(ref, ref) / 0.3)
    assert gain >= 0.9, f"Kleinsignal-Gain {gain:.3f} < 0,9"


def test_a_gewichtetes_rauschen_nicht_ueber_tpdf() -> None:
    x = (np.random.RandomState(1).uniform(-1.0, 1.0, SR) * 0.5).astype(np.float32)
    y = apply_powr_dither_feedback(x, SR, 16, seed=SEED)
    ref = _tpdf_referenz(x, SEED)
    a_n4 = _a_weighted_db(_fehler(y, x), SR)
    a_tpdf = _a_weighted_db(_fehler(ref, x), SR)
    assert a_n4 <= a_tpdf + 0.5, f"A-gewichtet {a_n4:.1f} dB über TPDF {a_tpdf:.1f} dB"


def test_bit_depth_vertrag() -> None:
    x = np.zeros(480, dtype=np.float32)
    try:
        apply_powr_dither_feedback(x, SR, 15, seed=SEED)
        raise AssertionError("bit_depth=15 muss ValueError werfen")
    except ValueError:
        pass


def test_stereo_kanaele_getrennt() -> None:
    # Rückkopplungs-Zustand darf nicht über Kanäle laufen: ein stiller Kanal
    # muss unabhängig vom Nachbarkanal quantisiert werden.
    n = 2000
    links = (0.1 * np.sin(2 * np.pi * 1000.0 * np.arange(n) / SR)).astype(np.float32)
    x = np.stack([links, np.zeros(n, dtype=np.float32)], axis=1)
    y = apply_powr_dither_feedback(x, SR, 16, seed=SEED)
    assert y.shape == (n, 2)
    # Stiller Kanal: Ausgabe darf nur Dither-Rauschen enthalten (|y| <= 1 LSB)
    assert float(np.abs(y[:, 1]).max()) <= 2.0 / (2**16) + 1e-9
