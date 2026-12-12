"""Dither-Kern des Exports — TPDF mit Fehlerrückkopplungs-Noise-Shaping (SOTA-Verfahren).

§V5 (copilot-instructions.md): Integer-Quantisierung MUSS mit Dither erfolgen (primär dieser Kern,
Fallback flaches TPDF).

Verfahren (klassische Error-Feedback-Struktur nach Lipshitz/Wannamaker/Vanderkooy, JAES 1992):
  v[n] = x[n] + Σ_k h_k · e[n−k]            (Rückführung des Quantisierungsfehlers)
  q[n] = Runden((v[n] + d[n]) · S) / S        (S = 2^(bit−1), libsndfile-Raster)
  e[n] = q[n] − v[n]                          (Fehler inkl. Dither, TPDF ±1 LSB)
  ⇒ q = x + NTF(z)·e mit NTF(z) = 1 + Σ_k h_k z⁻ᵏ

Das TPDF-Dither liegt *innerhalb* der Rückkopplungsschleife: Der gesamte Fehler (Dither + Rundung) ist
signalunabhängig (Wannamaker) und wird spektral durch die NTF geformt. Die NTF ist ein
minimalphasiges FIR-Filter 8. Ordnung, das die empfindlichkeitsgewichtete Fehlerleistung minimiert
(LPC-Entwurf auf 1/ATH, Terhardt-Näherung der Ruhehörschwelle, Dynamikumfang auf 30 dB gedeckelt);
Rauschen wandert aus dem empfindlichsten Bereich (2–5 kHz) in die Höhen. Gemessen (48 kHz, 16 bit,
997-Hz-Ton, D-K3-171): Klirr und Rauschdichte siehe ``tests/unit/test_powr_dither_noise_shaping.py``.

Abgrenzung: Das proprietäre POW-r (Meridian/Wavelab) ist weder öffentlich dokumentiert noch hier
implementiert; der Dateiname ``powr_dither.py`` bleibt aus Kompatibilitätsgründen bestehen.
Absolutpegel: 16 bit ≈ −96 dBFS Rundungsrauschen; dBFS ist ohne akustische Kalibrierung kein SPL
(§G6 (copilot-instructions.md)).

Determinismus (§G5 (copilot-instructions.md)): gleicher Input + Seed ⇒ bit-identische Ausgabe;
ohne ``seed`` wird er aus dem Audio-Hash abgeleitet. Die Rekursion ist ein einziger Quelltext
(numba ``fastmath=False`` oder Python-Fallback mit identischer IEEE-Arithmetik).
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable
from functools import lru_cache
from typing import cast

import numpy as np

logger = logging.getLogger(__name__)

# Entwurfsparameter der Noise-Shaping-Transferfunktion (NTF)
_SHAPING_ORDER = 8
_SHAPING_RANGE_DB = 30.0  # gedeckelter Dynamikumfang der Ruhehörschwellen-Gewichtung
_ERROR_CLAMP_LSB = 2.0  # Fehler-Begrenzung bei Clipping (Rückführung bleibt beschränkt)

try:
    import numba as _numba  # type: ignore[import-untyped]

    _HAS_NUMBA = True
except ImportError:  # pragma: no cover - Läufe ohne numba-Installation
    _numba = None  # type: ignore[assignment]
    _HAS_NUMBA = False
    logger.warning(
        "§V6 (copilot-instructions.md) numba nicht verfügbar — Dither-Rekursion läuft als Python-Schleife "
        "(identisches Ergebnis, langsamer)"
    )


def _ath_db(freq_hz: np.ndarray) -> np.ndarray:
    """Ruhehörschwelle in dB (Terhardt-Näherung; Referenz für Normal-Hörende, relativ)."""
    f_khz = np.maximum(freq_hz, 20.0) / 1000.0
    return cast(
        np.ndarray,
        3.64 * f_khz**-0.8 - 6.5 * np.exp(-0.6 * (f_khz - 3.3) ** 2) + 1e-3 * f_khz**4,
    )


@lru_cache(maxsize=16)
def noise_shaping_taps(sample_rate: int) -> tuple[float, ...]:
    """Monic-minimalphasige NTF-Koeffizienten ``(1, h1 … h8)`` für die Abtastrate.

    LPC (Levinson/Toeplitz) auf der Empfindlichkeits-Leistung ``10^(−ATH/10)``: ``|NTF|² ∝ 10^(ATH/10)``
    minimiert unter der Log-Integral-Bedingung die empfindlichkeitsgewichtete Fehlerleistung.
    """
    from scipy.linalg import solve_toeplitz

    n_fft = 4096
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate))
    ath = _ath_db(freqs)
    ath = np.minimum(ath, ath.min() + _SHAPING_RANGE_DB)
    autocorr = np.fft.irfft(10.0 ** (-ath / 10.0))[: _SHAPING_ORDER + 1]
    coeffs = solve_toeplitz(autocorr[:_SHAPING_ORDER], autocorr[1 : _SHAPING_ORDER + 1])
    return (1.0, *(float(-c) for c in coeffs))


def _error_feedback_quantize_scalar(
    x: np.ndarray,
    dither: np.ndarray,
    taps: np.ndarray,
    scale: float,
    out: np.ndarray,
) -> None:
    """Quantisiert ``x`` auf das Raster ``k/scale`` mit Fehlerrückführung (eine Logik-Quelle, §G9 (copilot-instructions.md))."""
    n = x.shape[0]
    order = taps.shape[0] - 1
    err_limit = _ERROR_CLAMP_LSB / scale
    hist = np.zeros(order, dtype=np.float64)  # hist[0] = e[n−1]
    for i in range(n):
        v = x[i]
        for k in range(order):
            v += taps[k + 1] * hist[k]
        q = float(round((v + dither[i]) * scale))
        if q > scale - 1.0:
            q = scale - 1.0
        elif q < -scale:
            q = -scale
        q_val = q / scale
        err = q_val - v
        if err > err_limit:
            err = err_limit
        elif err < -err_limit:
            err = -err_limit
        for k in range(order - 1, 0, -1):
            hist[k] = hist[k - 1]
        hist[0] = err
        out[i] = q_val


_error_feedback_quantize_impl: Callable[..., None] = _error_feedback_quantize_scalar
if _HAS_NUMBA:
    _error_feedback_quantize_impl = _numba.njit(cache=True, fastmath=False, nogil=True)(_error_feedback_quantize_scalar)


def _quantize_channel(x: np.ndarray, rng: np.random.Generator, taps: np.ndarray, scale: float) -> np.ndarray:
    n = x.shape[0]
    # TPDF: zwei unabhängige U[−0,5; +0,5) LSB, Gesamtamplitude ±1 LSB
    dither = (rng.uniform(-0.5, 0.5, n) + rng.uniform(-0.5, 0.5, n)) / scale
    out: np.ndarray = np.zeros(n, dtype=np.float64)
    _error_feedback_quantize_impl(np.ascontiguousarray(x, dtype=np.float64), dither, taps, scale, out)
    return out


def apply_powr_dither(
    audio: np.ndarray,
    sample_rate: int,
    bit_depth: int = 16,
    *,
    seed: int | None = None,
) -> np.ndarray:
    """TPDF-Dither mit Fehlerrückkopplungs-Noise-Shaping; liefert Audio auf dem Ziel-Raster.

    Args:
        audio: Float-Audio in [−1, +1], ``(N,)`` oder ``(N, C)`` (samples-first)
        sample_rate: Abtastrate in Hz (bestimmt die NTF)
        bit_depth: 16 oder 24
        seed: Dither-Seed (§G5 (copilot-instructions.md)); ``None`` ⇒ aus dem Audio-Hash abgeleitet

    Returns:
        Audio exakt auf dem Raster ``k / 2^(bit−1)``, ``k ∈ [−2^(bit−1), 2^(bit−1) − 1]``: float32 bei
        16 bit, float64 bei 24 bit. Dieses Raster ist die Skalierung, auf der libsndfile float→PCM
        abbildet (``floor(x · 2^(bit−1))``, gemessen mit libsndfile 1.2.2): ein nachfolgendes ``sf.write``
        liefert damit verlustfrei dieselben Ganzzahlen — ein Raster ×(2^(bit−1) − 1) würde negative
        Werte um 1 LSB verschieben (vorzeichenabhängiger Fehler = Klirr).

    Raises:
        ValueError: bit_depth nicht 16/24 oder Audio weder 1D noch 2D.
    """
    if bit_depth not in (16, 24):
        raise ValueError(f"Dither-Kern: bit_depth muss 16 oder 24 sein, nicht {bit_depth}")
    arr: np.ndarray = np.nan_to_num(np.asarray(audio, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if arr.ndim not in (1, 2):
        raise ValueError(f"Audio muss 1D (mono) oder 2D (samples-first) sein, nicht {arr.ndim}D")
    out_dtype = np.float32 if bit_depth == 16 else np.float64
    if arr.size == 0:
        return cast(np.ndarray, arr.astype(out_dtype))

    if seed is None:
        seed = int(hashlib.sha256(arr.tobytes()[:4096]).hexdigest()[:16], 16) % (2**31)
    rng = np.random.default_rng(seed)
    scale = float(2 ** (bit_depth - 1))
    taps = np.asarray(noise_shaping_taps(int(sample_rate)), dtype=np.float64)

    if arr.ndim == 1:
        return cast(np.ndarray, _quantize_channel(arr, rng, taps, scale).astype(out_dtype))
    result = np.zeros_like(arr)
    for ch in range(arr.shape[1]):
        result[:, ch] = _quantize_channel(arr[:, ch], rng, taps, scale)
    return cast(np.ndarray, result.astype(out_dtype))


def quantize_to_int(
    audio: np.ndarray,
    bit_depth: int = 16,
    sample_rate: int = 48000,
    *,
    seed: int | None = None,
) -> np.ndarray:
    """Quantisiert float-Audio mit Dither auf Integer (16-bit oder 24-bit).

    §V5 (copilot-instructions.md): Dither vor der Quantisierung (Noise-Shaping-Kern primär, flaches TPDF
    als Ersatzpfad). Für hörbare Ausgaben außerhalb des Exports (GUI-A/B-Snippets, Live-Vorschau) — dasselbe
    Dither wie der ``AudioExporter``, damit Vorschau und Export gleich klingen.

    Deterministisch (§G5 (copilot-instructions.md)): ohne ``seed`` wird er wie im Export aus dem Audio-Hash
    abgeleitet (gleiche Eingabe ⇒ gleiche Bytes).

    Args:
        audio: Float32/64 Audio, Wertebereich [−1, +1], ``(N,)`` oder ``(N, C)`` (samples-first)
        bit_depth: 16 oder 24
        sample_rate: Sample-Rate in Hz (für die NTF)
        seed: Optionaler Dither-Seed

    Returns:
        np.int16 oder np.int32 (24-bit in 32-bit Container), auf [−2^(bit−1), 2^(bit−1) − 1] begrenzt
    """
    if bit_depth == 16:
        out_dtype = np.int16
    elif bit_depth == 24:
        out_dtype = np.int32  # 24 bit im 32-bit-Container
    else:
        raise ValueError("quantize_to_int: bit_depth muss 16 oder 24 sein")

    arr = np.clip(np.nan_to_num(np.asarray(audio, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0), -1.0, 1.0)
    if arr.size == 0:
        return cast(np.ndarray, arr.astype(out_dtype))
    if seed is None:
        seed = int(hashlib.sha256(arr.tobytes()[:4096]).hexdigest()[:16], 16) % (2**31)

    try:
        dithered = apply_powr_dither(arr, sample_rate, bit_depth=bit_depth, seed=seed)
    except Exception as exc:
        # §V6 (copilot-instructions.md): TPDF-Ersatz mit Begründung protokollieren
        logger.warning(
            "§V6 (copilot-instructions.md) Noise-Shaping-Dither nicht anwendbar (%s) — TPDF-Ersatzpfad "
            "(bit_depth=%d, Seed=%d)",
            exc,
            bit_depth,
            seed,
        )
        rng = np.random.default_rng(seed)
        lsb = 2.0 / (2**bit_depth)
        dithered = arr + ((rng.random(arr.shape) + rng.random(arr.shape) - 1.0) * lsb).astype(np.float32)

    full = float(2 ** (bit_depth - 1))
    return cast(
        np.ndarray, np.rint(np.clip(np.asarray(dithered, np.float64) * full, -full, full - 1.0)).astype(out_dtype)
    )


def compute_noise_floor_reduction(sample_rate: int = 48000) -> dict:
    """Fehlerleistung der NTF gegenüber flachem TPDF je Band in dB (positiv = Reduktion, negativ = Anhebung).

    Aus den tatsächlichen NTF-Koeffizienten berechnet (Mittel von |NTF(f)|²), nicht aus einer Soll-Tabelle.
    """
    fft_size = 8192
    taps = np.asarray(noise_shaping_taps(int(sample_rate)), dtype=np.float64)
    power = np.abs(np.fft.rfft(taps, n=fft_size)) ** 2
    freqs = np.fft.rfftfreq(fft_size, d=1.0 / sample_rate)

    bands = {
        "20-200 Hz (Bass)": (20, 200),
        "200-2000 Hz (Mitten)": (200, 2000),
        "2-5 kHz (Max. Empfindlichkeit)": (2000, 5000),
        "5-10 kHz (Höhen)": (5000, 10000),
        "10-20 kHz (Luft)": (10000, 20000),
    }

    results = {}
    for name, (lo, hi) in bands.items():
        mask = (freqs >= lo) & (freqs < hi)
        if mask.any():
            results[name] = round(float(-10.0 * np.log10(max(float(np.mean(power[mask])), 1e-12))), 1)
    return results


def get_powr_dither_info() -> dict:
    """Info über die aktiven Dither-Kerne (für Status/Logging)."""
    return {
        "primär": "apply_powr_dither (TPDF in der Schleife + Error-Feedback-Noise-Shaping, 8. Ordnung)",
        "referenz": "apply_powr_dither_feedback (Fehlerrückkopplung 1. Ordnung, Messgate-Baseline)",
        "fallback": "TPDF",
    }


def apply_powr_dither_feedback(
    audio: np.ndarray,
    sample_rate: int,
    bit_depth: int = 16,
    *,
    seed: int | None = None,
) -> np.ndarray:
    """Referenz-Kern: TPDF + Fehlerrückkopplung 1. Ordnung (N4-Messgate-Baseline, D-K3-134).

    Zeitbereich (deterministisch, §G5 (copilot-instructions.md)):
    TPDF-Dither (1 LSB) + Rundung mit Fehlerrückkopplung 1. Ordnung
    H(z) = −1 + z⁻¹ (First-Difference → Hochpass-Rauschformung, klassische
    Error-Feedback-Dither-Struktur nach Lipshitz/Wannamaker-Muster).

    Dient als einfachste strukturierte Baseline (R-5, §0b (copilot-instructions.md)) für das Messgate
    ``scripts/dither_abnahme_messung.py`` gegen den Produktionskern ``apply_powr_dither``; nicht im
    Export-Pfad.

    N4-Messkriterien (D-K3-134): Kleinsignal-Gain ≥ 0,9, A-/ATH-gewichtetes Gesamtrauschen ≤
    TPDF-Referenz, deterministisch.

    Args:
        audio: Float32/64 Audio, [−1, +1], ``(N,)`` oder ``(N, C)`` (samples-first)
        sample_rate: Sample-Rate (Hz; die Rückkopplung ist ratenunabhängig)
        bit_depth: 16 oder 24
        seed: Optionaler Dither-Seed (§G5 (copilot-instructions.md))

    Returns:
        Float32 Audio, auf die Ziel-Raster gerundet (quantisiert).
    """
    if bit_depth not in (16, 24):
        raise ValueError(f"powr_dither_feedback: bit_depth muss 16 oder 24 sein, nicht {bit_depth}")

    arr = np.asarray(audio, dtype=np.float64)
    if arr.size == 0:
        empty: np.ndarray = np.asarray(audio, dtype=np.float32)
        return empty
    rng = np.random.RandomState(seed) if seed is not None else np.random.RandomState()
    lsb = 2.0 / (2**bit_depth)
    scale = float((2**bit_depth) / 2.0)

    def _mono(x: np.ndarray) -> np.ndarray:
        n = len(x)
        # TPDF: zwei unabhängige U[−0.5,+0.5), Amplitude 1 LSB
        dither = (rng.uniform(-0.5, 0.5, n) + rng.uniform(-0.5, 0.5, n)) * lsb
        out: np.ndarray = np.empty(n, dtype=np.float64)
        e_prev = 0.0
        for i in range(n):
            w = x[i] + dither[i] - e_prev  # H(z) = −z⁻¹: Rückkopplung von −e
            q = np.rint(np.clip(w, -1.0, 1.0) * scale) / scale
            e = q - w
            out[i] = q
            e_prev = e
        return out

    if arr.ndim == 1:
        mono: np.ndarray = _mono(arr).astype(np.float32)
        return mono
    if arr.ndim == 2:
        result = np.zeros_like(arr, dtype=np.float64)
        for ch in range(arr.shape[1]):
            result[:, ch] = _mono(arr[:, ch])
        return cast(np.ndarray, result.astype(np.float32))
    raise ValueError(f"Audio muss 1D (mono) oder 2D (samples-first) sein, nicht {arr.ndim}D")
