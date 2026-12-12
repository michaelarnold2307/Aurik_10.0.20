"""Zwicker-Lautheit und DIN-45692-Schärfe über den MoSQITo-Referenzkern.

Stationäre Lautheit: ISO 532-1:2017, Freifeld, Integration der spezifischen
Lautheit auf 0,1 Bark. Keine eigene Potenz-/Summations-Näherung.
Kalibrierannahme: Ein voll ausgesteuerter Sinus entspricht 100 dB SPL;
der tatsächliche Wiedergabepegel ist ohne akustische Kalibrierung unbekannt.

Die Erregungs-/Maskierungsfunktionen sind weiterhin separate Projekt-Proxys.
ISO 532-1 normiert Lautheit, nicht deren Verwendung als Defekt-Maskierungsgrenze.
Fehler der Referenzmessung werden gemeldet und propagiert, nie als N=0 kaschiert.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np
from numba import njit
from scipy.signal import resample_poly

from backend.core.audio_layout import mono_mix

logger = logging.getLogger(__name__)

# ── Referenz-Kalibrierung (dokumentierte Näherung, siehe Modul-Docstring D) ──
DB_SPL_FULL_SCALE = (
    100.0  # 0 dBFS ≡ 100 dB SPL — EINE Kalibrierannahme für alle Sone-/ATH-Ausgaben (§G6 (copilot-instructions.md))
)
_DB_SPL_FULL_SCALE = DB_SPL_FULL_SCALE
_REF_SPL_DB = 40.0  # 1-sone-Referenz: 1 kHz Ton bei 40 dB SPL
_REF_AMPLITUDE = 10.0 ** ((_REF_SPL_DB - _DB_SPL_FULL_SCALE) / 20.0)  # 0.001
_REF_RMS = _REF_AMPLITUDE / np.sqrt(2.0)

# ── Kompressions-Exponent der spezifischen Lautheit (Zwicker, Tieffpegel-Wert) ─
_REFERENCE_SAMPLE_RATE = 48000
_PRESSURE_REFERENCE_PA = 20e-6
_NL_CORE_RATE = 2000
_NL_SUBSTEPS = 24
_NL_SHORT_S = 0.005
_NL_LONG_S = 0.015
_NL_VARIABLE_S = 0.075
_NL_STATE_TOLERANCE = 1e-5

# ── Maskierungsflanken (Zwicker/Fastl, Tabelle 6.2-Näherung) ─────────────────
_LOWER_SLOPE_DB_PER_BARK = 27.0  # untere Flanke (zu höheren Frequenzen)
_UPPER_SLOPE_BASE_DB = 30.0  # obere Flanke: steiler bei niedrigen Pegeln
_UPPER_SLOPE_LEVEL_COEF = 0.10  # flacher mit steigendem Erregungspegel
_UPPER_SLOPE_MIN_DB = 15.0
_UPPER_SLOPE_MAX_DB = 30.0
_MASKED_OFFSET_DB = -3.0  # Schwelle am Masker ~3 dB unter dessen Erregung

# ── Bark-Raster ──────────────────────────────────────────────────────────────
_BARK_STEP = 0.5
_BARK_MAX = 24.0

# ── 1/3-Oktav-Bänder: Mitten (Hz), Übertragungsfaktor a0 (dB), Ruhehörschwelle ─
# EXAKTE Tabellen nach DIN 45631 (Zwicker-Verfahren) / ISO 532-1:2017 (Annex),
# wie in Zwicker & Fastl „Psychoacoustics: Facts and Models“ (3. Aufl.) und den
# DIN-45631-Referenzimplementierungen abgedruckt (a0[1 kHz] = 0 dB,
# L_TQ[1 kHz] = 0 dB). Ersetzt die Näherungswerte von 2026-09-14 (PSY-A2/Q9
# Folge-Schritt „exakte a0/L_TQ-Tabellen“, Session-Ertrag 2026-09-15).
_THIRD_OCTAVE_CENTERS_HZ: tuple[float, ...] = (
    25.0,
    31.5,
    40.0,
    50.0,
    63.0,
    80.0,
    100.0,
    125.0,
    160.0,
    200.0,
    250.0,
    315.0,
    400.0,
    500.0,
    630.0,
    800.0,
    1000.0,
    1250.0,
    1600.0,
    2000.0,
    2500.0,
    3150.0,
    4000.0,
    5000.0,
    6300.0,
    8000.0,
    10000.0,
    12500.0,
)

_A0_DB: tuple[float, ...] = (
    -32.0,
    -27.5,
    -23.0,
    -19.2,
    -15.9,
    -13.0,
    -10.3,
    -8.1,
    -6.2,
    -4.4,
    -3.0,
    -1.9,
    -1.0,
    -0.3,
    0.5,
    0.9,
    0.0,
    -0.7,
    -2.2,
    -3.8,
    -5.0,
    -5.8,
    -6.5,
    -6.8,
    -7.2,
    -7.8,
    -9.0,
    -10.8,
)

_THRESHOLD_IN_QUIET_DB: tuple[float, ...] = (
    65.0,
    57.0,
    49.5,
    44.0,
    38.5,
    32.5,
    27.0,
    22.0,
    17.5,
    13.5,
    10.0,
    7.0,
    4.5,
    3.0,
    1.5,
    0.7,
    0.0,
    -0.6,
    -1.7,
    -3.0,
    -3.9,
    -4.1,
    -3.9,
    -3.0,
    -0.8,
    2.5,
    6.8,
    12.0,
)

_CENTERS = np.asarray(_THIRD_OCTAVE_CENTERS_HZ, dtype=np.float64)
_A0 = np.asarray(_A0_DB, dtype=np.float64)
_TQ = np.asarray(_THRESHOLD_IN_QUIET_DB, dtype=np.float64)


def _hz_to_bark(f: np.ndarray) -> np.ndarray:
    """Hz → Bark nach Traunmüller (deterministisch, konsistent zu masking_model)."""
    f = np.asarray(f, dtype=np.float64)
    return np.asarray(13.0 * np.arctan(0.00076 * f) + 3.5 * np.arctan((f / 7500.0) ** 2), dtype=np.float64)  # type: ignore[no-any-return]


# Bark-Positionen der 1/3-Oktav-Mitten (einmalig berechnet).
_CENTERS_BARK = _hz_to_bark(_CENTERS)

# Fein gerasterte f→z-Referenz für die Umkehrung (Bark→Hz) der Ausgabeachse.
_F_REF = np.logspace(np.log10(20.0), np.log10(15500.0), 4096)
_Z_REF = _hz_to_bark(_F_REF)


def _bark_to_hz(z: np.ndarray) -> np.ndarray:
    """Bark → Hz (monotone Interpolation über die feine f→z-Referenz)."""
    z = np.asarray(z, dtype=np.float64)
    return np.asarray(np.interp(z, _Z_REF, _F_REF), dtype=np.float64)  # type: ignore[no-any-return]


def _to_mono(x: np.ndarray) -> np.ndarray:
    """NaN/Inf-bereinigen und zu Mono mitteln (layout-tolerante Normalisierung)."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim not in (1, 2):
        raise ValueError("Psychoakustische Messung erwartet Mono- oder Stereo-Audio")
    if not np.isfinite(arr).all():
        logger.warning("Psychoakustische Messung: NaN/Inf im Eingang werden bereinigt")
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    mono: np.ndarray = np.asarray(mono_mix(arr), dtype=np.float64)
    return mono


def audio_to_pressure(x: np.ndarray, sr: int) -> np.ndarray:
    """Layout-sicheres PCM → Pa bei 48 kHz, unter der dokumentierten Pegelannahme."""
    if sr <= 0:
        raise ValueError("Psychoakustische Messung braucht eine positive Abtastrate")
    mono = _to_mono(x)
    if mono.size and sr != _REFERENCE_SAMPLE_RATE:
        divisor = math.gcd(int(sr), _REFERENCE_SAMPLE_RATE)
        mono = resample_poly(mono, _REFERENCE_SAMPLE_RATE // divisor, int(sr) // divisor)
    scale = np.sqrt(2.0) * _PRESSURE_REFERENCE_PA * 10.0 ** (DB_SPL_FULL_SCALE / 20.0)
    pressure: np.ndarray = np.asarray(mono * scale, dtype=np.float64)
    return pressure


def _stationary_loudness(x: np.ndarray, sr: int) -> tuple[float, np.ndarray]:
    from mosqito.sq_metrics import loudness_zwst

    pressure = audio_to_pressure(x, sr)
    if pressure.size < 2 or not np.any(pressure):
        return 0.0, np.zeros(240, dtype=np.float64)
    loudness, specific, _ = loudness_zwst(pressure, _REFERENCE_SAMPLE_RATE, field_type="free")
    if not np.isfinite(loudness) or not np.isfinite(specific).all():
        raise ValueError("ISO-532-1-Messung liefert nichtendliche Lautheit")
    return float(loudness), np.asarray(specific, dtype=np.float64)


def _third_octave_levels_db_spl(x: np.ndarray, sr: int) -> np.ndarray:
    """1/3-Oktav-Bandpegel in dB SPL (Parseval-exakte RMS je Band, deterministisch).

    Jeder Bandpegel entspricht L_i = 20·log10(rms_i / _REF_RMS) + 40 dB. Die
    Bandenergie wird über eine einfache (rechteckfenster-)DFT mit
    Parseval-Normalisierung bestimmt, damit ein reiner Sinus auf exakt seinen
    Pegel an der Bandmitte abgebildet wird (Referenz-Kalibrierung exakt).
    """
    n = len(x)
    if n == 0:
        return np.full(_TQ.shape, -1e3, dtype=np.float64)  # type: ignore[no-any-return]
    spec = np.fft.rfft(x)
    # Einseitige Leistungsdichte (Parseval): |X[0]|² + 2·Σ|X[k]|² + |X[N/2]|² = N·Σx²
    power = np.asarray(np.abs(spec) ** 2, dtype=np.float64)
    power[1:-1] *= 2.0
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)

    # Bandkanten der 1/3-Oktav-Mitten.
    edges_lo = _CENTERS / (2.0 ** (1.0 / 6.0))
    edges_hi = _CENTERS * (2.0 ** (1.0 / 6.0))

    levels = np.empty(_CENTERS.shape, dtype=np.float64)
    nyq = sr / 2.0
    for i in range(len(_CENTERS)):
        lo = edges_lo[i]
        hi = min(edges_hi[i], nyq)
        if hi <= lo or lo >= nyq:
            levels[i] = -1e3
            continue
        mask = (freqs >= lo) & (freqs < hi)
        # Parseval: Σx² = (|X[0]|² + 2·Σ|X[k]|² + |X[N/2]|²) / N ⇒ mean_sq = power/N².
        mean_sq = float(power[mask].sum()) / float(n * n)
        rms = np.sqrt(max(mean_sq, 0.0))
        if rms <= 0.0:
            levels[i] = -1e3
        else:
            levels[i] = 20.0 * np.log10(rms / _REF_RMS) + _REF_SPL_DB
    return np.asarray(levels, dtype=np.float64)  # type: ignore[no-any-return]


def _excitation_levels_db_spl(levels_db_spl: np.ndarray) -> np.ndarray:
    """Erregungspegel E = L + a0 je 1/3-Oktav-Band (dB SPL)."""
    return np.asarray(levels_db_spl + _A0, dtype=np.float64)  # type: ignore[no-any-return]


def _bark_grid() -> np.ndarray:
    """Bark-Raster 0–24 Bark in 0.5-Schritten (49 Punkte)."""
    return np.asarray(np.arange(0.0, _BARK_MAX + 1e-9, _BARK_STEP, dtype=np.float64), dtype=np.float64)  # type: ignore[no-any-return]


def _interp_to_bark(values_db: np.ndarray) -> np.ndarray:
    """Interpoliert band-/punktweise dB-Werte (auf _CENTERS_BARK) auf das Bark-Raster."""
    grid = _bark_grid()
    return np.asarray(np.interp(grid, _CENTERS_BARK, values_db), dtype=np.float64)  # type: ignore[no-any-return]


@dataclass
class ZwickerLoudnessResult:
    """Ergebnis der stationären Zwicker-Loudness (ISO 532-1).

    Attributes:
        loudness_sone: Gesamtlautheit N in sone.
        loudness_level_phon: Lautheitspegel L_N in phon.
        total_specific_loudness_sone: Integral N' dz in sone.
        max_specific_loudness_sone: N'max in sone/Bark (historischer Feldname).
    """

    loudness_sone: float = 0.0
    loudness_level_phon: float = 0.0
    total_specific_loudness_sone: float = 0.0
    max_specific_loudness_sone: float = 0.0


def _sone_to_phon(n_sone: float) -> float:
    """Lautheit sone → Lautheitspegel phon (ISO 532-1)."""
    if n_sone <= 0.0:
        return 0.0
    if n_sone >= 1.0:
        return float(40.0 + 10.0 * np.log2(n_sone))
    return float(40.0 * (max(n_sone, 0.0) + 0.0005) ** 0.35)


def compute_zwicker_loudness(x: np.ndarray, sr: int) -> ZwickerLoudnessResult:
    """Berechnet die stationäre Zwicker-Lautheit (ISO 532-1) in sone und phon.

    Args:
        x: Mono-/Stereo-Signal (float). NaN/Inf werden bereinigt (§0a).
        sr: Abtastrate in Hz.

    Returns:
        ZwickerLoudnessResult (loudness_sone, loudness_level_phon, …),
        deterministisch (§G5 (GEBOTE.md)).
    """
    try:
        n_sone, nprime = _stationary_loudness(x, sr)
        phon = _sone_to_phon(n_sone)
        return ZwickerLoudnessResult(
            loudness_sone=n_sone,
            loudness_level_phon=float(phon),
            total_specific_loudness_sone=float(np.sum(nprime) * 0.1),
            max_specific_loudness_sone=float(np.max(nprime)),
        )
    except (ImportError, ValueError, RuntimeError) as exc:
        logger.warning("ISO-532-1-Lautheitsmessung nicht verfügbar: %s", exc)
        raise


def compute_sharpness_acum(x: np.ndarray, sr: int) -> float:
    """DIN-45692-Schärfe aus spezifischer ISO-532-1-Lautheit des gesamten Signals."""
    from mosqito.sq_metrics import sharpness_din_from_loudness

    loudness, specific = _stationary_loudness(x, sr)
    if loudness == 0.0:
        return 0.0
    result = float(sharpness_din_from_loudness(loudness, specific, weighting="din"))
    if not np.isfinite(result):
        raise ValueError("DIN-45692-Messung liefert nichtendliche Schärfe")
    return result


def compute_loudness_sone(x: np.ndarray, sr: int) -> float:
    """Gesamtlautheit N in sone (Kurzform zu compute_zwicker_loudness)."""
    return compute_zwicker_loudness(x, sr).loudness_sone


def compute_loudness_phon(x: np.ndarray, sr: int) -> float:
    """Lautheitspegel L_N in phon (Kurzform zu compute_zwicker_loudness)."""
    return compute_zwicker_loudness(x, sr).loudness_level_phon


def zwicker_excitation_pattern(x: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Erregungspegel E (dB SPL) je Bark über das 0.5-Schritt-Raster (0–24 Bark).

    Args:
        x: Mono-/Stereo-Signal.
        sr: Abtastrate.

    Returns:
        (excitation_db [Bark-Raster], bark_grid [Bark]) — deterministisch.
    """
    mono = _to_mono(x)
    bark = _bark_grid()
    if len(mono) < 2 or sr <= 0:
        return np.full_like(bark, -1e3), bark
    levels = _third_octave_levels_db_spl(mono, sr)
    exc = _excitation_levels_db_spl(levels)
    exc_on_bark = _interp_to_bark(exc)
    exc_on_bark[~np.isfinite(exc_on_bark)] = -1e3
    return exc_on_bark, bark


def zwicker_masking_threshold_db(x: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Maskierungsschwelle (dB SPL) je Bark mit zugehöriger Frequenzachse (Hz).

    Abgeleitet aus dem Erregungsmuster (``zwicker_excitation_pattern``) mit
    pegelabhängiger Maskierungsflanke (untere Flanke ~27 dB/Bark zu höheren
    Frequenzen; obere Flanke steiler bei niedrigen Erregungspegeln — Zwicker/
    Fastl Tabelle 6.2-Näherung). Die Schwelle wird nach unten nie unter die
    Ruhehörschwelle L_TQ gesetzt und liegt am Masker ~3 dB unter dessen Erregung.

    Rückgabe analog ``masking_model.compute_masking_threshold_db`` (Schwelle +
    Frequenzachse), damit ``audibility_gate`` beide austauschbar nutzen kann.

    Args:
        x: Mono-/Stereo-Signal (Masker).
        sr: Abtastrate.

    Returns:
        (threshold_db [Bark-Raster, dB SPL], freq_hz [Hz]) — deterministisch.
    """
    exc, bark = zwicker_excitation_pattern(x, sr)
    n = len(bark)
    # Ruhehörschwelle auf dem Bark-Raster als Untergrenze.
    tq = _interp_to_bark(_TQ)

    # Pegelabhängige obere Flanke (dB/Bark): steiler bei niedrigen Pegeln.
    upper_slope = _UPPER_SLOPE_BASE_DB - _UPPER_SLOPE_LEVEL_COEF * np.maximum(exc, 0.0)
    upper_slope = np.clip(upper_slope, _UPPER_SLOPE_MIN_DB, _UPPER_SLOPE_MAX_DB)

    # Spreading: Schwelle an jeder Position = Maximum über alle Masker-Beiträge.
    z = bark
    thr = np.full(n, -1e3, dtype=np.float64)
    for j in range(n):  # Masker-Position
        dz = z - z[j]
        # Beiträge oberhalb (höhere Frequenz, dz>0): feste untere Flanke.
        contrib = exc[j] - _LOWER_SLOPE_DB_PER_BARK * np.maximum(dz, 0.0)
        # Beiträge unterhalb (niedrigere Frequenz, dz<0): pegelabhängige obere Flanke.
        contrib = contrib - upper_slope[j] * np.maximum(-dz, 0.0)
        thr = np.maximum(thr, contrib)

    # Am Ort des Maskers selbst etwa auf Erregungsniveau (Offset), nie unter L_TQ.
    thr = np.maximum(thr, exc + _MASKED_OFFSET_DB)
    thr = np.maximum(thr, tq)
    thr = np.asarray(
        np.nan_to_num(np.asarray(thr, dtype=np.float64), nan=0.0, posinf=120.0, neginf=0.0), dtype=np.float64
    )

    freq_hz = _bark_to_hz(bark)
    return thr, freq_hz


@dataclass
class TimeVaryingLoudnessResult:
    """Zeitvariante Zwicker-Lautheit (ISO 532-1, MoSQITo).

    Attributes:
        time_seconds: Zeitachse der abgetasteten Lautheitskurve.
        loudness_sone_t: zeitbewertete Kurzzeit-Lautheit N(t) in sone.
        n5_sone: N5 — 95. Perzentil von N(t) (DIN 45631/A1).
        n10_sone: N10 — 90. Perzentil von N(t).
        mean_sone: Mittelwert von N(t).
        peak_sone: Maximum von N(t).
    """

    time_seconds: np.ndarray = field(default_factory=lambda: np.asarray([], dtype=np.float64))
    loudness_sone_t: np.ndarray = field(default_factory=lambda: np.asarray([], dtype=np.float64))
    n5_sone: float = 0.0
    n10_sone: float = 0.0
    mean_sone: float = 0.0
    peak_sone: float = 0.0


@njit(cache=False, fastmath=False)
def _iso_nonlinear_decay(core: np.ndarray) -> np.ndarray:
    """ISO-Zeitbewertung mit zwei Zuständen je Band, ohne zirkulären Startwert.

    MoSQITo 1.2.1 liest bei col=0 den letzten Signalwert als Vorgeschichte.
    Hier beginnt das kausale Netzwerk im Ruhezustand; kein Band hängt vom
    Titelende ab. Die skalare Rekurrenz vermeidet die großen Substep-Matrizen.
    """
    dt = 1.0 / (_NL_CORE_RATE * _NL_SUBSTEPS)
    damping = (_NL_VARIABLE_S + _NL_LONG_S) / (_NL_VARIABLE_S * _NL_SHORT_S)
    determinant = 1.0 / (_NL_SHORT_S * _NL_VARIABLE_S)
    root = math.sqrt(damping * damping / 4.0 - determinant)
    pole_a, pole_b = -damping / 2.0 + root, -damping / 2.0 - root
    denominator = _NL_VARIABLE_S * (pole_a - pole_b)
    ea, eb = math.exp(pole_a * dt), math.exp(pole_b * dt)
    a0 = (ea - eb) / denominator
    a1 = ((_NL_VARIABLE_S * pole_b + 1) * ea - (_NL_VARIABLE_S * pole_a + 1) * eb) / denominator
    a2 = ((_NL_VARIABLE_S * pole_a + 1) * ea - (_NL_VARIABLE_S * pole_b + 1) * eb) / denominator
    a3 = (_NL_VARIABLE_S * pole_a + 1) * (_NL_VARIABLE_S * pole_b + 1) * (ea - eb) / denominator
    long_decay = math.exp(-dt / _NL_LONG_S)
    variable_decay = math.exp(-dt / _NL_VARIABLE_S)
    result: np.ndarray = np.empty_like(core)
    for band in range(core.shape[0]):
        previous_output = 0.0
        previous_memory = 0.0
        for frame in range(core.shape[1]):
            level = float(core[band, frame])
            following = float(core[band, frame + 1]) if frame + 1 < core.shape[1] else 0.0
            increment = (following - level) / _NL_SUBSTEPS
            for substep in range(_NL_SUBSTEPS):
                if previous_output > previous_memory:
                    decayed = previous_output * a2 - previous_memory * a3
                else:
                    decayed = previous_output * long_decay
                output = max(level, decayed)
                memory = output
                if level < previous_output and previous_output > previous_memory:
                    candidate = previous_output * a0 - previous_memory * a1
                    if candidate <= output:
                        memory = candidate
                if level >= previous_output and not (
                    abs(level - previous_output) < _NL_STATE_TOLERANCE and output <= previous_memory
                ):
                    memory = (previous_memory - level) * variable_decay + level
                if substep == 0:
                    result[band, frame] = output
                previous_output, previous_memory = output, memory
                level += increment
    return result


def compute_time_varying_loudness(
    x: np.ndarray,
    sr: int,
    window_ms: float = 42.7,
    hop_ms: float = 10.0,
    attack_ms: float | None = None,
    release_ms: float | None = None,
) -> TimeVaryingLoudnessResult:
    """ISO-532-1-Zeitmodell statt stationärer Fenster plus eigener EMA.

    Die Norm-Zeitbewertung läuft auf dem vollständigen Signal; ``hop_ms``
    bestimmt nur das Ausgaberaster. N5/N10 werden vor dessen Ausdünnung aus
    dem nativen 2-ms-Raster berechnet. Keine Signal-Stichproben.

    Args:
        x: Mono-/Stereo-Signal.
        sr: Abtastrate.
        window_ms: Mindestdauer (historischer Parameter, kein Spektralfenster).
        hop_ms: Ausgaberaster in ms, nicht kleiner als das native 2-ms-Raster.
        attack_ms: Nicht mehr unterstützt; Norm-Zeitkonstanten sind unveränderlich.
        release_ms: Nicht mehr unterstützt; Norm-Zeitkonstanten sind unveränderlich.

    Returns:
        Leere Zeitachse, wenn die angeforderte Mindestdauer nicht erreicht wird.
    """
    from mosqito.sq_metrics.loudness.loudness_zwst._calc_slopes import _calc_slopes
    from mosqito.sq_metrics.loudness.loudness_zwst._main_loudness import _main_loudness
    from mosqito.sq_metrics.loudness.loudness_zwtv._temporal_weighting import _temporal_weighting
    from mosqito.sq_metrics.loudness.loudness_zwtv._third_octave_levels import _third_octave_levels

    if attack_ms is not None or release_ms is not None:
        raise ValueError("ISO-532-1-Zeitkonstanten können nicht durch attack_ms/release_ms ersetzt werden")
    if not np.isfinite(window_ms) or window_ms <= 0 or not np.isfinite(hop_ms) or hop_ms < 2:
        raise ValueError("Lautheitsmessung braucht window_ms > 0 und hop_ms >= 2")
    pressure = audio_to_pressure(x, sr)
    if len(pressure) < round(window_ms * _REFERENCE_SAMPLE_RATE / 1000):
        return TimeVaryingLoudnessResult()
    spectrum, _, _ = _third_octave_levels(pressure, _REFERENCE_SAMPLE_RATE)
    core = _main_loudness(spectrum, "free")
    instantaneous, _ = _calc_slopes(_iso_nonlinear_decay(core))
    levels = np.asarray(_temporal_weighting(instantaneous)[::4], dtype=np.float64)
    if not np.isfinite(levels).all():
        raise ValueError("ISO-532-1-Zeitmodell liefert nichtendliche Lautheit")
    # Der Kern decimiert 0,5 ms um Faktor 4; seine linspace-Achse driftet um ein Sample.
    native_times = np.arange(len(levels), dtype=np.float64) * 0.002
    times = np.arange(0.0, native_times[-1] + 1e-12, hop_ms / 1000.0)
    sampled = np.interp(times, native_times, levels)
    return TimeVaryingLoudnessResult(
        time_seconds=times,
        loudness_sone_t=sampled,
        n5_sone=float(np.percentile(levels, 95.0)),
        n10_sone=float(np.percentile(levels, 90.0)),
        mean_sone=float(np.mean(levels)),
        peak_sone=float(np.max(levels)),
    )
