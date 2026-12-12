"""Zwicker-Metriken — Rauigkeit (Roughness) und Fluktuationsstärke (Fluctuation Strength).

Psychoakustische Qualitätsmetriken nach Zwicker & Fastl (1999), §10.1+§10.2:

**Rauigkeit (Roughness, Einheit: asper)**:
  Entsteht durch AM-Modulation mit 15–300 Hz (Dissonanz, Klingeln, Intermodulation,
  Wow/Flutter-Residuen nach Phase_12). Spitze bei ~70 Hz AM-Rate.
  Referenz: 1 asper = 100% AM 1 kHz-Ton bei 60 dB SPL, 70 Hz AM-Rate.

**Fluktuationsstärke (Fluctuation Strength, Einheit: vacil)**:
  Entsteht durch AM-Modulation mit 0.5–20 Hz (NR-Pumpen, Kompressor-Atmen).
  Spitze bei ~4 Hz. Referenz: 1 vacil = 100% AM 1 kHz bei 60 dB SPL, 4 Hz AM-Rate.

VERBOTEN (V42):
  NR-Phase (phase_03 / phase_29) ohne anschließenden Roughness/Fluctuation-Check
  bei `panns_singing ≥ 0.35`:
  → check_roughness_regression(pre, post, sr) MUSS nach NR-Phase aufgerufen werden
  → fluctuation_strength_regression: True → Dry-Wet-Blend × 0.80 (NR-Pumpen erkannt)
  → roughness_regression: True → Dry-Wet-Blend × 0.90 (Intermod-Rauschen gestiegen)

Grenzwerte für Regression (non-blocking WARNING, kein Veto):
  - roughness_asper_post > roughness_asper_pre × 1.10 → roughness_regression = True
  - fluctuation_strength_post > fluctuation_strength_pre × 1.20 → pumping_detected = True

Kanonische Nutzung (UV3 post-NR-Phase hook):
    from backend.core.dsp.zwicker_metrics import check_roughness_regression, ZwickerMetricsResult

    result = check_roughness_regression(audio_pre, audio_post, sr)
    if result.roughness_regression:
        metadata["roughness_regression_warning"] = True
        blend = 0.90  # sanfte Rücknahme
    if result.pumping_detected:
        metadata["pumping_detected_warning"] = True
        blend = min(blend, 0.80)  # stärker rückgenommen (Pumpen deutlich hörbar)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from scipy import signal as _sp_signal

from backend.core.dsp.zwicker_loudness import audio_to_pressure

logger = logging.getLogger(__name__)

# ── Modulations-Frequenzbereiche (Zwicker & Fastl 1999) ───────────────────────
_ROUGHNESS_SR = 48000
_ROUGHNESS_WINDOW_S = 0.2

_FLUCTUATION_MOD_HZ_LOW = 0.5  # Hz — unterste Modulations-Frequenz für Fluktuationsstärke
_FLUCTUATION_MOD_HZ_HIGH = 20.0  # Hz — oberste Modulations-Frequenz für Fluktuationsstärke
_FLUCTUATION_PEAK_HZ = 4.0  # Hz — maximale Fluktuations-Sensitivität

# ── Regressions-Schwellen ─────────────────────────────────────────────────────
_ROUGHNESS_REGRESSION_RATIO = 1.10  # 10% Zunahme → WARNING
_PUMPING_REGRESSION_RATIO = 1.20  # 20% Zunahme → WARNING (Pumpen erkannt)

# Fluktuationsstärke bleibt ein empirischer Proxy, kein normierter Messkern.
_VACIL_CALIBRATION = 50000.0  # Umrechnung rohes PSD-Integral → vacil


def _daniel_weber_frames(pressure: np.ndarray) -> np.ndarray:
    """Vektorisierte 47-Kanal-Rechnung; Tabellen aus dem gepinnten Referenzkern.

    Die Komponentenausbreitung und Hüllkurvenkorrelation folgen Daniel/Weber
    (1997). Gegen MoSQITo geprüft; keine Python-Schleife je Frequenz×Bark-Zelle.
    """
    from mosqito.sound_level_meter import comp_spectrum
    from mosqito.sq_metrics.roughness.roughness_dw._ear_filter_coeff import _ear_filter_coeff
    from mosqito.sq_metrics.roughness.roughness_dw._gzi_weighting import _gzi_weighting
    from mosqito.sq_metrics.roughness.roughness_dw._H_weighting import _H_weighting
    from mosqito.utils import amp2db, bark2freq, db2amp, freq2bark
    from mosqito.utils.LTQ import LTQ

    window = int(_ROUGHNESS_WINDOW_S * _ROUGHNESS_SR)
    frequencies = np.arange(1, window // 2 + 1) * _ROUGHNESS_SR / window
    bark = freq2bark(frequencies)
    ear_gain = db2amp(_ear_filter_coeff(bark), ref=1)
    threshold = LTQ(bark, reference="roughness")
    channel_bark = np.arange(1, 48) / 2
    excitation_floor = np.interp(
        bark2freq(channel_bark) * window / _ROUGHNESS_SR, np.arange(1, window // 2 + 1), threshold
    )
    modulation_weights = _H_weighting(window, _ROUGHNESS_SR)
    roughness_weights = _gzi_weighting(channel_bark)
    starts = list(range(0, len(pressure) - window + 1, window // 2))
    if starts[-1] != len(pressure) - window:
        starts.append(len(pressure) - window)
    values: np.ndarray = np.empty(len(starts), dtype=np.float64)
    channels = np.arange(47)[:, None]
    for frame, start in enumerate(starts):
        spectrum, _ = comp_spectrum(pressure[start : start + window], _ROUGHNESS_SR, window="blackman", db=False)
        spectrum = spectrum * ear_gain
        amplitudes = np.abs(spectrum)
        levels = amp2db(amplitudes, ref=20e-6)
        audible = np.flatnonzero(levels > threshold)
        if audible.size == 0:
            values[frame] = 0.0
            continue
        distances = channel_bark[None, :] - bark[audible, None]
        upper_slopes = np.minimum(-24 - 230 / frequencies[audible] + 0.2 * levels[audible], 0)
        excitation_db = levels[audible, None] + np.where(
            distances <= 0, 27 * distances, upper_slopes[:, None] * distances
        )
        spread = np.where(excitation_db > excitation_floor, db2amp(excitation_db, ref=20e-6), 0.0)
        lower = np.floor(2 * bark[audible]).astype(int) - 1
        upper = np.ceil(2 * bark[audible]).astype(int) - 1
        adjacent = np.clip(channels + np.where(upper > channels, 1, -1), 0, 46)
        excitation_amplitudes = np.where(
            (lower == channels) | (upper == channels),
            amplitudes[audible],
            spread[np.arange(len(audible)), adjacent],
        )
        excitation = np.zeros((47, window), dtype=np.complex128)
        excitation[:, audible] = excitation_amplitudes * (spectrum[audible] / amplitudes[audible])
        envelope = np.abs(np.fft.ifft(excitation, axis=1).real * window)
        mean_envelope = np.mean(envelope, axis=1)
        filtered = (
            2 * np.fft.ifft(np.fft.fft(envelope - mean_envelope[:, None], axis=1) * modulation_weights, axis=1).real
        )
        depth = np.divide(
            np.sqrt(np.mean(filtered**2, axis=1)),
            mean_envelope,
            out=np.zeros(47),
            where=mean_envelope > 0,
        )
        depth = np.minimum(depth, 1.0)
        centered = filtered - np.mean(filtered, axis=1, keepdims=True)
        norms = np.sum(centered**2, axis=1)
        denominator = np.sqrt(norms[:-2] * norms[2:])
        valid = np.all(filtered[:-2] != 0, axis=1) & np.all(filtered[2:] != 0, axis=1) & (denominator > 0)
        correlation = np.divide(
            np.sum(centered[:-2] * centered[2:], axis=1),
            denominator,
            out=np.zeros(45),
            where=valid,
        )
        correlation = np.clip(correlation, -1.0, 1.0)
        coherence = np.r_[np.ones(2), correlation] * np.r_[correlation, np.ones(2)]
        values[frame] = 0.25 * np.sum(roughness_weights * (depth * coherence) ** 2)
    return values


@dataclass
class ZwickerMetricsResult:
    """Ergebnis der Zwicker-Rauigkeits- und Fluktuationsstärken-Messung.

    Attributes:
        roughness_asper: Rauigkeit in asper. Typisch < 0.5 für restaurierte Musik.
        fluctuation_strength_vacil: Fluktuationsstärke in vacil. Typisch < 0.10 nach NR.
        roughness_regression: True wenn Rauigkeit nach Phase > vor Phase × 1.10.
        pumping_detected: True wenn Fluktuationsstärke > vor Phase × 1.20.
        roughness_asper_reference: Referenzwert (pre-phase) für Regression-Check.
        fluctuation_vacil_reference: Referenzwert (pre-phase) für Regression-Check.
    """

    roughness_asper: float = 0.0
    fluctuation_strength_vacil: float = 0.0
    roughness_regression: bool = False
    pumping_detected: bool = False
    roughness_asper_reference: float = 0.0
    fluctuation_vacil_reference: float = 0.0


def compute_roughness_asper(audio: np.ndarray, sr: int) -> float:
    """Daniel-Weber-Rauigkeit, Mittel über alle 200-ms-Fenster (50 % Overlap).

    Pegelannahme wie ``zwicker_loudness``: 0-dBFS-Sinus entspricht 100 dB SPL.
    Kurze Signale werden für die feste Modulationsauflösung mit Nullen ergänzt.
    Kein dauerabhängiges FFT-Energiesummen-Scaling und kein künstlicher Mess-Clip.
    """
    try:
        pressure = audio_to_pressure(audio, sr)
        if pressure.size == 0 or not np.any(pressure):
            return 0.0
        window = int(_ROUGHNESS_WINDOW_S * _ROUGHNESS_SR)
        if len(pressure) < window:
            pressure = np.pad(pressure, (0, window - len(pressure)))
        values = _daniel_weber_frames(pressure)
        if not np.isfinite(values).all():
            raise ValueError("Daniel-Weber-Messung liefert nichtendliche Rauigkeit")
        return float(np.mean(values))
    except (ImportError, ValueError, RuntimeError) as exc:
        logger.warning("Daniel-Weber-Rauigkeitsmessung nicht verfügbar: %s", exc)
        raise


def compute_fluctuation_strength_vacil(audio: np.ndarray, sr: int) -> float:
    """Berechnet die Fluktuationsstärke in vacil.

    Algorithmus (Zwicker & Fastl 1999, §10.2 vereinfacht):
      1. Mono-Konvertierung
      2. Hilbert-Transformation → obere Hüllkurve
      3. Welch-PSD der Hüllkurve
      4. Bereich 0.5–20 Hz extrahieren + Lorentz-Gewichtung um 4 Hz
      5. Gewichtetes PSD-Integral → vacil

    Args:
        audio: Mono oder Stereo-Signal.
        sr: Abtastrate. Mindestens 50 Hz für 4 Hz AM-Auflösung.

    Returns:
        Fluctuation Strength in vacil [0, 10].
    """
    try:
        audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
        if audio.ndim > 1:
            if audio.shape[0] == 2 and audio.shape[1] > 2:
                audio = audio.mean(axis=0)
            elif audio.shape[1] == 2 and audio.shape[0] > 2:
                audio = audio.mean(axis=1)
            else:
                audio = audio.mean(axis=0)
        audio = np.asarray(audio, dtype=np.float32)

        min_samples = max(int(sr * 0.5), 256)
        if len(audio) < min_samples:
            return 0.0

        # ── Hilbert-Hüllkurve ────────────────────────────────────────────────
        envelope = np.abs(_sp_signal.hilbert(audio.astype(np.float64)))
        envelope = np.maximum(envelope, 1e-12)

        # ── Welch-PSD der Hüllkurve ───────────────────────────────────────────
        # Für 0.5 Hz Auflösung: nperseg ≥ 2 × sr Samples (= 2 Sekunden)
        nperseg = min(int(sr * 2.0), max(512, len(envelope) // 2))
        nperseg = max(nperseg, 512)
        nperseg = min(nperseg, len(envelope))

        freqs_env, psd_env = _sp_signal.welch(
            envelope,
            fs=float(sr),
            nperseg=nperseg,
            noverlap=nperseg // 2,
            window="hann",
        )
        if not np.isfinite(psd_env).all():
            raise ValueError("Welch-Messung liefert nichtendliche Hüllkurvenleistung")

        # ── Fluktuations-Band 0.5–20 Hz ──────────────────────────────────────
        fluct_mask = (freqs_env >= _FLUCTUATION_MOD_HZ_LOW) & (freqs_env <= _FLUCTUATION_MOD_HZ_HIGH)
        if not fluct_mask.any():
            return 0.0

        fluct_freqs = freqs_env[fluct_mask]
        fluct_psd = psd_env[fluct_mask]

        # Lorentz-Gewichtung (Breitband-Sensitivitätskurve) mit Peak bei 4 Hz
        # W(f) = 1 / (1 + ((f - 4) / 4)^2)
        fluct_weight = 1.0 / (1.0 + ((fluct_freqs - _FLUCTUATION_PEAK_HZ) / 4.0) ** 2)

        total_weight = float(fluct_weight.sum())
        if total_weight < 1e-10:
            return 0.0

        raw_fluctuation = float(np.sum(fluct_weight * fluct_psd) / total_weight)
        if not np.isfinite(raw_fluctuation):
            raise ValueError("Fluktuationsmessung liefert nichtendliche Leistung")
        vacil = float(np.clip(raw_fluctuation * _VACIL_CALIBRATION, 0.0, 10.0))

        return vacil

    except (ImportError, ValueError, RuntimeError) as exc:
        logger.warning("Fluktuationsmessung nicht verfügbar: %s", exc)
        raise


def compute_zwicker_metrics(audio: np.ndarray, sr: int) -> ZwickerMetricsResult:
    """Berechnet Rauigkeit und Fluktuationsstärke für ein Audio-Signal.

    Args:
        audio: Mono oder Stereo-Signal.
        sr: Abtastrate in Hz.

    Returns:
        ZwickerMetricsResult mit asper- und vacil-Werten (ohne Regression-Flags).
    """
    asper = compute_roughness_asper(audio, sr)
    vacil = compute_fluctuation_strength_vacil(audio, sr)
    return ZwickerMetricsResult(
        roughness_asper=asper,
        fluctuation_strength_vacil=vacil,
        roughness_regression=False,
        pumping_detected=False,
    )


def check_roughness_regression(
    audio_pre: np.ndarray,
    audio_post: np.ndarray,
    sr: int,
) -> ZwickerMetricsResult:
    """Prüft ob eine Phase Rauigkeit oder NR-Pumpen eingeführt hat.

    Berechnet Zwicker-Metriken für pre- und post-phase Audio und vergleicht.
    Grenzwerte:
      - roughness_regression: roughness_post > roughness_pre × 1.10 (+10%)
      - pumping_detected: fluctuation_post > fluctuation_pre × 1.20 (+20%)

    Beide Flags sind non-blocking WARNINGs (kein Veto). Empfohlene Reaktion:
      - roughness_regression → Dry-Wet-Blend × 0.90
      - pumping_detected → Dry-Wet-Blend × 0.80

    Args:
        audio_pre: Signal vor der Phase.
        audio_post: Signal nach der Phase.
        sr: Abtastrate in Hz.

    Returns:
        ZwickerMetricsResult mit Regression-Flags und Referenzwerten.
    """
    try:
        pre_asper = compute_roughness_asper(audio_pre, sr)
        post_asper = compute_roughness_asper(audio_post, sr)

        pre_vacil = compute_fluctuation_strength_vacil(audio_pre, sr)
        post_vacil = compute_fluctuation_strength_vacil(audio_post, sr)

        roughness_regression = bool(post_asper > pre_asper * _ROUGHNESS_REGRESSION_RATIO)
        pumping_detected = bool(post_vacil > pre_vacil * _PUMPING_REGRESSION_RATIO)

        if roughness_regression:
            logger.warning(
                "§V42 Rauigkeits-Regression: pre=%.4f asper → post=%.4f asper (+%.1f%%) → Blend × 0.90",
                pre_asper,
                post_asper,
                100.0 * (post_asper / (pre_asper + 1e-10) - 1.0),
            )
        if pumping_detected:
            logger.warning(
                "§V42 NR-Pumpen erkannt: pre=%.5f vacil → post=%.5f vacil (+%.1f%%) → Blend × 0.80",
                pre_vacil,
                post_vacil,
                100.0 * (post_vacil / (pre_vacil + 1e-10) - 1.0),
            )

        return ZwickerMetricsResult(
            roughness_asper=post_asper,
            fluctuation_strength_vacil=post_vacil,
            roughness_regression=roughness_regression,
            pumping_detected=pumping_detected,
            roughness_asper_reference=pre_asper,
            fluctuation_vacil_reference=pre_vacil,
        )

    except Exception as exc:
        logger.debug("Pruefung_roughness_regression nicht blockierend: %s", exc)
        return ZwickerMetricsResult()
