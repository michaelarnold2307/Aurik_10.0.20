"""§v10.753 (2026-09-09): STFT-IF-basierte Wow&Flutter-Schätzung mit Harmonischen-Konsens.

Prinzip (klassische FM-Demodulation, blind auf Musik angewendet):
1. STFT → pro Frame die Momentanfrequenz IF(t, k) über Phasen-Differenzbildung
   (Frame-zu-Frame-Phasenvorschub vs. erwarteten Bin-Vorschub).
2. Harmonischen-Konsens: Die W&F-Abweichung ist für ALLE Teiltöne eines Klangs
   identisch → gewichtete Mittelung der IF-Abweichungen über ganzzahlige
   Vielfache des dominanten F0 (Gewicht = |X|²) — robust gegen Einzelton-Rauschen.
3. Konsens relativ zur vorgegebenen F0, sonst zur eigenen Median-Stimmung.

Deterministisch, kein ML, §G5 (copilot-instructions.md). Diagnose-Kandidat,
kein Nachweis, dass eine Tonhöhenbewegung technisch statt musikalisch ist.
Das 85-ms-Fenster eignet sich für langsamen Wow, nicht für beliebiges Flutter
oder unabhängige Stimmen einer polyphonen Aufnahme.

Mathematik: dphi = principal(arg(Z[t+1]·conj(Z[t])) − 2π·k·hop/N).
IF = f_bin + dphi·sr/(2π·hop); Cents = 1200·log2(IF/(h·F0)).
"""

from __future__ import annotations

import logging

import numpy as np

from backend.core.audio_layout import mono_mix, normalize_channels_first
from backend.core.dsp.bandlimited_resampler import bandlimited_warp

logger = logging.getLogger(__name__)

_NFFT = 4096
_HOP = 1024
_MAX_HARMONICS = 12
_WARP_BLOCK_SAMPLES = 65536


def _dominant_f0_hps(mag: np.ndarray, sr: int, bin_hz: float) -> np.ndarray:
    """Harmonic-Product-Spectrum F0-Schätzung pro Frame (vektorisiert, log-Domäne)."""
    # mag: (F, T); Produkt über Downsampling-Faktoren 1..4
    hps = np.log(mag + 1e-10)
    for d in (2, 3, 4):
        hps[: mag.shape[0] // d] += np.log(mag[::d] + 1e-10)[: hps.shape[0] // d]
    # Suchbereich: 50–400 Hz
    lo = max(1, int(50 / bin_hz))
    hi = min(mag.shape[0] - 1, int(400 / bin_hz))
    idx = np.argmax(hps[lo:hi], axis=0) + lo
    return idx.astype(np.float32) * bin_hz  # type: ignore[no-any-return]  # (T,)


def estimate_wow_flutter(
    audio: np.ndarray,
    sr: int,
    *,
    f0_hz: float | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Schätzt die W&F-Abweichungskurve.

    Returns:
        deviation_cents: (T,) Abweichung in Cents pro Frame (0 = kein W&F)
        frame_times:     (T,) Zeitpunkte in Sekunden
        confidence:      (T,) harmonischer Energieanteil, kein Defekt-Beweis
    """
    if sr <= 0:
        raise ValueError("Wow-Schätzung braucht eine positive Abtastrate")
    audio = np.asarray(audio, dtype=np.float64)
    if audio.ndim not in (1, 2):
        raise ValueError("Wow-Schätzung erwartet ein Mono- oder Mehrkanalsignal")
    if not np.isfinite(audio).all():
        logger.warning("Wow-Schätzung: nichtendliche Eingangswerte werden bereinigt")
        audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
    audio = mono_mix(audio)
    if len(audio) < _NFFT + _HOP:
        logger.debug("Wow-Schätzung: Signal zu kurz für zwei Phasenfenster")
        return np.zeros(0, np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32)
    win = np.hanning(_NFFT)
    from scipy.signal import hilbert
    from scipy.signal import stft as _stft

    _, stft_times, Z = _stft(
        audio,
        fs=sr,
        window=win,
        nperseg=_NFFT,
        noverlap=_NFFT - _HOP,
        boundary=None,
        padded=False,
        return_onesided=True,
    )
    T = Z.shape[1]

    bin_hz = sr / _NFFT
    bins = np.arange(Z.shape[0], dtype=np.float64)[:, None]
    cross = Z[:, 1:] * np.conj(Z[:, :-1])
    expected = 2.0 * np.pi * bins * _HOP / _NFFT
    phase_error = np.angle(cross * np.exp(-1j * expected))
    instantaneous_hz = bins * bin_hz + phase_error * sr / (2.0 * np.pi * _HOP)
    energy = np.abs(cross)
    if f0_hz is None:
        f0 = _dominant_f0_hps(np.abs(Z), sr, bin_hz)
        reference = np.full(T - 1, np.median(f0), dtype=np.float64)
    else:
        reference = np.asarray(f0_hz, dtype=np.float64)
        if reference.ndim == 0:
            reference = np.full(T - 1, float(reference), dtype=np.float64)
        elif reference.shape == (T,):
            reference = 0.5 * (reference[:-1] + reference[1:])
        elif reference.shape != (T - 1,):
            raise ValueError("F0 muss skalar sein oder zur STFT-Zeitachse passen")
    if not np.isfinite(reference).all() or np.any(reference <= 0) or np.any(reference >= sr / 2):
        raise ValueError("F0 muss endlich, positiv und unter Nyquist liegen")

    consensus = np.zeros(T - 1, np.float64)
    weight_sum = np.zeros(T - 1, np.float64)
    columns = np.arange(T - 1)
    analytic_frames = np.lib.stride_tricks.sliding_window_view(hilbert(audio), _NFFT)[::_HOP]
    sample_times = (np.arange(_NFFT) - _NFFT / 2) / sr
    for h in range(1, _MAX_HARMONICS + 1):
        center = np.rint(h * reference / bin_hz).astype(np.int64)
        valid = (center >= 1) & (center < Z.shape[0] - 1)
        candidates = np.clip(center[None, :] + np.arange(-1, 2)[:, None], 1, Z.shape[0] - 1)
        local_energy = energy[candidates, columns]
        peak = candidates[np.argmax(local_energy, axis=0), columns]
        # Bin-zentrierte Phase verwechselt AM mit FM bei Off-Bin-Tönen.
        # Die komplexe Projektion am verfeinerten Träger entfernt diesen Bias.
        carrier = float(np.median(instantaneous_hz[peak, columns]))
        if not 0 < carrier < sr / 2:
            continue
        projection = analytic_frames @ (win * np.exp(-2j * np.pi * carrier * sample_times))
        phase = np.angle(projection[1:] * np.conj(projection[:-1]) * np.exp(-2j * np.pi * carrier * _HOP / sr))
        measured = carrier + phase * sr / (2 * np.pi * _HOP)
        valid &= measured > 0
        ratio = np.divide(measured, h * reference, out=np.ones(T - 1), where=valid)
        weight = np.where(valid, np.sum(local_energy, axis=0), 0.0)
        consensus += weight * 1200.0 * np.log2(ratio)
        weight_sum += weight
    dev = np.divide(consensus, weight_sum, out=np.zeros_like(consensus), where=weight_sum > 0)
    if f0_hz is None and np.any(weight_sum > 0):
        dev -= np.median(dev[weight_sum > 0])
        dev[weight_sum == 0] = 0.0
    total_energy = energy.sum(axis=0)
    conf = np.divide(weight_sum, total_energy, out=np.zeros_like(weight_sum), where=total_energy > 0)
    frame_times = 0.5 * (stft_times[:-1] + stft_times[1:])
    return dev.astype(np.float32), frame_times.astype(np.float32), np.clip(conf, 0.0, 1.0).astype(np.float32)


def correct_wow_flutter(audio: np.ndarray, sr: int, deviation_cents: np.ndarray, frame_times: np.ndarray) -> np.ndarray:
    """Zeitvariante Resampling-Korrektur entlang der Abweichungskurve.

    Positive Abweichung bedeutet zu schnelle Quellphase. Deren integrierte
    Geschwindigkeit wird invertiert; Audio wird mit dem gemeinsamen Sinc-Kern
    interpoliert, nicht linear. Dauer und Kanalverhältnis bleiben erhalten.
    Eine konstante Verstimmung ist deshalb nicht korrigierbar.
    """
    original = np.asarray(audio)
    if original.ndim not in (1, 2) or sr <= 0:
        raise ValueError("Warp-Korrektur braucht Mono-/Mehrkanal-Audio und eine positive Abtastrate")
    if not np.isfinite(original).all():
        logger.warning("Warp-Korrektur: nichtendliche Eingangswerte werden bereinigt")
        original = np.nan_to_num(original, nan=0.0, posinf=0.0, neginf=0.0)
    channels, transposed = normalize_channels_first(original)
    n = channels.shape[-1]
    deviation = np.asarray(deviation_cents, dtype=np.float64)
    times = np.asarray(frame_times, dtype=np.float64)
    if deviation.ndim != 1 or times.shape != deviation.shape:
        raise ValueError("Warp-Kurve und Zeitachse müssen gleich lange Vektoren sein")
    if not np.isfinite(deviation).all() or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Warp-Kurve muss endlich und ihre Zeitachse streng aufsteigend sein")
    if deviation.size == 0:
        logger.warning("Warp-Korrektur ohne Messkurve: Signal bleibt unverändert")
    if deviation.size == 0 or n < 2 or not np.any(deviation):
        unchanged: np.ndarray = original.copy()
        return unchanged
    t_orig = np.arange(n) / sr
    rate = np.exp2(deviation / 1200.0)
    if not np.isfinite(rate).all() or np.any(rate <= 0):
        raise ValueError("Warp-Geschwindigkeit ist nicht darstellbar")
    rate_t = np.interp(t_orig, times, rate)
    t_new = np.concatenate(([0.0], np.cumsum(0.5 * (rate_t[:-1] + rate_t[1:])) / sr))
    t_target = np.linspace(0.0, t_new[-1], n)
    positions = np.interp(t_target, t_new, np.arange(n, dtype=np.float64))
    corrected = np.empty(channels.shape, dtype=np.float32)
    for channel, source in enumerate(channels):
        for start in range(0, n, _WARP_BLOCK_SAMPLES):
            stop = min(start + _WARP_BLOCK_SAMPLES, n)
            corrected[channel, start:stop] = bandlimited_warp(source, positions[start:stop], sr)
    restored: np.ndarray = corrected[0] if original.ndim == 1 else corrected.T if transposed else corrected
    return restored
