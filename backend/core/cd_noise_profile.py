"""
SOTA CD-Rauschprofil-Generator (§G8 (GEBOTE.md), §G15–§G19, §G30–§G45)

Wissenschaftliche Basis:
  Simultaneous masking (Zwicker & Fastl, 1999)
  Zeitlich lokal begrenzte Cosinus-Blenden
  Synthetisches Wandlerrauschen mit Höhenanhebung und Tieftonfärbung, kein Quantisierungsdither.

Pipeline: NACH allen Phasen, VOR Dithering (§G40).

Author: Aurik Development Team
Version: 10.0.6 SOTA
Date: 2026-07-13
"""

import hashlib
import logging
from typing import cast

import numpy as np

from backend.core.audio_layout import normalize_channels_first
from backend.core.dsp.zwicker_loudness import DB_SPL_FULL_SCALE

logger = logging.getLogger(__name__)

_CD_NOISE_FLOOR_DBFS_16BIT: float = -96.0
_CD_NOISE_FLOOR_DBFS_24BIT: float = -114.0  # 24-bit converter ENOB ≈ 19 bits (real-world ADC)
_CD_NOISE_MAX_DBFS: float = -85.0

# Masking: scientifically grounded thresholds
_MASKING_ASSUMED_DB_SPL: float = DB_SPL_FULL_SCALE
_MASKING_THRESHOLD_DBFS: float = -70.0  # §G44 (GEBOTE.md): 50-ms-RMS
_SILENCE_THRESHOLD_DBFS: float = -140.0  # true digital black only

_CROSSFADE_S: float = 0.5

# RMS window
_RMS_WINDOW_S: float = 0.050


def _compute_deterministic_seed(audio: np.ndarray) -> int:
    flat = np.asarray(audio, dtype=np.float32).flat[:4096]
    digest = hashlib.sha256(flat.tobytes()).digest()
    return int.from_bytes(digest[:8], byteorder="big") % (2**31)


def _hz_to_erb(hz):
    return 21.4 * np.log10(0.00437 * np.asarray(hz, dtype=np.float64) + 1.0)


def _compute_sliding_erb_gain(audio_mono, sr, noise_db=-96.0, segment_s=10.0):
    """§G57: Multi-segment ERB gain averaging for spectral adaptation.

    Instead of a single 2-second window, computes ERB gain from
    multiple 10-second segments and averages with Hanning weights.
    This adapts to songs that change spectral character over time.
    """
    n = len(audio_mono)
    seg_samples = int(segment_s * sr)
    if n < seg_samples * 2:
        return _compute_erb_band_gain(audio_mono, sr, noise_db)
    # Slide 10s windows with 50% overlap
    hop = seg_samples // 2
    n_segments = max(1, (n - seg_samples) // hop + 1)
    gains = []
    for i in range(n_segments):
        start = i * hop
        seg = audio_mono[start : start + seg_samples]
        g = _compute_erb_band_gain(seg, sr, noise_db)
        gains.append(g)
    # Average all gains (equal weight per segment)
    return np.mean(gains, axis=0)


def _compute_erb_band_gain(audio_mono, sr, noise_db=-96.0):
    n_fft, n_bins = 2048, 1025
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    mid = len(audio_mono) // 2
    seg_len = min(int(2.0 * sr), len(audio_mono) // 2)
    seg = audio_mono[max(0, mid - seg_len // 2) : max(0, mid - seg_len // 2) + seg_len].astype(np.float64)
    if len(seg) < n_fft:
        return np.ones(n_bins, dtype=np.float64)
    hop = n_fft // 2
    n_frames = (len(seg) - n_fft) // hop + 1
    win = np.hanning(n_fft)
    mag_mean = np.zeros(n_bins, dtype=np.float64)
    for i in range(n_frames):
        s = i * hop
        mag_mean += np.abs(np.fft.rfft(seg[s : s + n_fft] * win))
    mag_mean /= max(n_frames, 1)
    mag_db = 20.0 * np.log10(np.maximum(mag_mean, 1e-15))
    centers = np.array(
        [
            50,
            150,
            250,
            350,
            450,
            570,
            700,
            840,
            1000,
            1170,
            1370,
            1600,
            1850,
            2150,
            2500,
            2900,
            3400,
            4000,
            4800,
            5800,
            7000,
            8500,
            10500,
            13500,
            19500,
        ]
    )
    centers = centers[(centers > freqs[1]) & (centers < freqs[-1])]
    n_bands = len(centers)
    erb_c = _hz_to_erb(centers.astype(np.float64))
    bw = 24.7 * (4.37 * centers / 1000.0 + 1.0)
    band_levels = np.full(n_bands, -200.0)
    for i, (cf, b) in enumerate(zip(centers, bw)):
        m = (freqs >= cf - b / 2) & (freqs <= cf + b / 2)
        if np.any(m):
            band_levels[i] = np.max(mag_db[m])
    bin_erb = _hz_to_erb(freqs)
    mask_db = np.full(n_bins, -200.0)
    for i in range(n_bands):
        lv = band_levels[i]
        if lv < -140:
            continue
        dist = bin_erb - erb_c[i]
        spread = np.where(dist >= 0, lv - 25.0 * dist, lv + 10.0 * dist)
        mask_db = np.maximum(mask_db, spread)
    f = np.clip(freqs, 20.0, 20000.0)
    th_spl = (
        3.64 * (f / 1000.0) ** (-0.8)
        - 6.5 * np.exp(-0.6 * (f / 1000.0 - 3.3) ** 2)
        + np.where(f < 1000, 1e-3 * (f / 1000.0) ** 4, 0.0)
    )
    th_dbfs = np.clip(th_spl - _MASKING_ASSUMED_DB_SPL, -140.0, 0.0)
    mask_db = np.maximum(mask_db, th_dbfs)
    gain = (noise_db > mask_db).astype(np.float64)
    gain[mag_db > -40.0] = 0.0
    gain = np.convolve(gain, np.ones(3) / 3, mode="same")
    gain = np.clip(gain, 0.0, 1.0)
    gain[0] = 0.0
    return gain


def _apply_erb_gain_to_noise(noise, erb_gain):
    n_bins = len(erb_gain)
    erb_freqs = np.linspace(0, 0.5, n_bins)
    n_fft_full = 1
    while n_fft_full < len(noise):
        n_fft_full <<= 1
    n_full_bins = n_fft_full // 2 + 1
    full_freqs = np.linspace(0, 0.5, n_full_bins)
    gain_interp = np.interp(full_freqs, erb_freqs, erb_gain)
    spectrum = np.fft.rfft(noise.astype(np.float64), n=n_fft_full)
    spectrum *= gain_interp
    filtered = np.fft.irfft(spectrum, n=n_fft_full)[: len(noise)]
    orig_rms = float(np.sqrt(np.mean(noise.astype(np.float64) ** 2)))
    filt_rms = float(np.sqrt(np.mean(filtered**2)))
    if filt_rms > 1e-15:
        filtered *= orig_rms / filt_rms
    return filtered


def _generate_sota_cd_noise(
    n_samples: int,
    sr: int,
    bit_depth: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """SOTA CD-Wandler-Rauschmodell.

    Modelliert:
    1. Höhenanhebung des generierten Gauß-Rauschens (kein POW-r-Dither)
    2. Spektrallinie vor RMS-Normierung
    3. Tieftonanhebung unter 100 Hz
    """
    noise = rng.standard_normal(n_samples, dtype=np.float32)
    n_fft = 1
    while n_fft < n_samples:
        n_fft <<= 1
    spectrum = np.fft.rfft(noise.astype(np.float64), n=n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    shape = np.ones(len(freqs), dtype=np.float64)

    # 1. Progressive Höhenanhebung über 10 kHz
    knee = 10000.0
    above = freqs > knee
    if np.any(above):
        boost_db = 10.0 * (1.0 / (1.0 + np.exp(-(freqs[above] - 15000.0) / 1500.0)))
        shape[above] *= 10.0 ** (boost_db / 20.0)

    # 2. 1/f flicker below 100 Hz
    lf = freqs < 100.0
    if np.any(lf):
        f_lf = np.maximum(freqs[lf], 1.0)
        flicker_db = 3.0 * (1.0 - np.log10(f_lf) / 2.0)
        shape[lf] *= 10.0 ** (flicker_db / 20.0)

    # 3. Clock bleed: -120 dBFS pure tone at 22.05 kHz
    clock_bin = np.argmin(np.abs(freqs - 22050.0))
    if clock_bin < len(spectrum):
        clock_mag = 10.0 ** (-120.0 / 20.0) * float(n_fft)
        spectrum[clock_bin] += clock_mag * np.exp(1j * rng.uniform(0, 2 * np.pi))

    # §G18: Rolloff -3 dB/oct above 16 kHz
    rolloff = freqs > 16000.0
    if np.any(rolloff):
        octaves = np.log2(np.maximum(freqs[rolloff], 16000.0) / 16000.0)
        shape[rolloff] *= 10.0 ** (-3.0 * octaves / 20.0)

    shape[0] = 0.0
    spectrum *= shape
    shaped = np.fft.irfft(spectrum, n=n_fft)[:n_samples]

    target_dbfs = _CD_NOISE_FLOOR_DBFS_16BIT if bit_depth <= 16 else _CD_NOISE_FLOOR_DBFS_24BIT
    rms = float(np.sqrt(np.mean(shaped**2)))
    shaped *= (10.0 ** (target_dbfs / 20.0)) / max(rms, 1e-15)

    return cast(np.ndarray, shaped.astype(np.float32))


def _compute_masking_envelope(channels: np.ndarray, sr: int) -> np.ndarray:
    """500-ms-Cosinus nur *innerhalb* leiser Bereiche; laute Kanäle haben Vorrang."""
    n = channels.shape[-1]
    window = max(1, round(_RMS_WINDOW_S * sr))
    hop = max(1, window // 2)
    eligible = np.zeros((n + hop - 1) // hop, dtype=bool)
    for i, start in enumerate(range(0, n, hop)):
        frame = channels[..., start : start + window].astype(np.float64)
        power = float(np.max(np.mean(frame**2, axis=-1)))
        db = 10.0 * np.log10(max(power, 1e-30))
        eligible[i] = _SILENCE_THRESHOLD_DBFS <= db < _MASKING_THRESHOLD_DBFS

    edges = np.flatnonzero(np.diff(eligible, prepend=False, append=False)) * hop
    envelope: np.ndarray = np.zeros(n, dtype=np.float64)
    fade_n = max(1, round(_CROSSFADE_S * sr))
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(min(fade_n, n)) / fade_n))
    for start, stop in edges.reshape(-1, 2):
        stop = min(stop, n)
        region = envelope[start:stop]
        region[:] = 1.0
        k = min(fade_n, len(region))
        if start > 0:
            region[:k] = ramp[:k]
        if stop < n:
            region[-k:] = np.minimum(region[-k:], ramp[:k][::-1])
    return envelope


# Onset-Messung: zwei ~43-ms-Fenster (8 Frames; Referenz: Hop 256 bei 48 kHz).
# Referenzmessung 2026-12-12 (D-K3-169 C6): stationäres Rauschen 0,11, 500-ms-Cosinus-Blende 0,17,
# 50-ms-Blende 0,74, harte Stufe 0,88. Die frühere Frame-zu-Frame-Differenz auf einem schmalen
# 215-Hz–4,3-kHz-Band maß die Chi-Quadrat-Schwankung des Rauschens selbst (stationär 0,30 ≈ Stufe 0,33)
# und warnte deshalb bei jedem Export grundlos.
_ONSET_SMOOTH_FRAMES = 8
_ONSET_WARN_THRESHOLD = 0.35


def _compute_onset_strength(audio: np.ndarray, sr: int) -> float:
    hop = max(1, round(sr * 256 / 48000))
    n_fft = 4 * hop
    n_frames = 1 + (len(audio) - n_fft) // hop
    m = _ONSET_SMOOTH_FRAMES
    if n_frames < 2 * m:
        return 0.0
    win = np.hanning(n_fft)
    energies = np.array(
        [float(np.sum(np.abs(np.fft.rfft(audio[i * hop : i * hop + n_fft] * win)[1:]) ** 2)) for i in range(n_frames)],
        dtype=np.float64,
    )
    smooth = np.convolve(energies, np.ones(m) / m, mode="valid")
    peak = float(np.max(smooth))
    if peak < 1e-15:
        return 0.0
    step = np.abs(smooth[m:] - smooth[:-m])
    return float(np.max(step) / peak)


def inject_cd_noise_profile(
    audio: np.ndarray,
    sr: int,
    *,
    mode: str = "restoration",
    bit_depth: int = 16,
    seed: int | None = None,
) -> np.ndarray:
    """§G8 (GEBOTE.md): Injiziert SOTA CD-Rauschprofil mit psychoakustischer Maskierung.

    Das Rauschprofil wird NUR dort appliziert, wo das menschliche Ohr
    es wahrnimmt — d.h. in leisen Passagen unterhalb -70 dBFS (§G44).
    Cosinus-Blenden liegen innerhalb der leisen Passagen (§G41 (GEBOTE.md)).
    Position: NACH Pipeline, VOR Dithering (§G40).
    """
    arr = np.asarray(audio, dtype=np.float32)
    channels, transposed = normalize_channels_first(arr)
    if sr <= 0 or channels.ndim != 2 or channels.shape[0] not in (1, 2):
        raise ValueError(f"CD-Rauschprofil erwartet Mono/Stereo und positive Abtastrate: {arr.shape}, {sr}")
    if not np.isfinite(channels).all():
        raise ValueError("CD-Rauschprofil: nicht endliches Eingangssignal")
    if channels.shape[-1] == 0:
        return audio

    if seed is None:
        seed = _compute_deterministic_seed(channels.T)
    n = channels.shape[-1]
    envelope = _compute_masking_envelope(channels, sr)
    if not np.any(envelope):
        logger.info("CD-Noise [%s/%d-bit]: active: 0/%d (0.0%%) — keine freigegebene Passage", mode, bit_depth, n)
        return audio

    noise_db = _CD_NOISE_FLOOR_DBFS_16BIT if bit_depth <= 16 else _CD_NOISE_FLOOR_DBFS_24BIT
    result = channels.copy()
    for i, channel in enumerate(channels):
        channel_seed = seed if i == 0 else seed ^ 0x5A5A5A5A5A5A5A5A
        noise = _generate_sota_cd_noise(n, sr, bit_depth, np.random.default_rng(channel_seed))
        if bit_depth <= 16:
            noise = _apply_erb_gain_to_noise(noise, _compute_sliding_erb_gain(channel, sr, noise_db))
        active = (envelope > 0.0) & (np.abs(channel) >= 1e-12)
        result[i, active] = np.clip(channel[active] + noise[active] * envelope[active], -1.0, 1.0)

    residual = result - channels
    active_samples = int(np.count_nonzero(np.any(residual != 0.0, axis=0)))
    onset = max(_compute_onset_strength(delta, sr) for delta in residual)
    if onset > _ONSET_WARN_THRESHOLD:
        logger.warning(
            "CD-Rauschprofil: Onset des hinzugefügten Profils %.3f > %.2f trotz 500-ms-Blende (§G41 (GEBOTE.md))",
            onset,
            _ONSET_WARN_THRESHOLD,
        )

    # §G39: Monitoring
    snr_before = _compute_snr_db(arr)
    snr_after = _compute_snr_db(result)
    diff_max = float(np.max(np.abs(residual)))
    noise_peak_db = 20.0 * np.log10(max(diff_max, 1e-15))

    logger.info(
        "💿 CD-Noise SOTA [%s/%d-bit]: SNR %.1f -> %.1f dB | "
        "active: %d/%d (%.1f%%) | peak: %.1f dBFS | onset: %.4f | seed=%d",
        mode,
        bit_depth,
        snr_before,
        snr_after,
        active_samples,
        n,
        100.0 * active_samples / n,
        noise_peak_db,
        onset,
        seed,
    )

    return (result.T if transposed else result).reshape(arr.shape)


def _compute_snr_db(audio: np.ndarray) -> float:
    arr = np.asarray(audio, dtype=np.float32).ravel()
    p = float(np.max(np.abs(arr)))
    nf = float(np.percentile(np.abs(arr), 10))
    if p < 1e-10 or nf < 1e-15:
        return float("inf")
    return float(20.0 * np.log10(p / nf))
