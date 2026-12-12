"""Dynamische Lautheit über den gemeinsamen ISO-532-1-Kern.

Die frühere ERB-Potenzsumme war nicht in sone kalibriert (selbst Stille
lieferte 1765 sone). STL nutzt jetzt die normbasierte Zeitlautheit mit
derselben PCM/SPL-Annahme wie alle Lautheits-Gates. LTL ist eine zusätzliche
Projekt-Glättung. Der binaurale Zweig bleibt ein ausdrücklich unvalidierter
Inhibitions-Proxy, KEINE Implementierung von ISO 532-3/Moore-Glasberg.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from backend.core.audio_layout import to_channels_first
from backend.core.dsp.zwicker_loudness import _stationary_loudness, compute_time_varying_loudness

logger = logging.getLogger(__name__)

_TIME_STEP_S = 0.002
_LTL_ATTACK_S = 0.010
_LTL_DECAY_S = 0.100
_INHIBITION_MAX = 0.5
_DIOTIC_NORMALIZATION = 2.0 - _INHIBITION_MAX


@dataclass
class DynamicLoudnessResult:
    """DLM-Ergebnis: Sone-Werte plus binauraler Anteil."""

    stl_sone: float = 0.0
    stl_peak_sone: float = 0.0
    ltl_sone: float = 0.0
    loudness_range_sone: float = 0.0
    binaural_sone: float = 0.0
    binaural_advantage_db: float = 0.0
    per_band: list[float] = field(default_factory=list)
    measurement_valid: bool = False
    binaural_model: str | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "stl_sone": round(float(self.stl_sone), 3),
            "stl_peak_sone": round(float(self.stl_peak_sone), 3),
            "ltl_sone": round(float(self.ltl_sone), 3),
            "loudness_range_sone": round(float(self.loudness_range_sone), 3),
            "binaural_sone": round(float(self.binaural_sone), 3),
            "binaural_advantage_db": round(float(self.binaural_advantage_db), 3),
            "measurement_valid": self.measurement_valid,
            "loudness_model": "ISO_532_1_MoSQITo",
            "ltl_model": "project_smoothing",
            "binaural_model": self.binaural_model,
        }


def _measure(audio: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    result = compute_time_varying_loudness(audio, sr, hop_ms=_TIME_STEP_S * 1000)
    if not result.loudness_sone_t.size:
        logger.warning("Dynamische Lautheit: Signal zu kurz, Messung unbewiesen")
        return result.loudness_sone_t, np.zeros(24)
    _, specific = _stationary_loudness(audio, sr)
    bands: np.ndarray = specific.reshape(24, 10).mean(axis=1)
    return result.loudness_sone_t, bands


def _one_pole(x: np.ndarray, attack: float, decay: float, dt: float) -> np.ndarray:
    y: np.ndarray = np.zeros_like(x)
    prev = 0.0
    for i in range(len(x)):
        a = 1.0 - np.exp(-dt / attack) if x[i] > prev else 1.0 - np.exp(-dt / decay)
        prev = a * x[i] + (1.0 - a) * prev
        y[i] = prev
    return y


def dynamic_loudness(audio: np.ndarray, sr: int) -> DynamicLoudnessResult:
    """ISO-Zeitlautheit; Stereo-Downmix wie im kanonischen Messkern."""
    curve, bands = _measure(audio, sr)
    return _summarize(curve, bands)


def _summarize(curve: np.ndarray, bands: np.ndarray) -> DynamicLoudnessResult:
    if not curve.size:
        return DynamicLoudnessResult()
    return DynamicLoudnessResult(
        stl_sone=float(np.mean(curve)),
        stl_peak_sone=float(np.max(curve)),
        ltl_sone=float(np.mean(_one_pole(curve, _LTL_ATTACK_S, _LTL_DECAY_S, _TIME_STEP_S))),
        loudness_range_sone=float(np.percentile(curve, 95) - np.percentile(curve, 5)),
        per_band=[float(v) for v in bands],
        measurement_valid=True,
    )


def binaural_loudness(audio_stereo: np.ndarray, sr: int) -> DynamicLoudnessResult:
    """Unvalidierter binauraler Proxy aus zwei normbasierten Ohr-Lautheiten.

    Diotisch bleibt der ISO-Bezug erhalten. Die Betragskorrelation dient nur
    als Projekt-Näherung für Inhibition, nicht als ISO-532-3-Modell.
    Der logarithmische sone-Quotient bezieht sich auf das stärkere Ohr bei
    diotischer Wiedergabe, nie auf einen auslöschenden L/R-Downmix; kein SPL.
    """
    arr = to_channels_first(np.asarray(audio_stereo, dtype=np.float64))
    if arr.ndim == 1:
        return dynamic_loudness(arr, sr)
    if arr.ndim != 2 or arr.shape[0] != 2:
        raise ValueError("Binaurale Lautheit erwartet genau zwei Kanäle")
    if not np.isfinite(arr).all():
        logger.warning("Binaurale Lautheit: NaN/Inf im Eingang werden bereinigt")
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    left, left_bands = _measure(arr[0], sr)
    right, right_bands = _measure(arr[1], sr)
    denominator = float(np.linalg.norm(arr[0]) * np.linalg.norm(arr[1]))
    correlation = float(np.clip(abs(np.dot(arr[0], arr[1])) / denominator, 0.0, 1.0)) if denominator else 0.0
    weight = 1.0 - _INHIBITION_MAX * correlation
    combined = (np.maximum(left, right) + weight * np.minimum(left, right)) / _DIOTIC_NORMALIZATION
    bands = (np.maximum(left_bands, right_bands) + weight * np.minimum(left_bands, right_bands)) / _DIOTIC_NORMALIZATION
    result = _summarize(combined, bands)
    result.binaural_model = "project_proxy_not_iso_532_3"
    if result.measurement_valid:
        result.binaural_sone = result.stl_sone
        reference = max(float(np.mean(left)), float(np.mean(right)))
        if reference > 0 and result.stl_sone > 0:
            result.binaural_advantage_db = float(10.0 * np.log10(result.stl_sone / reference))
    return result
