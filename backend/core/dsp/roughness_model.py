"""Kompatibilitäts-API für den gemeinsamen Daniel-Weber-Rauigkeitskern."""

from __future__ import annotations

import numpy as np

from backend.core.audio_layout import mono_mix
from backend.core.dsp.zwicker_metrics import compute_roughness_asper as _roughness


def compute_roughness_asper(x: np.ndarray, sr: int) -> float:
    """Rauigkeit in asper, nicht eine dauerabhängige relative FFT-Summe."""
    return _roughness(x, sr)


def roughness_rise_asper(x: np.ndarray, y: np.ndarray, sr: int) -> float:
    """Rauigkeits-Zuwachs von x → y (signed, Asper). Negativ = glatter."""
    x, y = mono_mix(x), mono_mix(y)
    n = min(len(x), len(y))
    r_x = compute_roughness_asper(x[:n], sr)
    r_y = compute_roughness_asper(y[:n], sr)
    return float(r_y - r_x)
