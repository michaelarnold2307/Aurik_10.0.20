"""Regressionstest D-K3-169 C6: Onset-Messung des CD-Rauschprofils trennt Stufe, kurze und lange Blende."""

from __future__ import annotations

import numpy as np
import pytest

from backend.core import cd_noise_profile as cnp

SR = 48000


def _faded(duration_s: float, sr: int = SR) -> np.ndarray:
    n = sr * 6
    noise = np.random.default_rng(1).standard_normal(n) * 1e-4
    env = np.ones(n)
    start, k = 2 * sr, max(int(duration_s * sr), 1)
    env[:start] = 0.0
    env[start : start + k] = 0.5 - 0.5 * np.cos(np.pi * np.arange(k) / k)
    return noise * env


@pytest.mark.parametrize("sr", [8000, 16000, 44100, SR, 96000, 192000])
def test_onset_metric_separates_step_from_long_fade_and_stationary_noise(sr):
    stationary = np.random.default_rng(1).standard_normal(sr * 6) * 1e-4
    step = cnp._compute_onset_strength(_faded(0.001, sr), sr)
    long_fade = cnp._compute_onset_strength(_faded(0.5, sr), sr)
    flat = cnp._compute_onset_strength(stationary, sr)
    assert step > cnp._ONSET_WARN_THRESHOLD
    assert long_fade < cnp._ONSET_WARN_THRESHOLD
    assert flat < cnp._ONSET_WARN_THRESHOLD
    assert cnp._compute_onset_strength(_faded(0.001, sr)[::-1], sr) > cnp._ONSET_WARN_THRESHOLD
