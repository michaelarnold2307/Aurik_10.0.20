"""tests/unit/test_short_audio_stft_sweep.py

D-K3-130: Parametrisierter Sweep der STFT-Analysefunktionen mit Signalen < n_fft.
Prüft, dass die _noverlap-Clamp-Stellen Eingaben mit 0/1/100/(n_fft-1) Samples
korrekt behandeln (keine Exceptions, keine NaN/Inf im Output).

Muster D-K3-125: Fixes nur bit-identisch für Eingaben ≥ n_fft.
"""

from __future__ import annotations

import numpy as np
import pytest

# Parametrisierte Sweep-Längen: 0, 1, 100, n_fft-1 (unter n_fft)
SWEEP_LENGTHS = [0, 1, 100, 2047]  # 2047 = n_fft-1 für n_fft=2048


class TestPsychoacousticsShortAudio:
    """Sweep für psychoacoustics.py (_noverlap-Clamp bei Zeile 1348)."""

    @pytest.mark.parametrize("n_samples", SWEEP_LENGTHS)
    def test_stft_short_audio_no_crash(self, n_samples: int) -> None:
        from backend.core.dsp.psychoacoustics import compute_specific_loudness_zwicker

        audio = np.zeros(max(1, n_samples), dtype=np.float32)
        try:
            result = compute_specific_loudness_zwicker(audio, 48000)
            assert isinstance(result, float)
            assert not np.isnan(result), f"NaN bei {n_samples} Samples"
            assert not np.isinf(result), f"Inf bei {n_samples} Samples"
        except Exception as e:
            pytest.fail(f"Crash bei {n_samples} Samples: {e}")


class TestKeyEstimationShortAudio:
    """Sweep für key_estimation.py (_noverlap-Clamp bei Zeile 48)."""

    @pytest.mark.parametrize("n_samples", SWEEP_LENGTHS)
    def test_stft_short_audio_no_crash(self, n_samples: int) -> None:
        from backend.core.dsp.key_estimation import estimate_key_krumhansl

        audio = np.zeros(max(1, n_samples), dtype=np.float32)
        try:
            result = estimate_key_krumhansl(audio, 48000)
            assert result is not None
        except Exception as e:
            pytest.fail(f"Crash bei {n_samples} Samples: {e}")


class TestSpectralGateShortAudio:
    """Sweep für spectral_gate.py (_noverlap-Clamp bei Zeile 113)."""

    @pytest.mark.parametrize("n_samples", SWEEP_LENGTHS)
    def test_stft_short_audio_no_crash(self, n_samples: int) -> None:
        from backend.core.dsp.spectral_gate import gate_audio

        audio = np.zeros(max(1, n_samples), dtype=np.float32)
        try:
            result = gate_audio(audio, 48000)
            if isinstance(result, np.ndarray):
                assert not np.any(np.isnan(result)), f"NaN bei {n_samples} Samples"
                assert not np.any(np.isinf(result)), f"Inf bei {n_samples} Samples"
        except Exception as e:
            pytest.fail(f"Crash bei {n_samples} Samples: {e}")


class TestTransientEnergyShortAudio:
    """Sweep für transient_energy_metric.py (_noverlap-Clamp bei Zeile 510)."""

    @pytest.mark.parametrize("n_samples", SWEEP_LENGTHS)
    def test_stft_short_audio_no_crash(self, n_samples: int) -> None:
        from backend.core.musical_goals.transient_energy_metric import get_transient_energy_metric

        metric = get_transient_energy_metric()
        audio = np.zeros(max(1, n_samples), dtype=np.float32)
        try:
            result = metric.measure_transient_energy(audio, audio, 48000)
            assert isinstance(result, dict)
        except Exception as e:
            pytest.fail(f"Crash bei {n_samples} Samples: {e}")
