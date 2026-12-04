"""tests/unit/test_phase_32_mono_to_stereo.py — §v10.700 I1."""

import numpy as np
import pytest

from backend.core.phases.phase_32_mono_to_stereo import MonoToStereoPhaseV2


@pytest.fixture
def phase():
    return MonoToStereoPhaseV2()


@pytest.fixture
def audio():
    rng = np.random.RandomState(42)
    t = np.linspace(0, 1, 48000, endpoint=False, dtype=np.float32)
    return (np.sin(2 * np.pi * 440 * t) * 0.5 + rng.randn(48000) * 0.01).astype(np.float32)


def test_returns_ndarray(phase, audio):
    result = phase.process(audio, sample_rate=48000, material_type="vinyl")
    assert isinstance(result.audio, np.ndarray)


def test_no_nan_inf(phase, audio):
    result = phase.process(audio, sample_rate=48000, material_type="vinyl")
    assert np.isfinite(result.audio).all()


def test_not_silent(phase, audio):
    result = phase.process(audio, sample_rate=48000, material_type="vinyl")
    assert float(np.sqrt(np.mean(result.audio**2))) > 1e-10


def test_length_preserved(phase, audio):
    result = phase.process(audio, sample_rate=48000, material_type="vinyl")
    assert len(result.audio) == len(audio)


def _legacy_cascade(signal_in: np.ndarray, order: int, seed: int) -> np.ndarray:
    """Referenz: das Verhalten VOR 2026-12-03 (globaler `np.random.seed` + globale Ziehung)."""
    from scipy import signal as sp_signal

    from backend.core.audio_utils import safe_filtfilt

    np.random.seed(seed)
    output = signal_in.copy()
    for _ in range(order):
        a = np.random.uniform(0.3, 0.7)
        b, a_coeff = [a, 1.0], [1.0, a]
        output = safe_filtfilt(b, a_coeff, output) if len(output) >= 9 else sp_signal.lfilter(b, a_coeff, output)
    return output


def test_cascaded_allpass_is_bit_identical_to_legacy_global_seed(phase, audio):
    """§G5 (copilot-instructions.md)/§V8 (copilot-instructions.md): lokaler Generator liefert exakt dieselbe Folge wie der frühere globale Seed."""
    produced = phase._apply_cascaded_allpass(audio, 48000, order=4, seed=1234)

    np.testing.assert_array_equal(produced, _legacy_cascade(audio, order=4, seed=1234))


def test_cascaded_allpass_leaves_global_rng_state_untouched(phase, audio):
    """§V8 (copilot-instructions.md) Song-Isolation: die Phase darf den globalen Zufallszustand nicht verstellen."""
    np.random.seed(777)
    before = np.random.get_state()

    phase._apply_cascaded_allpass(audio, 48000, order=3, seed=99)

    after = np.random.get_state()
    assert before[0] == after[0]
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]
