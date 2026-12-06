"""tests/unit/test_phase_63_intermodulation_reduction.py — §v10.700 I1."""

import numpy as np
import pytest

from backend.core.phases.phase_63_intermodulation_reduction import (
    _PROC_NFFT,
    IntermodulationReductionPhase,
    _apply_stft_mask,
    apply,
)


@pytest.fixture
def phase():
    return IntermodulationReductionPhase()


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


@pytest.mark.parametrize("samples_first", [False, True])
def test_active_imd_mono_layout_matches_flat_mono(phase, audio, samples_first):
    wrapped = audio[:, None] if samples_first else audio[None, :]
    settings = {"defect_scores": {"intermodulation_distortion": 0.9}}
    locations = {"intermodulation_distortion": [(0.30, 0.55)]}
    np.testing.assert_array_equal(
        apply(wrapped, 48000, **settings), apply(audio, 48000, **settings).reshape(wrapped.shape)
    )
    flat = phase.process(audio, defect_locations=locations, **settings)
    result = phase.process(wrapped, defect_locations=locations, **settings)
    assert 0 < result.metadata["repair_locality_coverage"] < 1
    np.testing.assert_array_equal(result.audio, flat.audio.reshape(wrapped.shape))


def test_stft_gain_applies_to_first_and_last_sample(audio):
    # Nicht hop-ausgerichtet; Halbierung ist auch an beiden Rändern exakt definiert.
    mask = np.full(_PROC_NFFT // 2 + 1, 0.5, dtype=np.float32)
    np.testing.assert_allclose(_apply_stft_mask(audio, mask, 48000), 0.5 * audio, atol=2e-7, rtol=1e-6)


@pytest.mark.parametrize("score,strength", [(0.0, 1.0), (0.9, 0.0), (0.9, 0.7)])
def test_no_notch_preserves_high_level_signal(phase, score, strength):
    audio = np.full(48000, 0.99, np.float32)
    out = phase.process(audio, strength=strength, defect_scores={"intermodulation_distortion": score})
    np.testing.assert_array_equal(out.audio, audio)


def test_sum_product_reduced_without_removing_its_two_carriers(phase):
    sr = 48000
    n = 49152
    carriers = np.array([34, 53]) * sr / 2048
    freqs = [*carriers, carriers.sum()]
    t = np.arange(n) / sr
    mix = sum(a * np.sin(2 * np.pi * f * t) for a, f in zip([0.3, 0.27, 0.09], freqs))
    mid = (mix + np.random.default_rng(42).normal(0, 0.001, n)).astype(np.float32)
    audio = np.stack((mid, mid * 0.85))
    kwargs = {"strength": 0.7, "defect_scores": {"intermodulation_distortion": 0.9}}
    out = phase.process(audio, sr, **kwargs).audio
    np.testing.assert_array_equal(out, phase.process(audio.T, sr, **kwargs).audio.T)
    bins = np.rint(np.asarray(freqs) * n / sr).astype(int)
    gains = np.abs(np.fft.rfft(out)[:, bins]) / np.abs(np.fft.rfft(audio)[:, bins])
    np.testing.assert_allclose(gains[:, :2], 1.0, atol=0.01)
    assert np.all(gains[:, 2] < 0.95)


def test_local_imd_preserves_high_level_audio_outside_the_repair(phase):
    sr = 48000
    t = np.arange(2 * sr) / sr
    f1, f2 = np.array([34, 53]) * sr / 2048
    mix = sum(a * np.sin(2 * np.pi * f * t) for a, f in zip([0.3, 0.27, 0.09], [f1, f2, f1 + f2]))
    audio = mix.astype(np.float32)
    audio[: sr // 4] = 0.99
    out = phase.process(
        audio,
        sr,
        strength=0.7,
        defect_scores={"intermodulation_distortion": 0.9},
        defect_locations={"intermodulation_distortion": [(0.8, 1.3)]},
    ).audio
    np.testing.assert_array_equal(out[: sr // 2], audio[: sr // 2])
    np.testing.assert_array_equal(out[3 * sr // 2 :], audio[3 * sr // 2 :])
    assert np.max(np.abs(out[sr : sr + sr // 5] - audio[sr : sr + sr // 5])) > 0.001
