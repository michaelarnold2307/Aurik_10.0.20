"""Determinismus-Pins der behobenen Zufalls-Stellen (§G5 (copilot-instructions.md), Audit 2026-12-03).

Vorher zogen diese Produktions-Stellen ungeseedeten **globalen** ``np.random``-Zufall:
BW-Reconstructor (Griffin-Lim-Startphase, phase_06), AudioLDM2 (DDIM-Rauschen, Griffin-Lim,
Fallback-Rauschen; Tier 3 der Dropout-Kaskade), DiffWave (SDEdit-Anfangsrauschen), das TPDF-Dither des
Regulators sowie zwei Hilfsmodule. Gleicher Input + gleiche Version musste daher nicht zum gleichen Output
führen. Jetzt: lokaler Generator mit festem Seed — wiederholbar UND ohne Einfluss auf den globalen Zustand
(§V8 (copilot-instructions.md) Song-Isolation). Modell-frei; die Erzwingung am Gesamtbaum übernimmt Compliance-Regel R20.
"""

from __future__ import annotations

import numpy as np
import pytest


def _global_state() -> tuple:
    return np.random.get_state()


def _assert_global_state_untouched(before: tuple, after: tuple) -> None:
    assert before[0] == after[0]
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]


def test_bw_reconstructor_griffin_lim_is_repeatable_and_leaves_global_rng_alone() -> None:
    from plugins.bw_reconstructor_plugin import BWReconstructorPlugin

    plugin = object.__new__(BWReconstructorPlugin)  # kein Modell-Load nötig: nur die Griffin-Lim-Stufe
    mel = np.random.RandomState(3).rand(BWReconstructorPlugin._N_MELS, 12).astype(np.float32)
    np.random.seed(2026)
    before = _global_state()

    first = plugin._mel_to_audio(mel)
    second = plugin._mel_to_audio(mel)

    np.testing.assert_array_equal(first, second)
    _assert_global_state_untouched(before, _global_state())


def _silent_unet(sample: np.ndarray, *_cond: np.ndarray) -> np.ndarray:
    return np.zeros_like(sample)


def _ddim(seed: int | None = None, eta: float = 0.0) -> np.ndarray:
    from plugins.audioldm2_plugin import _ddim_scheduler

    kwargs = {} if seed is None else {"seed": seed}
    return _ddim_scheduler(
        _silent_unet,
        (1, 8, 4, 4),
        encoder_hidden_states_0=np.zeros((1, 2, 8), dtype=np.float32),
        encoder_hidden_states_1=np.zeros((1, 2, 8), dtype=np.float32),
        encoder_attention_mask_1=np.ones((1, 2), dtype=np.int64),
        num_inference_steps=3,
        guidance_scale=1.0,
        eta=eta,
        **kwargs,
    )


@pytest.mark.parametrize("eta", [0.0, 0.5])
def test_audioldm2_ddim_is_repeatable_and_seed_sensitive(eta: float) -> None:
    np.random.seed(11)
    before = _global_state()

    first, second, other = _ddim(eta=eta), _ddim(eta=eta), _ddim(seed=7, eta=eta)

    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, other)
    _assert_global_state_untouched(before, _global_state())


def test_audioldm2_fallback_noise_is_repeatable() -> None:
    from plugins.audioldm2_plugin import AudioLDM2Plugin

    plugin = object.__new__(AudioLDM2Plugin)
    np.random.seed(5)
    before = _global_state()

    first, second = plugin._fallback_noise(0.2), plugin._fallback_noise(0.2)

    np.testing.assert_array_equal(first, second)
    _assert_global_state_untouched(before, _global_state())


def test_audioldm2_griffin_lim_start_phase_is_repeatable() -> None:
    pytest.importorskip("librosa")
    from plugins.audioldm2_plugin import _mel_to_audio_griffin_lim

    mel = np.abs(np.random.RandomState(1).randn(513, 6)).astype(np.float32)
    np.random.seed(9)
    before = _global_state()

    first = _mel_to_audio_griffin_lim(mel, 16000, 160, n_iter=2, n_fft=1024)
    second = _mel_to_audio_griffin_lim(mel, 16000, 160, n_iter=2, n_fft=1024)

    np.testing.assert_array_equal(first, second)
    _assert_global_state_untouched(before, _global_state())


@pytest.mark.parametrize("bit_depth", [16, 24])
def test_regulator_dither_is_repeatable_and_seed_sensitive(bit_depth: int) -> None:
    from backend.core.regulator.mastering import dither

    audio = np.zeros(2048, dtype=np.float64)
    np.random.seed(4)
    before = _global_state()

    first, second, other = dither(audio, bit_depth), dither(audio, bit_depth), dither(audio, bit_depth, seed=1)

    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, other)
    _assert_global_state_untouched(before, _global_state())


def test_regulator_dither_float32_passthrough_unchanged() -> None:
    from backend.core.regulator.mastering import dither

    audio = np.linspace(-0.5, 0.5, 64)

    np.testing.assert_array_equal(dither(audio, 32), audio)


def test_ki_inpainting_noise_fill_is_repeatable_and_leaves_global_rng_alone() -> None:
    from backend.core.dsp.ki_inpainting import SpectralInpainter

    inpainter = SpectralInpainter(sr=16000)
    # Nicht-periodischer Kontext (weißes Rauschen) → Noise-Zweig der Kontext-Synthese
    base = np.random.RandomState(8).randn(8000).astype(np.float64) * 0.1
    np.random.seed(3)
    before = _global_state()

    first = inpainter._context_aware_fill(base.copy(), 3000, 3600)
    second = inpainter._context_aware_fill(base.copy(), 3000, 3600)

    np.testing.assert_array_equal(first, second)
    _assert_global_state_untouched(before, _global_state())
