"""§G5-Pins (N6, 2026-12-04): EINE Quelle für den Dither-Seed — kein Dither-Pfad nutzt einen Entropie-Generator.

Befund: `apply_powr_dither(seed=None)`, `backend.exporter.apply_dither(seed=None)` und der Codec-Dither in
`production_enhancements.py` zogen ihren Seed aus der OS-Entropie; der Export-Seed und der Vorschau-Seed hatten
verschiedene Verfahren. Seitdem gilt `powr_dither.deterministic_audio_seed` (derselbe Input ⇒ derselbe Seed).
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from backend.core.dsp.powr_dither import apply_powr_dither, deterministic_audio_seed, quantize_to_int

SR = 48000


def _previous_export_seed(audio: np.ndarray) -> int:
    """Das bisherige Verfahren des AudioExporter (Strided-Sample über das ganze Signal) — bit-identisch zu pinnen."""
    flat = np.ascontiguousarray(audio, dtype=np.float32).ravel()
    if flat.size == 0:
        return 0
    stride = max(1, flat.size // 65536)
    return int(hashlib.sha256(flat[::stride].tobytes()).hexdigest()[:16], 16) % (2**31)


@pytest.mark.parametrize("shape", [(1000,), (70000,), (200000,), (48000, 2)])
def test_seed_is_bit_identical_to_the_previous_export_seed(shape: tuple[int, ...]) -> None:
    audio = (np.random.default_rng(11).standard_normal(shape) * 0.1).astype(np.float32)
    assert deterministic_audio_seed(audio) == _previous_export_seed(audio)


def test_audio_exporter_keeps_its_name_as_an_alias_of_the_canonical_seed() -> None:
    pytest.importorskip("soundfile")
    from backend.core.audio_exporter import _deterministic_dither_seed

    assert _deterministic_dither_seed is deterministic_audio_seed


def test_seed_depends_on_content_and_handles_empty_input() -> None:
    a = np.zeros(48000, dtype=np.float32)
    b = a.copy()
    b[24000] = 0.5
    assert deterministic_audio_seed(a) != deterministic_audio_seed(b)
    assert deterministic_audio_seed(np.zeros(0, dtype=np.float32)) == 0


def test_unseeded_powr_dither_is_deterministic() -> None:
    audio = (np.random.default_rng(3).standard_normal(8192) * 0.01).astype(np.float32)
    np.testing.assert_array_equal(apply_powr_dither(audio, SR), apply_powr_dither(audio, SR))


def test_quantize_to_int_uses_the_canonical_seed() -> None:
    audio = (np.random.default_rng(5).standard_normal(8192) * 0.01).astype(np.float32)
    explicit = quantize_to_int(audio, 16, SR, seed=deterministic_audio_seed(audio))
    np.testing.assert_array_equal(quantize_to_int(audio, 16, SR), explicit)


def test_unseeded_exporter_dithers_are_deterministic() -> None:
    pytest.importorskip("mutagen")  # backend.exporter braucht mutagen (CI-Minimal-Umgebung)
    from backend.exporter import _apply_tpdf_dither, apply_dither

    audio = (np.random.default_rng(7).standard_normal(8192) * 0.01).astype(np.float32)
    np.testing.assert_array_equal(apply_dither(audio, 16), apply_dither(audio, 16))
    np.testing.assert_array_equal(_apply_tpdf_dither(audio, 16, seed=None), _apply_tpdf_dither(audio, 16, seed=None))


def test_codec_aware_processor_dither_is_deterministic() -> None:
    from backend.core import production_enhancements as pe

    keys = [key for key, profile in pe._CODEC_PROFILES.items() if profile.dither]
    assert keys, "mindestens ein Codec-Profil nutzt Dither"
    audio = (np.random.default_rng(9).standard_normal(SR) * 0.1).astype(np.float32)
    for key in keys:
        processor = pe.CodecAwareProcessor(key)
        np.testing.assert_array_equal(processor.process(audio, SR), processor.process(audio, SR))
