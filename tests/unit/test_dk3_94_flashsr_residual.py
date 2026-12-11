"""§0b / D-K3-94: FlashSR-F4-Residual-Konsum — Vertragstests (modell-frei).

Pins für `backend/core/dsp/flashsr_residual.py` + Flag + phase_06-Einhängung:
HF-Brickwall @16 kHz, alpha=0 ⇒ exakt dsp (Never-worsen-Boden), Flag-Default AUS.
"""

from __future__ import annotations

import numpy as np
import pytest

from backend.core.dsp.flashsr_residual import flashsr_hf_residual, flashsr_residual_blend


def _ton(hz: float, sek: float = 0.2, sr: int = 48000) -> np.ndarray:
    t = np.arange(int(sek * sr), dtype=np.float32) / sr
    return (0.3 * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def test_hf_residual_passband_null() -> None:
    """10-kHz-Ton liegt UNTER der 16-kHz-Grenze ⇒ Hochband-Residual ≈ 0."""
    x = _ton(10_000)
    hf = flashsr_hf_residual(x, 48000)
    assert np.max(np.abs(hf)) < 1e-3


def test_hf_residual_hochband_erhalten() -> None:
    """20-kHz-Ton liegt ÜBER der Grenze ⇒ Residual trägt das Hochband."""
    x = _ton(20_000)
    hf = flashsr_hf_residual(x, 48000)
    assert np.max(np.abs(hf)) > 0.2


def test_blend_alpha_null_exakt_dsp() -> None:
    """alpha=0 ⇒ bit-identisch zum DSP-Eingang (Never-worsen-Boden, §G5 (GEBOTE.md))."""
    dsp = _ton(8_000)
    ml = _ton(20_000)
    out = flashsr_residual_blend(dsp, ml, alpha=0.0, sr=48000)
    assert np.array_equal(out, dsp)


def test_blend_alpha_eins_addiert_nur_hochband() -> None:
    """alpha=1: Passband bleibt Basis (nur >16 kHz des ML-Signals addiert)."""
    dsp = _ton(8_000)  # Basis-Passband
    ml = _ton(20_000)  # modelliertes Hochband
    out = flashsr_residual_blend(dsp, ml, alpha=1.0, sr=48000)
    # Das 8-kHz-Band von `ml` (hier 0) darf NICHT addiert werden;
    # das Ergebnis ist Basis + 20-kHz-Anteil von ml.
    assert np.max(np.abs(out - dsp)) > 0.2  # Hochband kam dazu
    # Und ein Passband-Signal in ml (10 kHz) wird NICHT durchgereicht:
    ml_mix = _ton(20_000) + _ton(10_000)
    out2 = flashsr_residual_blend(dsp, ml_mix, alpha=1.0, sr=48000)
    assert np.allclose(out2, out, atol=1e-3)


def test_flag_default_aus() -> None:
    """D-K3-94: Flag-Default AUS ⇒ Legacy-Pfad bit-identisch (§G5 (GEBOTE.md))."""
    import backend.core.music_model_flags as mf

    assert mf.use_flashsr_f4_residual is False
