#!/usr/bin/env python3
"""§0b / D-K3-94: FlashSR-F4-Residual-Konsum — Passband bleibt Basis.

Befund D-K3-94: die FlashSR-Vollsignal-Resynthese (16k→48k) beschädigt das
Passband (raw meanΔSDR −4,61 dB); die Residual-Variante (Basis-Passband +
modelliertes Hochband) misst −0,03 dB. Dieses Modul liefert den gebuchten
Residual-Weg („Torch-direkt = Messung = Produktion“ — die ONNX-Artefakte
`flashsr.onnx`/`flashsr_f4.onnx` sind byte-identisch zum ALTEN Checkpoint und
werden NICHT konsumiert):

- `infer_flashsr_f4`: FASR (FastAudioSR, `models/flashsr/FastAudioSR/`) mit
  Basis `models/flashsr/models/upsampler.pth` + Finetune-state_dict
  `models/flashsr/best.pt` (sha256 im Report verifiziert: `97403806…`),
  CPU, deterministisch (§G5 (GEBOTE.md): eval + no_grad + float32, kein RNG).
- `flashsr_hf_residual`: FFT-Brickwall @ 16 kHz (exakt die Gate-Mess-Option
  `_residual`/`_band` aus `scripts/verify_flashsr_d3_gate.py`).
- `flashsr_residual_blend`: `dsp + alpha · hf_residual` — **alpha=0 ⇒ exakt
  dsp** (Never-worsen-Boden).

Kein Produktions-Flip: der Konsum ist hinter `use_flashsr_f4_residual`
(Default AUS ⇒ Legacy-Pfad bit-identisch, Import erst im AN-Zweig).
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parents[3]
_FASTAUDIOSR_DIR = _ROOT / "models" / "flashsr"
_BASIS = _FASTAUDIOSR_DIR / "models" / "upsampler.pth"
_FINETUNE = _FASTAUDIOSR_DIR / "best.pt"
_GRENZE_HF_HZ = 16000.0

_model = None
_state_sha: str | None = None


def _lade_modell():
    """Lazy-Singleton: FASR(Basis) + best.pt-state_dict, eval, CPU (§V6 (copilot-instructions.md))."""
    global _model, _state_sha
    if _model is not None:
        return _model
    import hashlib
    import sys

    import torch

    if str(_FASTAUDIOSR_DIR) not in sys.path:
        sys.path.insert(0, str(_FASTAUDIOSR_DIR))
    from FastAudioSR import FASR  # type: ignore[import-not-found]

    model = FASR(str(_BASIS))
    checkpoint = torch.load(str(_FINETUNE), map_location="cpu", weights_only=False)
    model.model.load_state_dict(checkpoint["model"])
    model.model.eval()
    _state_sha = hashlib.sha256(_FINETUNE.read_bytes()).hexdigest()[:16]
    _model = model
    logger.info("FlashSR-F4-Residual: Modell geladen (best.pt sha256 %s…)", _state_sha)
    return _model


def infer_flashsr_f4(audio_16k: np.ndarray) -> np.ndarray | None:
    """16-kHz-Mono → 48-kHz-Vollsignal (Torch-direkt, deterministisch)."""
    try:
        import torch

        model = _lade_modell()
        x = np.asarray(audio_16k, dtype=np.float32)
        if x.ndim > 1:
            x = x.mean(axis=0)
        with torch.no_grad():
            tensor = torch.from_numpy(x[None, None, :])
            out = model.model(tensor)
            if isinstance(out, tuple):
                out = out[0]
            out = out.detach().cpu().numpy()
        y: np.ndarray = np.asarray(out, dtype=np.float32).ravel()
        if y.size == 0 or not np.isfinite(y).all():
            logger.warning("FlashSR-F4-Residual: Inferenz leer/NaN — Ersatzpfad (§V6 (copilot-instructions.md))")
            return None
        return y
    except Exception as exc:
        logger.warning("FlashSR-F4-Residual: Inferenz fehlgeschlagen (%s) — Ersatzpfad", exc)
        return None


def flashsr_hf_residual(ml_48k: np.ndarray, sr: int) -> np.ndarray:
    """Modelliertes Hochband (>16 kHz) via FFT-Brickwall (Gate-identisch)."""
    est: np.ndarray = np.asarray(ml_48k, dtype=np.float64)
    spektrum: np.ndarray = np.fft.rfft(est, axis=0)
    freqs: np.ndarray = np.fft.rfftfreq(len(est), d=1.0 / float(sr))
    spektrum[freqs < _GRENZE_HF_HZ] = 0.0
    hf: np.ndarray = np.fft.irfft(spektrum, len(est), axis=0)
    ergebnis: np.ndarray = np.asarray(hf, dtype=np.float32)
    return ergebnis


def flashsr_residual_blend(dsp_48k: np.ndarray, ml_48k: np.ndarray, alpha: float, sr: int) -> np.ndarray:
    """`dsp + alpha · hf_residual` — alpha=0 ⇒ exakt dsp (Never-worsen-Boden)."""
    basis: np.ndarray = np.asarray(dsp_48k, dtype=np.float32)
    if alpha <= 0.0:
        return basis
    hf = flashsr_hf_residual(ml_48k, sr)
    if hf.shape != basis.shape:
        n = min(len(hf), len(basis))
        hf, basis = hf[:n], basis[:n]
    ergebnis: np.ndarray = np.asarray(basis + float(alpha) * hf, dtype=np.float32)
    return ergebnis
