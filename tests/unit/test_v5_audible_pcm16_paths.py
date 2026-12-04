"""§V5 (copilot-instructions.md)/§G5 (copilot-instructions.md)-Pins für hörbare 16-bit-Ausgaben außerhalb des Exports.

Betrifft GUI-Snippets und Live-Vorschau. Befund 2026-12-04:
1. GUI-A/B-Snapshots und der Live-Vorschau-Snippet wurden nackt auf int16 abgeschnitten, entgegen
   §V5 (copilot-instructions.md); der Kommentar „Dither applied at export level“ traf dort nicht zu — es ist kein Export.
2. `get_live_preview` entpackte `audio, sr = load_audio_file(...)`, obwohl der Loader ein Dict liefert
   (`ValueError` → die Vorschau lieferte immer `None`; die mypy-Warnung war per `type: ignore[misc]` unterdrückt).
"""

from __future__ import annotations

import base64
import importlib
import io
import tempfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from backend.core.dsp.powr_dither import quantize_to_int

SR = 48000


def test_dither_keeps_sub_lsb_signal_without_exceeding_export_noise_and_is_deterministic() -> None:
    dc = np.full(SR, 0.3 / 32767.0, dtype=np.float32)  # 0,3 LSB Gleichanteil
    dithered = quantize_to_int(dc, 16, SR)
    naive = np.rint(dc * 32767.0).astype(np.int16)

    assert dithered.dtype == np.int16
    assert float(naive.mean()) == 0.0, "ohne Dither verschwindet das Sub-LSB-Signal vollständig"
    # Gemessen 0,17 LSB: der POW-r-Kern des Primär-Exports linearisiert Sub-LSB-Anteile nur teilweise
    # (Kleinsignal-Gain 0,57 bei 0,3 LSB, vgl. SOTA-Defizit-Register); ein nackter Schnitt liefert exakt 0.
    assert float(dithered.mean()) > 0.1, "mit Dither bleibt der Sub-LSB-Anteil im Mittel erhalten"
    error = dithered.astype(np.float64) - 0.3
    assert float(np.sqrt(np.mean(error**2))) < 1.0, "Dither darf nicht lauter sein als im Primär-Export (< 1 LSB RMS)"
    np.testing.assert_array_equal(dithered, quantize_to_int(dc, 16, SR))  # §G5 (copilot-instructions.md): gleiche Bytes


@pytest.mark.parametrize("shape", [(0,), (4800,), (4800, 2)])
def test_quantize_keeps_shape_and_survives_nan(shape: tuple[int, ...]) -> None:
    x = np.zeros(shape, dtype=np.float32)
    if x.size:
        x.flat[0] = np.nan
    out = quantize_to_int(x, 16)
    assert out.shape == shape
    assert out.dtype == np.int16


def test_quantize_supports_24_bit_and_rejects_other_depths() -> None:
    x = (0.5 * np.sin(2 * np.pi * 440 * np.arange(4800) / SR)).astype(np.float32)
    out = quantize_to_int(x, 24, SR)
    assert out.dtype == np.int32
    assert int(np.abs(out).max()) <= 8388607
    with pytest.raises(ValueError):
        quantize_to_int(x, 20, SR)


def _write_preview(directory: Path, seconds: float = 2.0) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    stereo = np.stack([0.25 * np.sin(2 * np.pi * 440 * t), 0.25 * np.sin(2 * np.pi * 660 * t)], axis=1).astype(
        np.float32
    )
    sf.write(directory / "aurik_live_preview.wav", stereo, SR, subtype="FLOAT")
    return stereo


@pytest.mark.parametrize("module", ["backend.api.bridge_audio", "backend.api.bridge"])
def test_get_live_preview_serves_a_dithered_snippet(
    module: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    mod = importlib.import_module(module)
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))  # nie die echte /tmp-Vorschau berühren
    reference = _write_preview(tmp_path)

    result = mod.get_live_preview(seek_s=0.5, duration_s=0.5)

    assert result is not None, "get_live_preview muss den Dict-Vertrag von load_audio_file bedienen"
    assert result["sample_rate"] == SR
    assert result["total_s"] == pytest.approx(2.0, abs=1e-3)
    snippet, sr = sf.read(io.BytesIO(base64.b64decode(result["audio_b64"])), dtype="int16", always_2d=True)
    assert sr == SR
    assert snippet.shape == (int(0.5 * SR), 2)
    expected = reference[int(0.5 * SR) : int(1.0 * SR)]
    # Quantisierung + POW-r-Dither des Primär-Exports: Spitze gemessen 1,4 LSB; die FIR-Variante aus
    # backend/exporter.py::apply_dither läge bei ≈ 13 LSB und würde hier auffallen.
    assert np.max(np.abs(snippet.astype(np.float32) / 32767.0 - expected)) < 3 / 32767.0
    assert result == mod.get_live_preview(seek_s=0.5, duration_s=0.5)  # §G5 (copilot-instructions.md): deterministisch


def test_get_live_preview_without_file_returns_none(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from backend.api import bridge_audio

    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    assert bridge_audio.get_live_preview() is None
