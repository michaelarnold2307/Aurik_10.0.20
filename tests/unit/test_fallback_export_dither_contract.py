"""§G4/§V5 (copilot-instructions.md) — Fallback-Exportpfade dithern und tragen das CD-Rauschprofil.

Audit-Tranche 2 (2026-12-12, D-K3-135): GUI-Format-Fallback, GUI-§0c-Degraded und
CLI-Fallback schrieben PCM_24 ohne Dither und ohne CD-Rauschprofil — Verstoß
gegen §V5 (copilot-instructions.md) („bei bit_depth < 32 MUSS noise-geformter TPDF-Dither“)
und §G4 (GEBOTE.md) („Jeder Export MUSS ein CD-charakteristisches Rauschprofil enthalten“).

Diese Suite pinnt:
  1. Die Bridge-Funktion ``prepare_export_audio`` (einziger erlaubter Weg für
     Frontend/CLI gemäß §V4 (copilot-instructions.md) Bridge-Verbot) wendet die
     AudioExporter-Kette an: CD-Profil → noise-geformter TPDF-Dither → libsndfile-Raster.
  2. Deterministisch (§G5 (GEBOTE.md)): gleicher Input ⇒ bit-identischer Output (Audio-Hash-Seed).
  3. Alle drei Fallback-Schreibstellen rufen die Bridge-Funktion auf
     (statische Quelltext-Pins, damit der Verstoß nicht wiederkehrt).
  4. 32-bit bleibt ditherfrei (§V5 (copilot-instructions.md): Dither nur für bit_depth < 32).
"""

import ast
import pathlib

import numpy as np
import pytest

from backend.api.bridge_audio import prepare_export_audio

_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent


def _sine(n: int = 48000, amp: float = 0.2, sr: int = 48000) -> np.ndarray:
    t = np.arange(n) / sr
    return (amp * np.sin(2 * np.pi * 997 * t)).astype(np.float32)


class TestPrepareExportAudio:
    def test_shape_and_range_preserved(self):
        audio = _sine()
        out = prepare_export_audio(audio, 48000, bit_depth=24)
        assert out.shape == audio.shape
        assert np.isfinite(out).all()
        assert float(np.max(np.abs(out))) <= 1.0

    def test_deterministic_same_input_bit_identical(self):
        audio = _sine()
        a = prepare_export_audio(audio, 48000, bit_depth=24)
        b = prepare_export_audio(audio, 48000, bit_depth=24)
        np.testing.assert_array_equal(a, b)

    def test_pcm24_quantized_to_libsndfile_raster(self):
        """Ausgang liegt auf dem PCM_24-Raster (k / 2^23) — dither-frei wäre ungerastert."""
        audio = _sine()
        out = prepare_export_audio(audio, 48000, bit_depth=24)
        raster = np.rint(out * float(2**23))
        np.testing.assert_allclose(raster, out * float(2**23), atol=1e-6)

    def test_bit_depth_32_is_dither_free_noop(self):
        audio = _sine()
        out = prepare_export_audio(audio, 48000, bit_depth=32)
        # 32 bit: kein Dither, nur CD-Profil + Clip; Werte nahezu unverändert
        assert float(np.max(np.abs(out - np.clip(audio, -1.0, 1.0)))) < 1e-3

    def test_silence_gets_no_cd_profile_but_dither_floor(self):
        """Digitale Stille: CD-Profil lässt sie unverändert (0,0); der §V5 (copilot-instructions.md)-Dither
        legt nur den Rauschboden (≤ 32 LSB @ 24 bit, unhörbar) — konsistent zum
        AudioExporter-Hauptpfad (gemessen 4–5 LSB)."""
        out = prepare_export_audio(np.zeros(48000, dtype=np.float32), 48000, bit_depth=24)
        assert float(np.max(np.abs(out))) <= 32 * float(2**-23)


class TestFallbackCallSitesPinned:
    """Statische Pins: die drei Fallback-Schreiber gehen über die Bridge-Funktion."""

    @staticmethod
    def _body(path: pathlib.Path) -> str:
        return path.read_text(encoding="utf-8")

    def test_gui_format_fallback_uses_bridge(self):
        src = self._body(_ROOT / "Aurik10" / "ui" / "modern_window.py")
        tree = ast.parse(src)
        fallback_writes = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "write"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "sf"
        ]
        assert fallback_writes, "GUI nutzt sf.write"
        # Beide Ersatz-Schreibstellen (Format-Fallback + §0c-degraded) müssen
        # prepare_export_audio aufrufen — es gibt genau 2 sf.write mit PCM_24.
        pcm24_writes = [
            n
            for n in fallback_writes
            if any(
                isinstance(k, ast.keyword)
                and k.arg == "subtype"
                and isinstance(k.value, ast.Constant)
                and k.value.value == "PCM_24"
                for k in n.keywords
            )
        ]
        assert len(pcm24_writes) >= 2
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in ("_prep_fb_export", "_prep_deg_export")
        ]
        assert len(calls) >= 2, "GUI-Ersatzpfade müssen prepare_export_audio aufrufen"

    def test_gui_fallback_and_degraded_import_prepare_export_audio(self):
        src = self._body(_ROOT / "Aurik10" / "ui" / "modern_window.py")
        assert "from backend.api.bridge import prepare_export_audio" in src
        # Der §V4-Bridge-Weg: GUI importiert NUR über backend.api.bridge
        assert "backend.core.dsp.powr_dither" not in src
        assert "backend.core.cd_noise_profile" not in src

    def test_cli_fallback_uses_bridge(self):
        src = self._body(_ROOT / "cli" / "aurik_cli.py")
        assert "from backend.api.bridge import prepare_export_audio" in src
        assert "backend.core.dsp.powr_dither" not in src
        assert "backend.core.cd_noise_profile" not in src
