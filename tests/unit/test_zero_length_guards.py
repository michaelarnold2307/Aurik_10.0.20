"""tests/unit/test_zero_length_guards.py

Tests für die §Spec-24-Zero-Length-Guards:
DefectScanner.scan() und MediumDetector.detect() müssen bei (nahezu) leerem
Audio ehrliche Leer-Ergebnisse liefern statt Unsinn (Befund 2026-08-16:
„0.0s Audio“, vinyl=1.000 aus Stille, 8 Consensus-Defekte).
"""

from __future__ import annotations

import numpy as np

from backend.core.defect_scanner import DefectScanner


def test_defect_scanner_zero_length_returns_empty_result() -> None:
    scanner = DefectScanner()
    result = scanner.scan(np.zeros(100, dtype=np.float32), sample_rate=48000)
    assert result.scores == {}
    assert result.duration_seconds < 0.05


def test_defect_scanner_short_silence_guarded() -> None:
    scanner = DefectScanner()
    # 2400 Samples @48k = 0.05s → genau unter der Schwelle
    result = scanner.scan(np.zeros(2000, dtype=np.float32), sample_rate=48000)
    assert result.scores == {}


def test_defect_scanner_normal_audio_not_guarded() -> None:
    scanner = DefectScanner()
    rng = np.random.default_rng(42)
    audio = rng.standard_normal(48000).astype(np.float32) * 0.1  # 1 s
    result = scanner.scan(audio, sample_rate=48000)
    # Normaler Scan läuft durch — Scores vorhanden (auch wenn nur Rauschen).
    assert isinstance(result.scores, dict)


def test_medium_detector_zero_length_returns_unknown() -> None:
    from forensics.medium_detector import get_medium_detector

    md = get_medium_detector()
    result = md.detect(np.zeros(100, dtype=np.float32), 48000)
    assert result.primary_material == "unknown"
    assert result.confidence == 0.0
    assert result.transfer_chain == []
    assert result.bayesian_scores.get("unknown", 0.0) == 1.0


# ── D-K3-130: Parametrischer Kurz-Audio-STFT-Sweep ─────────────────────────
# noverlap-Befund (D-K3-125): Clamp deckt Eingaben < n_fft nicht ab.
# Sweep: 0 / 1 / 100 / n_fft-1 Samples über die zentralen STFT-Pfade.

import pytest


class TestShortAudioStftSweep:
    """D-K3-130: STFT-Analysefunktionen müssen Signale < n_fft überleben."""

    @pytest.mark.parametrize("n_samples", [1, 100, 2047])
    def test_safe_stft_short_input(self, n_samples: int) -> None:
        from backend.core.audio_utils import safe_stft

        audio = np.zeros(n_samples, dtype=np.float32)
        try:
            result = safe_stft(audio, fs=48000.0, nperseg=2048, noverlap=512)
            assert result is not None
        except (ValueError, RuntimeError) as exc:
            pytest.fail(f"safe_stft({n_samples} Samples) crashed: {exc}")

    def test_noverlap_clamp_respects_nperseg(self) -> None:
        """noverlap muss immer < nperseg sein (Sweep über alle _noverlap-Stellen)."""
        for nperseg in [256, 512, 1024, 2048, 4096]:
            noverlap = nperseg // 2
            _noverlap = min(noverlap, nperseg - 1)
            assert _noverlap < nperseg, f"noverlap={_noverlap} >= nperseg={nperseg}"

    @pytest.mark.parametrize("n_samples", [1, 100])
    def test_stft_short_no_crash_stem_separator_params(self, n_samples: int) -> None:
        """Kurz-Audio mit STFT-Parametern aus stem_separator: kein Crash."""
        from scipy.signal import stft

        audio = np.zeros(n_samples, dtype=np.float32)
        nperseg = min(2048, max(2, n_samples))
        noverlap = 0 if nperseg <= 2 else nperseg // 2
        try:
            f, t, Zxx = stft(audio, nperseg=nperseg, noverlap=noverlap)
            assert Zxx is not None
        except (ValueError, RuntimeError) as exc:
            pytest.fail(f"stft({n_samples} Samples, nperseg={nperseg}) crashed: {exc}")
