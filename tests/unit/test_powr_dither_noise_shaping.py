"""Regressionstests D-K3-171 — TPDF + Error-Feedback-Noise-Shaping des Export-Dithers (§V5 (copilot-instructions.md), §III.8 (copilot-instructions.md)).

Pinnt die gemessene Physik des Kerns `powr_dither.apply_powr_dither`: Fehlerrückführung mit Dither in der
Schleife (Klirr nicht schlechter als TPDF, Rauschdichte im empfindlichen Band deutlich darunter), Raster-Treue
zu libsndfile (×2^(bit−1), Round-Trip über sf.write), Determinismus (§G5 (copilot-instructions.md)) und Gleichheit von numba- und Python-Pfad.
"""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from backend.core.dsp import powr_dither as pd

SR = 48000
SCALE16 = 32768.0


def _tone(level_dbfs: float, seconds: float = 2.0) -> np.ndarray:
    n = np.arange(int(SR * seconds))
    return (10 ** (level_dbfs / 20.0) * np.sin(2 * np.pi * 997.0 * n / SR)).astype(np.float64)


def _thd_db(y: np.ndarray, x_ref: np.ndarray) -> float:
    """Oberwellen-Leistung (2.–9. Harmonische von 997 Hz) relativ zur Grundwelle."""
    spec = np.abs(np.fft.rfft((y - y.mean()) * np.hanning(len(y)))) ** 2
    freqs = np.fft.rfftfreq(len(y), 1.0 / SR)

    def band(f0: float) -> float:
        return float(spec[(freqs > f0 - 30) & (freqs < f0 + 30)].sum())

    fund = band(997.0)
    harm = sum(band(997.0 * k) for k in range(2, 10))
    return 10.0 * np.log10(max(harm, 1e-30) / max(fund, 1e-30))


def _tpdf(x: np.ndarray, seed: int = 5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    d = rng.uniform(-0.5, 0.5, len(x)) + rng.uniform(-0.5, 0.5, len(x))
    return np.rint(x * SCALE16 + d) / SCALE16


def _band_density_db(err: np.ndarray, lo: float, hi: float) -> float:
    spec = np.abs(np.fft.rfft(err * np.hanning(len(err)))) ** 2
    freqs = np.fft.rfftfreq(len(err), 1.0 / SR)
    sel = (freqs >= lo) & (freqs < hi)
    return float(10.0 * np.log10(spec[sel].mean()))


@pytest.mark.parametrize("level", [-70.0, -90.0])
def test_distortion_not_worse_than_tpdf(level: float) -> None:
    x = _tone(level)
    shaped = np.asarray(pd.apply_powr_dither(x, SR, bit_depth=16, seed=11), dtype=np.float64)
    assert _thd_db(shaped, x) <= _thd_db(_tpdf(x), x) + 1.0


def test_sensitive_band_noise_well_below_tpdf() -> None:
    rng = np.random.default_rng(1)
    x = (0.01 * rng.standard_normal(SR * 4)).astype(np.float64)
    shaped = np.asarray(pd.apply_powr_dither(x, SR, bit_depth=16, seed=3), dtype=np.float64)
    gain = _band_density_db(_tpdf(x) - x, 2000.0, 5000.0) - _band_density_db(shaped - x, 2000.0, 5000.0)
    assert gain >= 10.0, f"2–5 kHz nur {gain:.1f} dB unter TPDF"


def test_output_is_on_the_libsndfile_grid_and_finite() -> None:
    x = np.concatenate([_tone(-20.0, 0.5), np.full(2000, 1.5), np.full(2000, -1.5), [np.nan, np.inf, -np.inf]])
    y = np.asarray(pd.apply_powr_dither(x, SR, bit_depth=16, seed=2), dtype=np.float64)
    assert np.all(np.isfinite(y))
    assert np.max(np.abs(y)) <= 1.0 + 1e-12
    np.testing.assert_allclose(y * SCALE16, np.rint(y * SCALE16), atol=1e-6)


@pytest.mark.parametrize(("bit_depth", "subtype"), [(16, "PCM_16"), (24, "PCM_24")])
def test_soundfile_round_trip_is_lossless_for_both_signs(bit_depth: int, subtype: str, tmp_path) -> None:
    """libsndfile bildet float→PCM per floor(x·2^(bit−1)) ab — der Kern muss auf diesem Raster liegen."""
    x = np.concatenate([_tone(-6.0, 0.5), _tone(-60.0, 0.5), np.full(500, 1.5), np.full(500, -1.5)])
    y = np.asarray(pd.apply_powr_dither(x, SR, bit_depth=bit_depth, seed=5), dtype=np.float64)
    path = tmp_path / "rt.wav"
    sf.write(str(path), y, SR, subtype=subtype)
    back, _ = sf.read(str(path), dtype="float64")
    np.testing.assert_array_equal(back, y)
    assert np.any(y < 0.0) and np.any(y > 0.0)


def test_deterministic_with_and_without_seed() -> None:
    x = _tone(-40.0, 0.5)
    np.testing.assert_array_equal(pd.apply_powr_dither(x, SR, seed=9), pd.apply_powr_dither(x, SR, seed=9))
    np.testing.assert_array_equal(
        pd.apply_powr_dither(x, SR), pd.apply_powr_dither(x, SR)
    )  # Hash-Seed (§G5 (copilot-instructions.md))
    assert not np.array_equal(pd.apply_powr_dither(x, SR, seed=9), pd.apply_powr_dither(x, SR, seed=10))


def test_stereo_shape_and_channel_independence() -> None:
    x = np.stack([_tone(-50.0, 0.5), np.zeros(int(SR * 0.5))], axis=1)
    y = np.asarray(pd.apply_powr_dither(x, SR, seed=4))
    assert y.shape == x.shape
    assert np.std(y[:, 0] - x[:, 0]) > 0.0
    assert np.std(y[:, 1]) > 0.0, "stiller Kanal erhält eigenen Dither (kein Übersprechen des Signals)"
    assert abs(np.corrcoef(y[:, 0] - x[:, 0], y[:, 1] - x[:, 1])[0, 1]) < 0.1


def test_24bit_returns_float64_on_the_24bit_grid() -> None:
    x = _tone(-30.0, 0.25)
    y = pd.apply_powr_dither(x, SR, bit_depth=24, seed=1)
    assert np.asarray(y).dtype == np.float64
    np.testing.assert_allclose(y * 8388608.0, np.rint(y * 8388608.0), atol=1e-4)


@pytest.mark.parametrize("sample_rate", [44100, 48000, 96000])
def test_noise_transfer_function_is_monic_and_minimum_phase(sample_rate: int) -> None:
    taps = np.asarray(pd.noise_shaping_taps(sample_rate))
    assert taps[0] == 1.0
    assert np.all(np.abs(np.roots(taps)) < 1.0), "NTF-Nullstellen innerhalb des Einheitskreises"


def test_numba_and_python_paths_are_bit_identical() -> None:
    rng = np.random.default_rng(0)
    x = 0.02 * rng.standard_normal(5000)
    dither = (rng.uniform(-0.5, 0.5, x.size) + rng.uniform(-0.5, 0.5, x.size)) / SCALE16
    taps = np.asarray(pd.noise_shaping_taps(SR), dtype=np.float64)
    ref = np.zeros(x.size)
    impl = np.zeros(x.size)
    pd._error_feedback_quantize_scalar(x, dither, taps, SCALE16, ref)
    pd._error_feedback_quantize_impl(x, dither, taps, SCALE16, impl)
    assert np.array_equal(ref, impl)


def test_noise_floor_reduction_report_matches_measurement() -> None:
    rep = pd.compute_noise_floor_reduction(SR)
    assert rep["2-5 kHz (Max. Empfindlichkeit)"] >= 10.0
    assert rep["10-20 kHz (Luft)"] < 0.0, "Formung verschiebt Rauschen ehrlich in den unempfindlichen Hochton"
