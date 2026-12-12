"""Vertragstests energie_erhalt_makeup (Klasse A, Energie-Erhalt-Invariante)."""

from __future__ import annotations

import numpy as np

from backend.core.dsp.energie_erhalt import energie_erhalt_makeup


def _energie(x: np.ndarray) -> float:
    return float(np.sum(np.asarray(x, np.float64) ** 2))


def test_makeup_stellt_energie_wieder_her_und_erhaelt_verhaeltnis() -> None:
    rng = np.random.default_rng(1)
    ein = (rng.standard_normal((4800, 2)) * 0.05).astype(np.float32)
    aus = ein * np.array([1.0, 0.5], dtype=np.float32)
    korr, gain_db = energie_erhalt_makeup(ein, aus)
    assert gain_db > 0.0
    assert abs(_energie(korr) - _energie(ein)) / _energie(ein) < 1e-4
    np.testing.assert_allclose(korr[:, 1] / (aus[:, 1] + 1e-12), korr[:, 0] / (aus[:, 0] + 1e-12), rtol=1e-3)


def test_peak_guard_verhindert_clipping() -> None:
    ein = np.full((100, 2), 0.9, dtype=np.float32)
    aus = np.full((100, 2), 0.7, dtype=np.float32)
    korr, _ = energie_erhalt_makeup(ein, aus)
    assert float(np.max(np.abs(korr))) <= 0.999 + 1e-6


def test_energie_ueberschuss_wird_abgesenkt_und_gain_ist_begrenzt() -> None:
    ein = np.full((100, 2), 0.01, dtype=np.float32)
    aus = np.full((100, 2), 0.2, dtype=np.float32)
    _, gain_db = energie_erhalt_makeup(ein, aus)
    assert -3.0 - 1e-6 <= gain_db < 0.0


def test_degenerierte_energie_bleibt_unveraendert() -> None:
    stille = np.zeros((100, 2), dtype=np.float32)
    korr, gain_db = energie_erhalt_makeup(stille, stille)
    assert gain_db == 0.0 and korr is stille
