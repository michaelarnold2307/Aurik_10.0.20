"""Normative Durchsetzung der Energie-Erhalt-Invariante (Klasse A, 2026-12-08).

Taxonomie: docs/entwurf_phasen_invarianten_taxonomie.md, §1 Klasse A.
Sweep-Befund (Doppler stereo_imbalance, −5,8 dB Imbalance): phase_15
−17 %/−20 %/−30 %, phase_13 −7,7 %/+9,6 %, phase_33 −4…−8 %, phase_34
−27 %/+25 %/+24 % Bandenergie-Verlust/-Verschiebung — die Phasen
korrigierten Verhältnisse auf Kosten der Bandenergie („brillanz auf Kosten
von wärme“, DRT-10-Verletzung, Voll-Rollback). Fixe: gemeinsamer
Makeup-Gain + Peak-Guard. Diese Pins blocken ein stilles Zurückdrehen
fail-closed (Muster: test_perzeptive_schranke_norm.py).
"""

from __future__ import annotations

import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]

ENERGIE_TOLERANZ = 0.02  # ≤ 2 % Bandenergie-Delta (Peak-Guard-Sicherheitsmarge)

KORREKTUR_PHASEN = {
    "backend/core/phases/phase_15_stereo_balance.py": "StereoBalancePhaseV2",
    "backend/core/phases/phase_13_stereo_enhancement.py": "StereoEnhancementPhaseV2",
    "backend/core/phases/phase_33_stereo_width_limiter.py": "StereoWidthLimiterPhaseV2",
    "backend/core/phases/phase_34_mid_side_processing.py": "MidSideProcessing",
}


def _text(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def test_energie_erhalt_text_pins() -> None:
    """Klasse-A-Ratchet: Jede Korrektur-Phase trägt die Invariante im Quelltext."""
    for pfad in KORREKTUR_PHASEN:
        text = _text(pfad)
        assert "Energie-Erhalt-Invariante" in text, f"{pfad}: Invariante fehlt (Klasse A zurückgedreht)"
        assert "makeup" in text.lower() or "Makeup" in text, f"{pfad}: Makeup-Gain fehlt"
        assert "Peak" in text or "peak" in text, f"{pfad}: Peak-Guard fehlt"


def _energie_delta(eingang: np.ndarray, ausgang: np.ndarray) -> float:
    e_in = float(np.sum(np.asarray(eingang, np.float64) ** 2))
    e_out = float(np.sum(np.asarray(ausgang, np.float64) ** 2))
    if e_in <= 0.0:
        return 0.0
    return abs(e_out - e_in) / e_in


def _stereo_test_signal(n: int = 48000 * 2, imbalance_db: float = -6.0, seed: int = 7) -> np.ndarray:
    """Deterministisches Stereo-Testsignal mit L/R-Imbalance (§G5 (GEBOTE.md), Seed fix)."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, 2)).astype(np.float32) * 0.05
    x[:, 0] *= 10 ** (imbalance_db / 20)
    return x


def _run(pfad: str, audio: np.ndarray) -> np.ndarray:
    import importlib

    from backend.core.defect_scanner import MaterialType

    modul = importlib.import_module(pfad.replace("/", ".").replace(".py", ""))
    ph = getattr(modul, KORREKTUR_PHASEN[pfad])()
    try:
        res = ph.process(audio.copy(), 48000, material_type=MaterialType.VINYL, strength=1.0)
    except TypeError:
        res = ph.process(audio.copy(), 48000, material_type=MaterialType.VINYL, strength=1.0)
    return np.asarray(res.audio, np.float64)


def test_verhaltenspin_energie_erhalt_phase_15() -> None:
    audio = _stereo_test_signal(imbalance_db=-6.0, seed=7)
    out = _run("backend/core/phases/phase_15_stereo_balance.py", audio)
    assert _energie_delta(audio, out) <= ENERGIE_TOLERANZ, "phase_15: Bandenergie nicht erhalten"


def test_verhaltenspin_energie_erhalt_phase_13() -> None:
    audio = _stereo_test_signal(imbalance_db=-6.0, seed=11)
    out = _run("backend/core/phases/phase_13_stereo_enhancement.py", audio)
    assert _energie_delta(audio, out) <= ENERGIE_TOLERANZ, "phase_13: Bandenergie nicht erhalten"


def test_verhaltenspin_energie_erhalt_phase_33() -> None:
    audio = _stereo_test_signal(imbalance_db=-6.0, seed=23)
    out = _run("backend/core/phases/phase_33_stereo_width_limiter.py", audio)
    assert _energie_delta(audio, out) <= ENERGIE_TOLERANZ, "phase_33: Bandenergie nicht erhalten"


def test_verhaltenspin_energie_erhalt_phase_34() -> None:
    audio = _stereo_test_signal(imbalance_db=-6.0, seed=31)
    out = _run("backend/core/phases/phase_34_mid_side_processing.py", audio)
    assert _energie_delta(audio, out) <= ENERGIE_TOLERANZ, "phase_34: Bandenergie nicht erhalten"
