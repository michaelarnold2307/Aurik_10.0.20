"""Vertragstests der P1-Regressions-Wurzel (2026-12-02): Closed-Loop-Stärke-Anker.

Wurzel-Befund (Dosis-Solver-Bericht `docs/reports/current/2026-11-28_dosis_solver_wohlklang_ordnung.md`
§7i): Commit `730c1638` (2026-11-19) führte den Closed-Loop-Regelkreis mit
einem Restorability-PRIOR (0,20–0,45) ein, der ab Phase 1 mit 70 % Gewicht
in die material-/defekt-basierte Stärke geblendet wurde — gemessene Stärken
fielen auf 0,25–0,46 (Hörrunden 2+3: Schaden gewinnt je 2/2). Diese Pins
verbieten den Befund:

1. `ClosedLoopState._compute_initial_strength` ist material-neutral 1.0
   (kein Restorability-Prior unter 1.0).
2. `strength_calibration_hub.closed_loop_blend_strength` mischt die gelernte
   Stärke NUR ein, wenn mindestens eine Phase gemessen wurde — ein
   ungemessener Prior hat keinen Einfluss auf die Defekt-Stärke.
"""

from __future__ import annotations

import math

import pytest

from backend.core.closed_loop_calibrator import ClosedLoopState
from backend.core.strength_calibration_hub import closed_loop_blend_strength


@pytest.mark.parametrize("rs", [0.0, 15.0, 30.0, 45.0, 65.0, 90.0, 100.0])
def test_initial_strength_ist_material_neutral(rs: float) -> None:
    state = ClosedLoopState(restorability_score=rs, transfer_chain_depth=3, material="vinyl")
    assert state.current_strength == pytest.approx(1.0)


def test_blend_ohne_messung_laesst_material_staerke_unveraendert() -> None:
    # Prior 0,30 darf die Defekt-Stärke 1.0 NICHT dämpfen (gemessener Befund).
    assert closed_loop_blend_strength(1.0, 0.30, 0) == pytest.approx(1.0)
    assert closed_loop_blend_strength(0.90, 0.45, 0) == pytest.approx(0.90)
    # Selbst im hold-Zustand: ohne Messung kein Einfluss.
    assert closed_loop_blend_strength(1.0, 1.0, 0) == pytest.approx(1.0)


def test_blend_mit_messung_nutzt_70_30() -> None:
    assert closed_loop_blend_strength(1.0, 0.40, 1) == pytest.approx(0.70 * 0.40 + 0.30 * 1.0)


def test_blend_kleinstabweichung_unveraendert() -> None:
    assert closed_loop_blend_strength(1.0, 0.99, 5) == pytest.approx(1.0)


def test_blend_grenzen() -> None:
    assert closed_loop_blend_strength(1.0, 0.0, 3) == pytest.approx(0.30)
    assert closed_loop_blend_strength(0.05, 0.0, 3) == pytest.approx(0.05)
    # Eingangs-Clipping (außerhalb [0,1]) bleibt deterministisch.
    assert closed_loop_blend_strength(1.5, -0.5, 3) == pytest.approx(0.30)


def test_blend_nan_sicher() -> None:
    # §0a (copilot-instructions.md): NaN im Material → 0.0; NaN im Gelernten → Material.
    assert closed_loop_blend_strength(float("nan"), 0.3, 1) == 0.0
    assert closed_loop_blend_strength(1.0, float("nan"), 1) == pytest.approx(1.0)
    assert math.isfinite(closed_loop_blend_strength(1.0, 0.3, 1))


def test_blend_deterministisch() -> None:
    # §G5 (copilot-instructions.md): gleiche Eingabe, gleiche Ausgabe.
    assert closed_loop_blend_strength(1.0, 0.5, 2) == closed_loop_blend_strength(1.0, 0.5, 2)
