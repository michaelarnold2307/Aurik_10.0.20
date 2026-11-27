"""Unit-Tests für D1: lexikografischer kumulativer Ordnungs-Check im ExcellenceOptimizer.

Vertragstests T2–T5, T14–T15 des Rekalibrierungs-Designs
(`docs/reports/current/2026-11-26_rekalibrierung_design_lexikografische_staerke.md`)
und des D1-Verdrahtungsplans
(`docs/reports/current/2026-11-26_d1_verdrahtungsplan_lexikografisches_constraint.md`).
Rein funktional mit synthetischen Goal-Vektoren — keine Modelle, kein Audio-Content.
"""

from __future__ import annotations

import numpy as np

from backend.core.excellence_optimizer import (
    ExcellenceResult,
    _core_regressions_between,
    _d1_kumulativer_ordnungs_guard,
    _ordnung_verletzt_kumulativ,
)


class _FakeChecker:
    """Goal-Messer mit vordefinierter Folge (für den Re-Anwendungs-Versuch)."""

    def __init__(self, folge: list[dict[str, float]]) -> None:
        self._folge = list(folge)
        self.aufrufe = 0

    def measure_all(self, audio: np.ndarray, sample_rate: int) -> dict[str, float]:
        self.aufrufe += 1
        if not self._folge:
            raise AssertionError("unerwarteter measure_all-Aufruf")
        if len(self._folge) == 1:
            return dict(self._folge[0])
        return dict(self._folge.pop(0))


def _audio(wert: float = 0.5) -> np.ndarray:
    return np.full(4, wert, dtype=np.float32)


URSPRUNG = {"authentizitaet": 0.80, "natuerlichkeit": 0.80, "brillanz": 0.40}


def test_ordnung_verletzt_kumulativ() -> None:
    """Basis-Helper: Verletzungs-Erkennung über das kanonische Gate."""
    assert _ordnung_verletzt_kumulativ({"brillanz": 0.10, "authentizitaet": -0.20})
    assert not _ordnung_verletzt_kumulativ({"brillanz": 0.02})
    assert not _ordnung_verletzt_kumulativ({})


def test_t2_massnahme_selbst_verletzend_wird_verworfen() -> None:
    """T2: Maßnahme, die kumulativ Stufe 1 senkt ⇒ verworfen (Stärke 0)."""
    result = ExcellenceResult()
    pre = _audio(0.5)
    new = _audio(0.7)
    goals_pre = dict(URSPRUNG)
    goals_new = {"authentizitaet": 0.70, "natuerlichkeit": 0.80, "brillanz": 0.50}  # brillanz↑ authentizitaet↓
    out, goals = _d1_kumulativer_ordnungs_guard(
        result, "harmonic_boost", pre, new, goals_pre, goals_new, URSPRUNG, _FakeChecker([]), 48000
    )
    assert np.array_equal(out, pre)
    assert goals == goals_pre
    assert "harmonic_boost[d1_ordnung]" in result.step_rejections


def test_t3_reine_verbesserung_bleibt() -> None:
    """T3: Maßnahme, die nur Tier-4 ohne Kosten verbessert ⇒ unverändert."""
    result = ExcellenceResult()
    pre = _audio(0.5)
    new = _audio(0.7)
    goals_pre = dict(URSPRUNG)
    goals_new = {"authentizitaet": 0.80, "natuerlichkeit": 0.80, "brillanz": 0.42}
    out, goals = _d1_kumulativer_ordnungs_guard(
        result, "harmonic_boost", pre, new, goals_pre, goals_new, URSPRUNG, _FakeChecker([]), 48000
    )
    assert np.array_equal(out, new)
    assert goals == goals_new
    assert result.step_rejections == []
    # Attribution wird trotzdem aufgezeichnet (§V6 (copilot-instructions.md))
    assert "harmonic_boost" in result.massnahmen_deltas


def test_t4_deterministisch() -> None:
    """T4: identischer Input ⇒ identische Entscheidung (§G5 (copilot-instructions.md))."""

    def einmal() -> tuple[np.ndarray, dict[str, float], list[str]]:
        result = ExcellenceResult()
        pre = _audio(0.5)
        new = _audio(0.7)
        goals_pre = dict(URSPRUNG)
        goals_new = {"authentizitaet": 0.70, "natuerlichkeit": 0.80, "brillanz": 0.50}
        out, goals = _d1_kumulativer_ordnungs_guard(
            result, "harmonic_boost", pre, new, goals_pre, goals_new, URSPRUNG, _FakeChecker([]), 48000
        )
        return out, goals, list(result.step_rejections)

    out_a, goals_a, rej_a = einmal()
    out_b, goals_b, rej_b = einmal()
    assert np.array_equal(out_a, out_b)
    assert goals_a == goals_b
    assert rej_a == rej_b


def test_t5_verwerfung_kehrt_bitgenau_zum_vor_zustand_zurueck() -> None:
    """T5: Never-worsen — die Projektion fügt keine neuen Drops ein."""
    result = ExcellenceResult()
    pre = _audio(0.5)
    new = _audio(0.7)
    goals_pre = {"authentizitaet": 0.80, "natuerlichkeit": 0.80, "brillanz": 0.40}
    goals_new = {"authentizitaet": 0.70, "natuerlichkeit": 0.80, "brillanz": 0.50}
    out, goals = _d1_kumulativer_ordnungs_guard(
        result, "micro_dynamics", pre, new, goals_pre, goals_new, goals_pre, _FakeChecker([]), 48000
    )
    assert np.array_equal(out, pre)  # bitgenau der Vor-Zustand
    assert goals == goals_pre


def test_t14_trigger_wird_zurueckgenommen() -> None:
    """T14-Trigger: Schritt 2 loest die kumulative Verletzung AUS (Vor-Zustand
    war konform) ⇒ Ruecknahme stellt den verifiziert konformen Vor-Zustand
    exakt wieder her — auch wenn der lokale Delta des Schritts unschuldig ist."""
    checker = _FakeChecker([])  # kein Skalierungs-Pfad mehr
    result = ExcellenceResult()
    pre2 = _audio(0.5)
    new2 = _audio(0.7)
    goals_pre2 = {
        "authentizitaet": 0.85,
        "natuerlichkeit": 0.75,
        "brillanz": 0.40,
    }  # Vor-Zustand konform (Tier-1-Tausch)
    goals_new2 = {"authentizitaet": 0.85, "natuerlichkeit": 0.75, "brillanz": 0.50}  # Schritt 2 loest aus
    out, goals = _d1_kumulativer_ordnungs_guard(
        result, "harmonic_boost", pre2, new2, goals_pre2, goals_new2, URSPRUNG, checker, 48000
    )
    assert np.array_equal(out, pre2)  # Trigger zurueckgenommen
    assert goals == goals_pre2
    assert "harmonic_boost[d1_trigger]" in result.step_rejections
    assert checker.aufrufe == 0


def test_t14_geerbte_verletzung_bleibt() -> None:
    """T14-Geerbt: der Vor-Zustand ist bereits verletzend und der Schritt ist
    lokal unschuldig ⇒ die Massnahme bleibt (kein Kassieren Unschuldiger,
    Re-Sweep-1-Lesson 5→8); Reparatur liegt bei D3."""
    checker = _FakeChecker([])  # darf nicht gerufen werden
    result = ExcellenceResult()
    pre2 = _audio(0.5)
    new2 = _audio(0.7)
    # Vor-Zustand bereits verletzend: brillanz↑ auf Kosten natuerlichkeit↓
    goals_pre2 = {"authentizitaet": 0.85, "natuerlichkeit": 0.75, "brillanz": 0.50}
    goals_new2 = {"authentizitaet": 0.85, "natuerlichkeit": 0.75, "brillanz": 0.55}  # lokal: nur brillanz↑
    out, goals = _d1_kumulativer_ordnungs_guard(
        result, "harmonic_boost", pre2, new2, goals_pre2, goals_new2, URSPRUNG, checker, 48000
    )
    assert np.array_equal(out, new2)  # Massnahme bleibt unveraendert
    assert goals == goals_new2
    assert result.step_rejections == []
    assert checker.aufrufe == 0


def test_t14_nur_lokal_verletzende_werden_kassiert() -> None:
    """T14-Gegenprobe: eine lokal verletzende Massnahme WIRD kassiert
    (allein verletzend kann nur schaden)."""
    result = ExcellenceResult()
    pre = _audio(0.5)
    new = _audio(0.7)
    goals_pre = dict(URSPRUNG)
    goals_new = {"authentizitaet": 0.70, "natuerlichkeit": 0.80, "brillanz": 0.50}  # lokal verletzend
    out, goals = _d1_kumulativer_ordnungs_guard(
        result, "harmonic_boost", pre, new, goals_pre, goals_new, URSPRUNG, _FakeChecker([]), 48000
    )
    assert np.array_equal(out, pre)
    assert "harmonic_boost[d1_ordnung]" in result.step_rejections


def test_t15_core_guard_unveraendert() -> None:
    """T15: der T6-1(A)-Kernziel-Guard bleibt unverändert (Regression)."""
    before = {"authentizitaet": 0.80, "natuerlichkeit": 0.80}
    after = {"authentizitaet": 0.70, "natuerlichkeit": 0.80}
    regs = _core_regressions_between(before, after)
    assert regs == ["authentizitaet:0.800->0.700"]
    # Kleiner Drop unterhalb der Schwelle (0.05) ⇒ keine Regression
    after_klein = {"authentizitaet": 0.78, "natuerlichkeit": 0.80}
    assert _core_regressions_between(before, after_klein) == []
