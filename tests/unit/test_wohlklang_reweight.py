"""Unit-Tests für D3: konstruktive Per-Kontributor-Reparatur (REWEIGHT) im Enforcer.

Vertragstests T9–T13 des Rekalibrierungs-Designs
(`docs/reports/current/2026-11-26_rekalibrierung_design_lexikografische_staerke.md`)
und des D3-Implementierungsplans
(`docs/reports/current/2026-11-26_d3_Implementierungsplan_konstruktive_reparatur.md`).
Rein funktional — Fake-Probes, keine Modelle, kein Audio-Content.
"""

from __future__ import annotations

import numpy as np

from backend.core.wohlklang_ordnung_gate import (
    REWEIGHT,
    ROLLBACK,
    WohlklangOrdnungEnforcer,
)

# Verletzender Gesamt-Kandidat: brillanz (Tier 4) ↑ auf Kosten authentizitaet (Tier 1) ↓
VOLL_DELTAS = {"brillanz": 0.15, "authentizitaet": -0.05}
# Verursacher-Beitrag: trägt das Verletzungsmuster allein (⇒ Stärke 0)
PUSHER = {"brillanz": 0.15, "authentizitaet": -0.05}
# Unschädlicher Beitrag: nur Verbesserung (⇒ Stärke 1)
HELFER = {"authentizitaet": 0.02}


def _linear_probe(beitrag_deltas: dict[str, dict[str, float]]):
    """Lineares Modell: gewichtete Summe der Beitrags-Deltas (wie der Plan §4a)."""

    def probe(staerken: dict[str, float]) -> dict[str, float] | None:
        agg: dict[str, float] = {}
        for name, deltas in beitrag_deltas.items():
            s = float(staerken.get(name, 1.0))
            for g, v in deltas.items():
                agg[g] = agg.get(g, 0.0) + s * float(v)
        return agg

    return probe


def _beitraege(namen: list[str]) -> dict[str, np.ndarray]:
    return {n: np.zeros(4, dtype=np.float32) for n in namen}


DELTA_SET = {"pusher": PUSHER, "helfer": HELFER}


def test_t9_reweight_identifizierter_verursacher() -> None:
    """T9a: Richtungs-Verletzung mit identifiziertem Verursacher ⇒ REWEIGHT,
    unschädliche Beiträge bleiben (keine Voll-Rollback)."""
    enf = WohlklangOrdnungEnforcer()
    res = enf.enforce(
        VOLL_DELTAS,
        beitraege=_beitraege(["pusher", "helfer"]),
        beitrag_deltas=DELTA_SET,
        beitrags_probe=_linear_probe(DELTA_SET),
    )
    assert res.action == REWEIGHT
    assert res.action != ROLLBACK
    assert res.blend_factor == 1.0
    # Unschädlicher Beitrag NICHT gedrosselt
    assert "helfer" not in res.gedrosselte_beitraege


def test_t9b_verletzender_beitrag_wird_entfernt() -> None:
    """T9b: allein verletzender Beitrag ⇒ Stärke 0.0, übrige Beiträge erhalten."""
    enf = WohlklangOrdnungEnforcer()
    res = enf.enforce(
        VOLL_DELTAS,
        beitraege=_beitraege(["pusher", "helfer"]),
        beitrag_deltas=DELTA_SET,
        beitrags_probe=_linear_probe(DELTA_SET),
    )
    assert res.gedrosselte_beitraege == {"pusher": 0.0}


def test_t10_restverletzungen_null() -> None:
    """T10: nach REWEIGHT sind die Restverletzungen 0 und die Deltas sind die
    gemessenen des gedrosselten Zustands."""
    enf = WohlklangOrdnungEnforcer()
    res = enf.enforce(
        VOLL_DELTAS,
        beitraege=_beitraege(["pusher", "helfer"]),
        beitrag_deltas=DELTA_SET,
        beitrags_probe=_linear_probe(DELTA_SET),
    )
    assert res.residual_violations == 0
    # Gedrosselter Zustand = nur noch Helfer-Anteil
    assert res.enforced_deltas.get("authentizitaet") == 0.02
    assert res.enforced_deltas.get("brillanz") in (0.0, None)


def test_t11_ohne_beitraege_faellt_alter_pfad_durch() -> None:
    """T11: ohne Beitrags-Daten greift der alte Pfad (CAP→ROLLBACK) unverändert."""
    enf = WohlklangOrdnungEnforcer()
    res = enf.enforce(VOLL_DELTAS)
    assert res.action == ROLLBACK
    assert res.blend_factor == 0.0


def test_t11b_unvollstaendige_beitraege_faellt_durch() -> None:
    """T11b: fehlt ein Beitrag in `beitraege`, ist der konstruktive Pfad
    unvollständig ⇒ alter Pfad."""
    enf = WohlklangOrdnungEnforcer()
    res = enf.enforce(
        VOLL_DELTAS,
        beitraege=_beitraege(["helfer"]),  # pusher fehlt
        beitrag_deltas=DELTA_SET,
        beitrags_probe=_linear_probe(DELTA_SET),
    )
    assert res.action == ROLLBACK


def test_t12_deterministisch() -> None:
    """T12: gleiche Beiträge + gleiche Deltas ⇒ identische Drosselungs-Entscheidung (§G5 (copilot-instructions.md))."""
    ergaenzen = []
    for _ in range(2):
        res = WohlklangOrdnungEnforcer().enforce(
            VOLL_DELTAS,
            beitraege=_beitraege(["pusher", "helfer"]),
            beitrag_deltas=DELTA_SET,
            beitrags_probe=_linear_probe(DELTA_SET),
        )
        ergaenzen.append((res.action, dict(res.gedrosselte_beitraege), dict(res.enforced_deltas)))
    assert ergaenzen[0] == ergaenzen[1]


def test_t13_never_worsen_verhindert_reweight() -> None:
    """T13: fällt im gedrosselten Zustand ein Goal unter seine Basis, wird
    REWEIGHT nicht akzeptiert (streng) — Fallback-Rollback."""
    schlechter_probe = {"authentizitaet": 0.02, "natuerlichkeit": -0.01}
    res = WohlklangOrdnungEnforcer().enforce(
        VOLL_DELTAS,
        beitraege=_beitraege(["pusher", "helfer"]),
        beitrag_deltas=DELTA_SET,
        beitrags_probe=lambda _s: dict(schlechter_probe),
    )
    assert res.action != REWEIGHT
    assert res.action == ROLLBACK


def test_probe_die_verletzung_behaelt_wird_abgelehnt() -> None:
    """Die Akzeptanz ist mess-basiert: bleibt der gedrosselte Zustand
    verletzend, greift der Fallback."""
    res = WohlklangOrdnungEnforcer().enforce(
        VOLL_DELTAS,
        beitraege=_beitraege(["pusher", "helfer"]),
        beitrag_deltas=DELTA_SET,
        beitrags_probe=lambda _s: dict(VOLL_DELTAS),  # Reparatur ohne Wirkung
    )
    assert res.action == ROLLBACK


def test_t14_greedy_nullt_pusher_und_dropper() -> None:
    """T14-Greedy: kumulative Verletzung aus einzeln zulaessigen Beitraegen.
    Die Runden nullen erst den groessten Tier-3/4-Pusher (brillanz), dann den
    Tier-1-Dropper (Never-worsen), bis die gemessene Probe konform ist —
    unschaedliche Beitraege bleiben erhalten."""
    deltas = {
        "pusher": {"brillanz": 0.10},
        "dropper": {"authentizitaet": 0.10, "natuerlichkeit": -0.003},
        "helfer": {"authentizitaet": 0.02},
    }
    res = WohlklangOrdnungEnforcer().enforce(
        {"brillanz": 0.10, "authentizitaet": 0.12, "natuerlichkeit": -0.003},
        beitraege=_beitraege(["pusher", "dropper", "helfer"]),
        beitrag_deltas=deltas,
        beitrags_probe=_linear_probe(deltas),
    )
    assert res.action == REWEIGHT
    assert res.gedrosselte_beitraege == {"pusher": 0.0, "dropper": 0.0}
    assert "helfer" not in res.gedrosselte_beitraege


def test_t14_greedy_bounded_faellt_auf_rollback() -> None:
    """T14-Greedy bounded: hilft kein Nullen (Probe immer verletzend),
    faellt der alte Fallback (ROLLBACK) ein — keine Endlosschleife."""
    res = WohlklangOrdnungEnforcer().enforce(
        VOLL_DELTAS,
        beitraege=_beitraege(["pusher", "helfer"]),
        beitrag_deltas=DELTA_SET,
        beitrags_probe=lambda _s: dict(VOLL_DELTAS),
    )
    assert res.action == ROLLBACK
