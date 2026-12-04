"""Zentraler Stärke-Kalibrierungs-Hub (§V7 (copilot-instructions.md), §G188/§G190 (GEBOTE.md, Kat. XXV)).

Gegenmittel für zwei gemessene Wurzeln (Befunde 26.11.):

1. Feste MATERIAL_PROFILES-Kappen (ExcellenceOptimizer) — §G188 (GEBOTE.md) verbietet
   feste Prozent-/Stärke-Kappen je Medium/Inhalt (Workaround-Verbot §V7 (copilot-instructions.md)).
2. Enforcer-CAP, der Richtungs-Verletzungen mathematisch nie beheben kann
   (uniformes Blenden erhält das Vorzeichen-Muster bei jedem alpha,
   `DEFAULT_BLEND_ALPHAS`) ⇒ deterministischer Voll-Rollback.

Dieser Hub ist die EINE zentrale Stelle für Stärke-Entscheidungen (§V7 (copilot-instructions.md)):
Endstärke einer Maßnahme = Ordnungs-Fähigkeit (lexikografisch, Hörordnung §5 (hoerordnung.instructions.md))
× Evidenz-Skalierung (Posterior-Zuverlässigkeit, §G188 (GEBOTE.md)).

Scope-Abgrenzung (absichtlich): Der Hub entscheidet NUR über die
Wohlklang-ORDNUNG. Never-worsen (kein Goal unter seine Basis) bleibt beim
Arbiter/Enforcer (D3) — beide Achsen sind getrennt dokumentiert.

Deterministisch (§G5 (copilot-instructions.md)): kein RNG, kein time.time(),
sortierte Iteration, reine Funktionen ohne globalen Zustand.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np

from backend.core.wohlklang_ordnung_gate import _EPSILON, VIOLATION, WohlklangOrdnungGate

logger = logging.getLogger(__name__)


def _sauber(deltas: dict[str, float] | None) -> dict[str, float]:
    """NaN/Inf-Schutz (§0a (copilot-instructions.md)): nicht-finite Werte werden VERWORFEN (unbekannt),
    nicht als 0.0 behauptet — ein ungemessenes Goal ist keine Null-Änderung."""
    if not isinstance(deltas, dict):
        return {}
    out: dict[str, float] = {}
    for k in sorted(deltas):
        try:
            v = float(deltas[k])  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
        if math.isnan(v) or math.isinf(v):
            continue
        out[str(k)] = v
    return out


def closed_loop_blend_strength(
    material_strength: float,
    learned_strength: float,
    measured_phases: int,
    *,
    learned_weight: float = 0.70,
) -> float:
    """Closed-Loop-Blend (§v10.600): gelernte Stärke nur mit Mess-Evidenz einmischen.

    Wurzel-Befund 2026-12-02 (P1-Regressions-Forensik, Dosis-Solver-Bericht
    §7i): Commit `730c1638` (2026-11-19) führte den Regelkreis mit einem
    Restorability-PRIOR (0,20–0,45) ein, der ab Phase 1 mit 70 % Gewicht in
    die material-/defekt-basierte Stärke (≈1,0 auf Schadens-Titeln) geblendet
    wurde — gemessene Stärken fielen auf 0,25–0,46 (Hörrunden 2+3: Schaden
    gewinnt je 2/2). Ein UNGEMESSENER Prior darf die Defekt-Reparatur nicht
    dämpfen: ohne mindestens eine gemessene Phase bleibt die material-basierte
    Stärke unverändert; erst Messungen dürfen den Wert verschieben (§v10.600
    „quality_delta messen → anpassen“, Never-worsen-Boden).

    Deterministisch, NaN-sicher (§0a (copilot-instructions.md)); eine Quelle
    für die Closed-Loop-Blend-Entscheidung (§V7 (copilot-instructions.md)).
    """
    try:
        _mat = float(np.clip(material_strength, 0.0, 1.0))
    except (TypeError, ValueError):  # no-log: Zahlen-Sanitizer — 0.0 ist der vorgesehene fail-safe-Wert
        return 0.0
    if math.isnan(_mat) or math.isinf(_mat):
        return 0.0
    if int(measured_phases) < 1:
        return _mat
    try:
        _learned = float(np.clip(learned_strength, 0.0, 1.0))
    except (TypeError, ValueError):  # no-log: Zahlen-Sanitizer — Material-Stärke ist der vorgesehene Ersatz
        return _mat
    if math.isnan(_learned) or math.isinf(_learned):
        return _mat
    # Kleinst-Abweichung unverändert lassen (bisherige 0.03-Schwelle).
    if abs(_learned - _mat) <= 0.03:
        return _mat
    _blend = learned_weight * _learned + (1.0 - learned_weight) * _mat
    return float(np.clip(_blend, 0.05, 1.0))


def ordnungs_faehige_staerke(
    deltas: dict[str, float],
    *,
    threshold: float | None = None,
) -> float:
    """Maximale Stärke s ∈ {0.0, 1.0}, bei der s·deltas die Ordnung nicht verletzt.

    Richtungs-Befund (26.11.): uniformes Skalieren erhält das Vorzeichen-Muster —
    verletzt der Vektor die lexikografische Ordnung, existiert KEIN s > 0.
    Dann 0.0 (Maßnahme entfällt), sonst 1.0. Die Verletzungs-Erkennung läuft
    ausschließlich über das kanonische Gate (Layout-EINE-Quelle, §G9 (copilot-instructions.md)).
    """
    cleaned = _sauber(deltas)
    if not cleaned:
        return 0.0
    audit = WohlklangOrdnungGate().evaluate(cleaned, threshold=threshold)
    return 0.0 if audit.status == VIOLATION else 1.0


# Kontinuierliche Dosis-Stufen für die konstruktive Per-Kontributor-Dosierung
# (Hörordnung §5a/§5b (hoerordnung.instructions.md)). Deterministische feste
# Stufen analog DEFAULT_BLEND_ALPHAS (§G5 (copilot-instructions.md)): kein
# Sampling, kein RNG. Bei der strikten vorzeichen-basierten Ordnungs-Prüfung
# kollabieren Zwischenstufen für die verletzende Richtung praktisch auf 0.0 —
# die Stufen sind die §5b-Kalibrierungsfläche (Dosierungs-Kurve ist Konvention,
# §5b.4 (hoerordnung.instructions.md)) und halten die Suche deterministisch und bounded.
# Halbierungs-Kette bis 0,015625 (Befund 29.11.: bei Kosten ~ −0,20 endete
# die Suche an der 0,0625-Kante in All-Null = Rollback; konforme Teil-Dosen
# lagen darunter — die Stufen-Kette muss bis zur Hör-Schwelle reichen).
DOSIS_STUFEN: tuple[float, ...] = (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0)


def _stufe_fuer(wert: float) -> float:
    """Größte DOSIS-Stufe ≤ Wert (Start-Snapping; deterministisch)."""
    for stufe in DOSIS_STUFEN:
        if float(wert) >= stufe:
            return stufe
    return 0.0


def _dosis_push(deltas: dict[str, float]) -> float:
    """Größter Tier-3/4-Push eines Delta-Vektors (Reihenfolge-Kriterium der
    Dosis-Suche; keine Stärke-Entscheidung — nur Reihenfolge, §V7 (copilot-instructions.md)
    (copilot-instructions.md))."""
    if not deltas:
        return 0.0
    from backend.core.goal_priority_protocol import GoalPriorityProtocol

    return max(
        (
            float(_v)
            for _g, _v in deltas.items()
            if float(_v) > 0 and int(GoalPriorityProtocol.HEARING_TIER_MAP.get(str(_g), 3)) >= 3
        ),
        default=0.0,
    )


def ordnungs_dosis(
    massnahmen: dict[str, dict[str, float]],
    *,
    start_staerken: dict[str, float] | None = None,
    threshold: float | None = None,
) -> dict[str, float]:
    """Deterministische Dosis-Suche über `DOSIS_STUFEN` (lineare Vorhersage).

    Findet die maximal-konstruktive Stärke je Maßnahme, sodass die LINEAR
    vorhergesagten Gesamt-Deltas ``Σ sⱼ·δⱼ`` (a) die lexikografische Ordnung
    nicht verletzen und (b) kein Goal unter seine Basis drücken (Never-worsen).
    Akzeptanz ist NIE die Vorhersage — sie wird vom Enforcer über die
    gemessene Probe verifiziert (§5a.3 (hoerordnung.instructions.md)); diese
    Funktion ist der deterministische Such-Lenker (§G5 (copilot-instructions.md)).

    Start: `start_staerken` (z. B. `kalibriere`-Ausgang, binär) wird auf die
    nächstkleinere Stufe geschnappt; Maßnahmen mit Start 0.0 bleiben 0.0
    (individuell verletzende Beiträge sind bereits entfernt).

    Suche: solange die Vorhersage nicht konform ist, wird die Maßnahme mit dem
    größten Tier-3/4-Push (Tie: Name, sortiert) eine Stufe abwärts dosiert.
    Bounded: max. (len(DOSIS_STUFEN)-1) Schritte je Maßnahme.

    Returns: {name: Stärke} für ALLE Maßnahmen (auch unveränderte 1.0/0.0).
    """
    staerken: dict[str, float] = {}
    start = {str(k): float(v) for k, v in (start_staerken or {}).items()}
    for name in sorted(massnahmen):
        deltas = massnahmen.get(name)
        if not isinstance(deltas, dict) or not _sauber(deltas):
            staerken[str(name)] = 0.0
            continue
        if str(name) in start:
            # Explizite Start-0.0 (kalibriere: individuell verletzend) bleibt 0.0.
            _sv = float(start[str(name)])
            staerken[str(name)] = _stufe_fuer(_sv) if _sv > 0.0 else 0.0
        else:
            staerken[str(name)] = 1.0

    def _vorhersage() -> dict[str, float]:
        agg: dict[str, float] = {}
        for name in sorted(massnahmen):
            deltas = massnahmen.get(name)
            if not isinstance(deltas, dict):
                continue
            s = staerken.get(str(name), 0.0)
            if s <= 0.0:
                continue
            for g, v in deltas.items():
                try:
                    vf = float(v)
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(vf) or vf == 0.0:
                    continue
                agg[str(g)] = agg.get(str(g), 0.0) + s * vf
        return agg

    def _konform(deltas: dict[str, float]) -> bool:
        cleaned = _sauber(deltas)
        if not cleaned:
            return True  # nichts vorhergesagt — Verifikation bleibt mess-basiert
        audit = WohlklangOrdnungGate().evaluate(cleaned, threshold=threshold)
        if audit.status == VIOLATION:
            return False
        # Never-worsen mit derselben Relevanz-Schwelle wie das Gate (§5b.4
        # (hoerordnung.instructions.md)-Kalibrierungshebel; Befund 28.11.):
        # Mikro-Kosten unterhalb der Schwelle sind kein wirksamer Verlust.
        _schwelle = max(_EPSILON, abs(float(threshold)) if threshold is not None else 0.0)
        return not any(_v < -_schwelle for _v in cleaned.values())

    kandidaten = [n for n in sorted(massnahmen) if staerken.get(str(n), 0.0) > 0.0]
    max_schritte = (len(DOSIS_STUFEN) - 1) * len(kandidaten) + 1
    for _schritt in range(max_schritte):
        vorh = _vorhersage()
        if _konform(vorh):
            return dict(staerken)
        nxt = min(
            (n for n in kandidaten if staerken.get(str(n), 0.0) > 0.0),
            key=lambda n: (-_dosis_push(dict(massnahmen[n])), str(n)),
            default=None,
        )
        if nxt is None:
            break
        idx = next(
            (i for i, stufe in enumerate(DOSIS_STUFEN) if abs(stufe - staerken[str(nxt)]) < 1e-12),
            -1,
        )
        if idx < 0 or idx + 1 >= len(DOSIS_STUFEN):
            kandidaten.remove(nxt)
            continue
        staerken[str(nxt)] = DOSIS_STUFEN[idx + 1]
    return dict(staerken)


def evidenz_skalierte_staerke(
    mess_unsicherheit: float,
    *,
    max_staerke: float = 1.0,
) -> float:
    """§G188: Unsicherheit skaliert die Stärke als Evidenzqualität.

    Posterior-Zuverlässigkeit r = 1/(1+u): belastbare Messung (u→0) ⇒ r→1
    (volle Kompensation des gemessenen, reparaturwürdigen Defekts), unsichere
    Messung ⇒ r→0. Monoton fallend, deterministisch, keine festen Prozent-Kappen.
    """
    u = max(0.0, float(mess_unsicherheit))
    m = max(0.0, float(max_staerke))
    return m / (1.0 + u)


def kalibriere(
    massnahmen: dict[str, dict[str, float]],
    unsicherheiten: dict[str, float] | None = None,
    *,
    threshold: float | None = None,
    max_staerke: float = 1.0,
) -> dict[str, float]:
    """Zentraler Einstieg: finale Stärke je Maßnahme = Ordnungs-Fähigkeit × Evidenz.

    Args:
        massnahmen: {name: Goal-Delta-Vektor bei voller Stärke}
        unsicherheiten: {name: Mess-Unsicherheit ≥ 0} (fehlend ⇒ 0.0)
        threshold: optionale Delta-Schwelle (an das Gate durchgereicht —
            keine neue Schwelle, §V7 (copilot-instructions.md))
        max_staerke: obere Grenze (Default 1.0)

    Returns:
        {name: Stärke in [0.0, max_staerke]} — deterministisch sortiert.
    """
    unsich = dict(unsicherheiten) if isinstance(unsicherheiten, dict) else {}
    result: dict[str, float] = {}
    for name in sorted(massnahmen):
        deltas = massnahmen.get(name)
        if not isinstance(deltas, dict):
            result[str(name)] = 0.0
            continue
        faehig = ordnungs_faehige_staerke(deltas, threshold=threshold)
        try:
            u = float(unsich.get(name, 0.0))
        except (TypeError, ValueError):
            u = 0.0
        result[str(name)] = faehig * evidenz_skalierte_staerke(u, max_staerke=max_staerke)
    logger.debug("Stärke-Kalibrierung: %s", result)
    return result


__all__ = [
    "DOSIS_STUFEN",
    "evidenz_skalierte_staerke",
    "kalibriere",
    "ordnungs_dosis",
    "ordnungs_faehige_staerke",
]
