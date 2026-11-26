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

from backend.core.wohlklang_ordnung_gate import VIOLATION, WohlklangOrdnungGate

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
    "evidenz_skalierte_staerke",
    "kalibriere",
    "ordnungs_faehige_staerke",
]
