"""§Ebene-3 (Hörordnung) Wohlklang-Ordnungs-Gate — Audit/Verifikation.

Prüft, ob eine gegebene Goal-/Kandidaten-Entscheidung (z. B. das Ranking aus
`goal_priority_protocol.py` oder FeedbackChain-Kandidaten) die **lexikografische
Wohlklang-Ordnung** respektiert.

Hörordnung Ebene 3 (§5 (hoerordnung.instructions.md)): Bei Zielkonflikt gilt die
Reihenfolge strikt — ein höherrangiges Ziel darf für kein niederrangiges gesenkt
werden. Konkret dominiert

    1. Natürlichkeit  >  2. Wärme  >  3. Klarheit/Durchhörbarkeit  >  4. Brillanz

(strikte Dominanz, kein weiches Gewichten; „Teamwork- statt Dominanz-Prinzip",
Spec 01 §1.2c). Die Reihenfolge wird hier **nicht neu erfunden**, sondern
ausschließlich aus `GoalPriorityProtocol.HEARING_TIER_MAP`/`hearing_tier()`
und `PRIORITY_MAP` recycelt (§2.34 (specs/01_musical_goals.md)).

Dieses Modul ist ein **Audit-Gate**: Es verifiziert eine bereits getroffene
Entscheidung; es trifft selbst keine. Ein Verstoß liegt vor, wenn ein Kandidat
ein niederrangiges Goal verbessert (positives Delta) und zugleich ein
höherrangiges Goal verschlechtert (negatives Delta), ohne dass die
Dominanzbedingung der Hörordnung greift.

Deterministisch, numpy-frei, rein deklarativ über die übergebenen Deltas.
Reference: .github/instructions/hoerordnung.instructions.md §5, §8 (Ebene 3).

2026-11-04: Ergänzend zur reinen Auswertung stellt dieses Modul die ZENTRALE
Durchsetzung (`WohlklangOrdnungEnforcer`): Verletzende Anteile werden gekappt
(feste Blend-Stufen, verifiziert gegen das Gate) oder zurückgeworfen (Muster:
ExcellenceOptimizer-Rollback), statt sie nur zu protokollieren. Die
Kandidaten-Entscheidung läuft NUR über die Ordnung + die zentrale
Stärke-Logik (§V7 (copilot-instructions.md)) — keine phasen-individuellen
Schwellwerte (§G5 (copilot-instructions.md): deterministisch).
"""

from __future__ import annotations

import logging
import math
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

# ── Status-Konstanten ──────────────────────────────────────────────────────
PASS = "PASS"
VIOLATION = "VIOLATION"
NOT_APPLICABLE = "NOT_APPLICABLE"

# Minimale Delta-Magnitude, ab der eine Score-Änderung als „wirksam" zählt.
# Dies ist KEIN psychoakustischer Schwellwert, sondern nur eine numerische
# Untergrenze gegen Gleitkomma-Rauschen (regt keine Reparatur an).
_EPSILON = 1e-9

# §5b.4 (hoerordnung.instructions.md): Beträge unterhalb der
# Hörbarkeits-/JND-Schwelle gelten als irrelevant — Ebene-2 Audibility
# („Maskierungsschwelle statt Mess-Null"). Die Schwelle ist bewusst KEIN
# eigener Wert: `GoalPriorityProtocol.REGRESSION_EPSILON` (§2.29: 0.012 —
# „GOOD threshold, 0.001 was too strict, caused FC abort on numerical
# noise") ist die EINE Quelle der Wahrheit für die Relevanz von
# Goal-Deltas (SUP-F8, 2026-09-16: FC-Audit + FC-Veto nutzen bereits
# denselben Wert). Hör-Kalibrierung 2026-11-28: der §4-Hörbefund
# `hoer_verdikt_wo_ordnung_5b4.json` (8/8 für die Voll-Dosis, p = 0,0078)
# plus der MUSHRA-n=150-Teildosis-Anker
# (`2026-11-28_mushra_n30_ohr_prior.md`) legitimieren die Relevanz-Filterung
# gegen die Mess-Null; der Wert selbst bleibt die etablierte
# GPP-Konvention (6× über dem hör-validierten Inaudible-Max ≤ 0,002,
# unter dem Ebene-1-Schutzbereich 0,02 der Enforcer-Vertragstests).
# Der Vertrag `test_teildosis_optimum_mit_relevanzschwelle` pinnt die
# Hebelwirkung (None = strikt, expliziter Wert = kalibriert). Die
# Produktion reicht diesen Wert EXPLIZIT an den Gate-/Enforcer-Aufrufen
# ein (zentrale Stärke-Logik, §V7 (copilot-instructions.md)).


def ordnungs_hoerschwelle() -> float:
    """Zentrale Hör-Schwelle der Wohlklang-Ordnung (§5b.4).

    Löst `GoalPriorityProtocol.REGRESSION_EPSILON` als EINE Quelle der
    Wahrheit auf (kein zweiter Schwellenwert im Repo). `AURIK_ORDNUNGS_THRESHOLD`
    überschreibt sie ausschließlich für Forschung/Forensik (z. B. `0` =
    strikte Mess-Null wie vor der Kalibrierung). Ungültige Werte bleiben
    fail-closed auf der Konvention (§V6 (copilot-instructions.md)).
    """
    from backend.core.goal_priority_protocol import (  # lazy: kein Import-Zyklus
        GoalPriorityProtocol,
    )

    konvention = abs(float(getattr(GoalPriorityProtocol, "REGRESSION_EPSILON", 0.012)))
    roh = os.environ.get("AURIK_ORDNUNGS_THRESHOLD", "").strip()
    if not roh:
        return konvention
    try:
        return abs(float(roh))
    except ValueError:
        logger.warning(
            "AURIK_ORDNUNGS_THRESHOLD ungültig (%r) — Hör-Schwelle %s greift",
            roh,
            konvention,
        )
        return konvention


# ── Zentrale Enforcement-Konstanten ─────────────────────────────────────────
# Aktionen des Enforcers. Die Kandidaten-Entscheidung läuft NUR über die
# Ordnung + diese zentrale Stärke-Logik (§V7 (copilot-instructions.md):
# keine phasen-individuellen Schwellwerte).
ACCEPT = "ACCEPT"
CAP = "CAP"
REWEIGHT = "REWEIGHT"
ROLLBACK = "ROLLBACK"

# Feste, deterministische Blend-Stufen für die Kappung des verletzenden
# Anteils (absteigend — die erste stufen-konforme gewinnt). Zentrale
# Stärke-Logik statt phasen-individueller Schwellwerte (§V7 (copilot-instructions.md));
# §G5 (copilot-instructions.md): kein Sampling,
# kein Zeitbezug, kein RNG in der Entscheidung.
DEFAULT_BLEND_ALPHAS: tuple[float, ...] = (0.5, 0.25, 0.125, 0.0625)

# Kanonischer Name des "nicht getrackten Rests" als Pseudo-Beitrag im
# D3-Konstruktionspfad (Befund 28.11.): die Pipeline ergänzt die Summe der
# getrackten Phasen-Beiträge um den Rest K − Eingang − Σ bⱼ, damit die
# Dosis-Suche auch untrackte Verursacher konstruktiv entfernen kann
# (Hörordnung §5a (hoerordnung.instructions.md)).
REST_BEITRAG_NAME = "__untracked_rest__"


def _clean_deltas(data: Any) -> dict[str, float]:
    """Filtert nicht-numerische/nicht-endliche Deltas (numerische Robustheit)."""
    cleaned: dict[str, float] = {}
    if not isinstance(data, dict):
        return cleaned
    for goal, delta in data.items():
        try:
            value = float(delta)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
        if not math.isfinite(value):
            continue
        cleaned[str(goal)] = value
    return cleaned


def compute_goal_deltas(before: Any, after: Any) -> dict[str, float]:
    """Goal-Deltas ``after − before`` über die Vereinigung beider Key-Mengen.

    Nicht-numerische/nicht-endliche Werte werden übersprungen (identische
    Semantik wie im Gate). Deterministische Key-Reihenfolge (sortiert).
    """
    _before = before if isinstance(before, dict) else {}
    _after = after if isinstance(after, dict) else {}
    deltas: dict[str, float] = {}
    for key in sorted(set(list(_before.keys()) + list(_after.keys()))):
        try:
            a_val = float(_after.get(key, 0.0))  # type: ignore[arg-type]
            b_val = float(_before.get(key, 0.0))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
        if math.isfinite(a_val) and math.isfinite(b_val):
            deltas[str(key)] = a_val - b_val
    return deltas


def blend_with_reference(candidate: Any, reference: Any, blend_factor: float) -> Any:
    """Zentrale Blend-Anwendung für erzwungene Ordnungs-Entscheidungen (§V7 (copilot-instructions.md)).

    ``blend_factor`` 1.0 → Kandidat unverändert (dasselbe Objekt, bit-identisch,
    §G5 (copilot-instructions.md)); 0.0 → Rollback auf eine Kopie der Referenz
    (Muster: ExcellenceOptimizer-Rollback); dazwischen deterministische
    lineare Überblendung in Richtung Referenz.
    """
    alpha = float(blend_factor)
    if alpha >= 1.0:
        return candidate
    if alpha <= 0.0:
        return reference.copy()
    return alpha * candidate + (1.0 - alpha) * reference


@dataclass
class WohlklangOrdnungResult:
    """Ergebnis des Ebene-3-Audit-Gates.

    Attributes:
        status: "PASS" | "VIOLATION" | "NOT_APPLICABLE".
        violated_goals: Liste der höherrangigen Goals, die zugunsten eines
            niederrangigen gesenkt wurden (bei VIOLATION gefüllt).
        detail: Deutschlandsprachige Kurzbeschreibung des Befunds.
        violations: Liste der einzelnen Verstoß-Paare
            ({"improving_goal", "at_cost_of", "improving_tier",
            "cost_tier"}), für Doku/Metadaten.
    """

    status: str = NOT_APPLICABLE
    violated_goals: list[str] = field(default_factory=list)
    detail: str = ""
    violations: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Flache JSON-serialisierbare Repräsentation."""
        return {
            "status": self.status,
            "violated_goals": list(self.violated_goals),
            "detail": self.detail,
            "violations": [dict(v) for v in self.violations],
        }


class WohlklangOrdnungGate:
    """Audit-Gate für die lexikografische Wohlklang-Ordnung (Ebene 3).

    Verifiziert Goal-/Kandidaten-Entscheidungen gegen die strikte
    Dominanzreihenfolge aus GoalPriorityProtocol — ohne eigene Schwellwerte
    oder Neu-Implementierung der Priorisierungslogik.
    """

    def __init__(self, protocol: Any | None = None) -> None:
        """Erzeugt das Gate; injizierter Protocol optional (Default: Singleton)."""
        if protocol is not None:
            self._protocol = protocol
            self._hearing_tier = self._tier_from_protocol(protocol)
        else:
            from backend.core.goal_priority_protocol import get_goal_priority_protocol

            self._protocol = get_goal_priority_protocol()
            self._hearing_tier = self._protocol.hearing_tier

    @staticmethod
    def _tier_from_protocol(protocol: Any):
        """Bindet `hearing_tier` an ein injiziertes Protokoll (falls vorhanden)."""
        if hasattr(protocol, "hearing_tier"):
            return protocol.hearing_tier
        # Fallback über HEARING_TIER_MAP (rekursiv recyceln statt neu erfinden).
        tier_map = getattr(protocol, "HEARING_TIER_MAP", {}) or {}

        def _tier(goal: str) -> int:
            key = str(goal or "").lower().replace(" ", "_").replace("-", "_")
            return int(tier_map.get(key, 3))

        return _tier

    def evaluate(
        self,
        goal_deltas: dict[str, float] | None,
        *,
        threshold: float | None = None,
    ) -> WohlklangOrdnungResult:
        """Prüft eine Kandidaten-Entscheidung gegen die Wohlklang-Ordnung.

        Args:
            goal_deltas: Mapping `{goal: delta}` mit der Score-Änderung je Goal
                (positiv = Verbesserung, negativ = Verschlechterung), wie sie
                ein Kandidat/Eingriff erzeugt (z. B. `scores_after - scores_before`
                aus der FeedbackChain oder ein End-Gate-Ranking).
            threshold: Optionaler Delta-Betrag, ab dem eine Änderung als
                relevant gilt. Default: `None` → strikt (nur die numerische
                `_EPSILON`-Untergrenze, Mess-Null). Die PRODUKTION reicht die
                Hör-Schwelle `ordnungs_hoerschwelle()` explizit ein (§5b.4
                (hoerordnung.instructions.md), kalibriert gegen den
                §4-Hörbefund 2026-11-28: `hoer_verdikt_wo_ordnung_5b4.json`).

        Returns:
            WohlklangOrdnungResult mit ``status`` (PASS/VIOLATION/
            NOT_APPLICABLE), ``violated_goals`` und ``detail``.
        """
        data = goal_deltas or {}
        if not isinstance(data, dict) or not data:
            return WohlklangOrdnungResult(
                status=NOT_APPLICABLE,
                detail="keine Goal-Deltas übergeben (keine Entscheidung zu prüfen)",
            )

        # Numerische Robustheit: nicht-endliche/unsaubere Einträge filtern.
        cleaned: dict[str, float] = _clean_deltas(data)

        if not cleaned:
            return WohlklangOrdnungResult(
                status=NOT_APPLICABLE,
                detail="keine auswertbaren Goal-Deltas (leer/NaN/Inf)",
            )

        improving: dict[str, float] = {}  # tier -> [goals], wir speichern je Goal
        degrading: dict[str, float] = {}

        for goal, delta in cleaned.items():
            if delta > _EPSILON:
                improving[goal] = delta
            elif delta < -_EPSILON:
                degrading[goal] = delta

        violations: list[dict[str, Any]] = []
        relevant = abs(float(threshold)) if threshold is not None else 0.0

        for imp_goal, imp_delta in improving.items():
            imp_tier = self._hearing_tier(imp_goal)
            for cost_goal, cost_delta in degrading.items():
                cost_tier = self._hearing_tier(cost_goal)
                # Strikte Dominanz: Verbesserung eines NIEDERRANGIGEN Goals
                # (größere Stufen-Zahl) auf Kosten eines HÖHERRANGIGEN
                # (kleinere Stufen-Zahl) ist verboten.
                # Zielkonflikte innerhalb derselben Stufe sind erlaubt (Tie).
                if imp_tier <= cost_tier:
                    continue
                # Dominanzbedingung: nur ein *wirksamer* Verlust am höherrangigen
                # Goal zählt (Betrag über Schwelle). Verbesserung muss nicht
                # relevant sein — die Richtung allein entscheidet (strikt).
                cost_magnitude = abs(cost_delta)
                if cost_magnitude <= relevant:
                    continue
                violations.append(
                    {
                        "improving_goal": imp_goal,
                        "at_cost_of": cost_goal,
                        "improving_tier": imp_tier,
                        "cost_tier": cost_tier,
                        # Forensik/Kalibrierungs-Evidenz (§5b.4): Beträge für
                        # die Rekalibrierungs-Kurve der Hör-Schwelle.
                        "improvement": float(imp_delta),
                        "cost": float(cost_delta),
                    }
                )

        if violations:
            # Eindeutige, deterministische Reihenfolge der verletzten Goals.
            violated = sorted({v["at_cost_of"] for v in violations})
            for v in violations:
                logger.warning(
                    "§Ebene-3 Wohlklang-Ordnung verletzt: %s (Stufe %d) verbessert auf Kosten von %s (Stufe %d)",
                    v["improving_goal"],
                    v["improving_tier"],
                    v["at_cost_of"],
                    v["cost_tier"],
                )
            return WohlklangOrdnungResult(
                status=VIOLATION,
                violated_goals=violated,
                detail=(
                    f"{len(violations)} Verstoß/Verstöße: niederrangige(s) Goal(s) "
                    f"verbessert auf Kosten höherrangiger ({', '.join(violated)})"
                ),
                violations=violations,
            )

        return WohlklangOrdnungResult(
            status=PASS,
            detail="Entscheidung respektiert die lexikografische Wohlklang-Ordnung",
        )


@dataclass
class OrdnungEnforcementResult:
    """Ergebnis der zentralen Ordnungs-Durchsetzung (2026-11-04).

    Attributes:
        action: "ACCEPT" (kein Verstoß — Kandidat bit-identisch unverändert),
            "REWEIGHT" (D3: konstruktive Per-Kontributor-Drosselung — verletzende
            Beiträge entfernt, der Rest bleibt; blend_factor 1.0),
            "CAP" (verletzender Anteil gekappt, blend_factor < 1) oder
            "ROLLBACK" (verletzender Anteil zurückgeworfen, blend_factor 0.0,
            Muster: ExcellenceOptimizer-Rollback).
        blend_factor: Zentraler Stärke-Faktor für `blend_with_reference`.
        tier1_violated: True, wenn ein Ebene-1-Goal (Hörstufe 1) verletzt war.
        violated_goals/violations: Verletzungs-Befund VOR der Durchsetzung.
        enforced_deltas: Goal-Deltas des ERZWUNGENEN Zustands (bei ROLLBACK
            alle 0.0) — Basis für die Restverletzungs-Berechnung.
        residual_violations: Ordnungs-Verletzungen NACH der Durchsetzung
            (verifiziert gegen das Gate — Ziel: 0).
        events: Deutsche Enforcement-Events („Ordnung erzwungen: …" mit
            Begründung; §G8 (copilot-instructions.md)).
        detail: Kurzbeschreibung Befund → erzwungene Maßnahme.
    """

    action: str = ACCEPT
    blend_factor: float = 1.0
    tier1_violated: bool = False
    violated_goals: list[str] = field(default_factory=list)
    violations: list[dict[str, Any]] = field(default_factory=list)
    enforced_deltas: dict[str, float] = field(default_factory=dict)
    residual_violations: int = 0
    events: list[str] = field(default_factory=list)
    gedrosselte_beitraege: dict[str, float] = field(default_factory=dict)
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Flache JSON-serialisierbare Repräsentation."""
        return {
            "action": self.action,
            "blend_factor": self.blend_factor,
            "tier1_violated": self.tier1_violated,
            "violated_goals": list(self.violated_goals),
            "violations": [dict(v) for v in self.violations],
            "enforced_deltas": dict(self.enforced_deltas),
            "residual_violations": self.residual_violations,
            "events": list(self.events),
            "gedrosselte_beitraege": dict(self.gedrosselte_beitraege),
            "detail": self.detail,
        }


def _tier3_push(deltas: dict[str, float]) -> float:
    """Größter Tier-3/4-Push eines Delta-Vektors (Ranking-Hilfe für den
    T14-Greedy; keine Stärke-Entscheidung — nur Reihenfolge §V7 (copilot-instructions.md))."""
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


class WohlklangOrdnungEnforcer:
    """Zentrale Durchsetzung der lexikografischen Wohlklang-Ordnung (Ebene 3).

    Verletzt ein Ergebnis die Ordnung (niederrangiges Goal verbessert auf
    Kosten eines höherrangigen — Hörordnung §5 (hoerordnung.instructions.md)),
    wird der verletzende Anteil gekappt (feste Blend-Stufen aus
    `DEFAULT_BLEND_ALPHAS`, jede Stufe gegen das Gate verifiziert) oder
    vollständig zurückgeworfen (Muster: ExcellenceOptimizer-Rollback).

    Die Kandidaten-Entscheidung läuft NUR über das Gate + die zentrale
    Stärke-Logik (§V7 (copilot-instructions.md)): keine phasen-individuellen
    Schwellwerte, deterministisch (§G5 (copilot-instructions.md)).

    Akzeptanz-Prädisposition jeder Kappung (streng — „nie gegen Ebene 1",
    Hörordnung §2 (hoerordnung.instructions.md)):

    1. Gate-Verdikt PASS/NOT_APPLICABLE auf den erzwungenen Deltas,
    2. Never-worsen: kein Goal liegt unter seiner Basis.

    Beide Bedingungen gelten für den Rollback-Zustand (Deltas = 0.0)
    trivialerweise — die Durchsetzung erzeugt daher IMMER einen
    ordnungskonformen, never-worsen-Zustand (Restverletzungen = 0).
    """

    def __init__(self, protocol: Any | None = None) -> None:
        """Erzeugt den Enforcer; Tier-Struktur wird aus dem Gate recycelt."""
        self._gate = WohlklangOrdnungGate(protocol=protocol)

    def enforce(
        self,
        goal_deltas: dict[str, float] | None,
        *,
        threshold: float | None = None,
        blend_probe: Callable[[float], dict[str, float] | None] | None = None,
        beitraege: dict[str, Any] | None = None,
        beitrag_deltas: dict[str, dict[str, float]] | None = None,
        beitrags_probe: Callable[[dict[str, float]], dict[str, float] | None] | None = None,
    ) -> OrdnungEnforcementResult:
        """Setzt die Wohlklang-Ordnung für einen Kandidaten durch.

        Args:
            goal_deltas: Score-Änderung des Kandidaten (positiv = Verbesserung),
                gleiche Semantik wie `WohlklangOrdnungGate.evaluate`.
            threshold: Optionale Delta-Schwelle (an das Gate durchgereicht).
                Default `None` → strikt (Mess-Null). Die Produktion reicht
                `ordnungs_hoerschwelle()` explizit ein (§5b.4
                (hoerordnung.instructions.md)).
            blend_probe: Optionaler Mess-Callback ``alpha → Deltas bei
                Blend-Faktor alpha`` für die Kappung. Ohne Probe greift der
                vollständige Rollback (ExcellenceOptimizer-Muster).
            beitraege: Optional (D3): {name: Audio-Beitrag} der einzelnen
                Phasen-/Maßnahmen-Beiträge — Grundlage der Per-Kontributor-
                Drosselung. Ohne vollständige Beiträge greift der
                CAP→ROLLBACK-Pfad (unverändert).
            beitrag_deltas: Optional (D3): {name: Goal-Delta-Vektor} je Beitrag.
            beitrags_probe: Optional (D3): Mess-Callback
                ``Stärken → Deltas des rekonstruierten Kandidaten`` für die
                Akzeptanz-Prüfung des gedrosselten Zustands.

        Returns:
            OrdnungEnforcementResult mit Aktion, Blend-Faktor, erzwungenen
            Deltas, Restverletzungen und deutschen Enforcement-Events.
        """
        cleaned = _clean_deltas(goal_deltas)
        audit = self._gate.evaluate(goal_deltas, threshold=threshold)

        if audit.status != VIOLATION:
            return OrdnungEnforcementResult(
                action=ACCEPT,
                blend_factor=1.0,
                enforced_deltas=dict(cleaned),
                detail=audit.detail or "keine Verletzung der Wohlklang-Ordnung",
            )

        violations = [dict(v) for v in audit.violations]
        violated = sorted({str(v.get("at_cost_of", "")) for v in violations})
        improving = sorted({str(v.get("improving_goal", "")) for v in violations})
        tier1_goals = sorted({str(v.get("at_cost_of", "")) for v in violations if int(v.get("cost_tier", 0)) == 1})
        tier1_violated = bool(tier1_goals)
        _tier1_note = f"; Ebene-1-Schutz aktiv (nie gegen Ebene 1): {', '.join(tier1_goals)}" if tier1_violated else ""

        # D3: konstruktiver Per-Kontributor-Pfad (Hörordnung §5a
        # (hoerordnung.instructions.md)) — VOR der Kappung, weil uniformes
        # Blenden Richtungs-Verletzungen mathematisch nie beheben kann
        # (Befund 26.11.: Vorzeichen-Muster bleibt bei jedem alpha erhalten).
        # Stärke-Entscheidung ausschließlich über den zentralen Kalibrierungs-
        # Hub (§G188 (GEBOTE.md), §V7 (copilot-instructions.md)); Akzeptanz nur
        # bei Gate-PASS + Never-worsen + Restverletzungen == 0 (streng).
        if beitraege and beitrag_deltas and beitrags_probe is not None and set(beitrag_deltas) <= set(beitraege):
            from backend.core.strength_calibration_hub import kalibriere, ordnungs_dosis

            staerken: dict[str, float] = {}
            for _name in sorted(beitrag_deltas):
                if str(_name) == REST_BEITRAG_NAME:
                    # §5b (hoerordnung.instructions.md): der untrackte Rest ist
                    # der AGGREGAT-Rest der Verarbeitung (inkl. Schadensreparatur).
                    # Seine Entfernung ist nicht chirurgisch — bei All-Null liefert
                    # sie den Schadens-Input aus und bricht die Prioritätsfolge
                    # (Schadensfreiheit vor Ordnungs-Konformität). Er bleibt daher
                    # IMMER dosierbar (Start 1.0, kontinuierliche Stufen; Hub-
                    # Vertrag `test_dosis_rest_wird_mitdosiert`); individuell
                    # verletzende GETRACKTE Beiträge werden weiter chirurgisch
                    # per kalibriere entfernt.
                    staerken[str(_name)] = 1.0
                    continue
                staerken[str(_name)] = float(
                    kalibriere({str(_name): dict(beitrag_deltas[_name])}, threshold=threshold).get(str(_name), 0.0)
                )

            def _wo_akzeptiert(probe: dict[str, float]) -> bool:
                _wo_pa = self._gate.evaluate(probe, threshold=threshold)
                # Never-worsen mit derselben Relevanz-Schwelle wie das Gate
                # (§5b.4 (hoerordnung.instructions.md)-Kalibrierungshebel,
                # Befund 28.11.): Mikro-Kosten unterhalb der Schwelle zählen
                # nicht als wirksamer Verlust.
                _wo_schwelle = max(_EPSILON, abs(float(threshold)) if threshold is not None else 0.0)
                _wo_nw = not any(_v < -_wo_schwelle for _v in probe.values())
                return _wo_pa.status != VIOLATION and _wo_nw

            def _wo_reweight(probe, staerken_akt, runde_text) -> OrdnungEnforcementResult:
                gedrosselt = {k: v for k, v in staerken_akt.items() if v < 1.0}
                return OrdnungEnforcementResult(
                    action=REWEIGHT,
                    blend_factor=1.0,
                    tier1_violated=tier1_violated,
                    violated_goals=violated,
                    violations=violations,
                    enforced_deltas=dict(probe),
                    residual_violations=0,
                    gedrosselte_beitraege=dict(gedrosselt),
                    events=[
                        "Ordnung erzwungen: konstruktive Per-Kontributor-Drosselung "
                        f"(blend_factor=1.0) — {', '.join(sorted(gedrosselt)) or 'keine'} "
                        f"gedrosselt/entfernt ({len(staerken_akt)} Beitraege geprueft, "
                        f"{runde_text}); uebrige Beitraege bleiben erhalten{_tier1_note}"
                    ],
                    detail=f"{audit.detail} — erzwungen: REWEIGHT (konstruktiv)",
                )

            def _wo_rollback_ueber_dosis(befund_text: str) -> OrdnungEnforcementResult:
                return OrdnungEnforcementResult(
                    action=ROLLBACK,
                    blend_factor=0.0,
                    tier1_violated=tier1_violated,
                    violated_goals=violated,
                    violations=violations,
                    enforced_deltas=dict.fromkeys(cleaned, 0.0),
                    residual_violations=0,
                    events=[
                        f"Ordnung erzwungen: {befund_text} — alle Beitraege inkl. Rest "
                        "entfernt, gelieferter Zustand = Eingang (blend_factor=0.0, "
                        f"Muster ExcellenceOptimizer-Rollback){_tier1_note}"
                    ],
                    detail=f"{audit.detail} — erzwungen: ROLLBACK ({befund_text})",
                )

            _wo_alle_null = all(float(staerken.get(_n, 0.0)) <= 0.0 for _n in sorted(beitrag_deltas))
            # Runde 1: kalibrierter Zustand (Hub, binär).
            probe = _clean_deltas(beitrags_probe(dict(staerken)))
            if probe and _wo_akzeptiert(probe):
                if _wo_alle_null and REST_BEITRAG_NAME in beitrag_deltas:
                    return _wo_rollback_ueber_dosis("Dosis-Kalibrierung endete beim Eingang")
                return _wo_reweight(probe, staerken, f"Runde 1/{len(staerken) + 2}")
            logger.info(
                "WO-D3: Runde 1 (kalibriert) nicht akzeptiert — beitraege=%d probe=%s",
                len(staerken),
                "leer" if not probe else "verletzend/never-worsen",
            )
            # Runde 2: Dosis-Suche (kontinuierliche Stufen, lineare Vorhersage,
            # eine Mess-Probe; Akzeptanz NUR über die gemessene Probe).
            try:
                _wo_dosis = ordnungs_dosis(dict(beitrag_deltas), start_staerken=staerken, threshold=threshold)
                _wo_probe_d = _clean_deltas(beitrags_probe(dict(_wo_dosis)))
                if _wo_probe_d and _wo_akzeptiert(_wo_probe_d):
                    _wo_dosis_alle_null = all(float(_wo_dosis.get(_n, 0.0)) <= 0.0 for _n in sorted(beitrag_deltas))
                    if _wo_dosis_alle_null and REST_BEITRAG_NAME in beitrag_deltas:
                        return _wo_rollback_ueber_dosis("Dosis-Suche endete beim Eingang")
                    return _wo_reweight(_wo_probe_d, _wo_dosis, "Dosis-Suche, gemessene Verifikation")
            except Exception as _wo_dosis_exc:
                logger.debug("Dosis-Suche nicht verfügbar: %s", _wo_dosis_exc)
            logger.info("WO-D3: Dosis-Suche nicht akzeptiert (gemessene Probe verworfen oder leer)")
            # Runden 3..: T14-Greedy (Befund 27.11.) — einzeln zulaessige
            # Beitraege koennen kumulativ verletzen; Tier-3/4-Pusher werden
            # absteigend einzeln genullt, bis die gemessene Probe konform ist.
            # Deterministisch (§G5 (copilot-instructions.md)), bounded.
            kandidaten = sorted(
                (_n for _n, _s in staerken.items() if _s > 0.0),
                key=lambda _n: (-_tier3_push(beitrag_deltas[_n]), _n),
            )
            for _runde in range(len(kandidaten)):
                staerken[kandidaten[_runde]] = 0.0
                probe = _clean_deltas(beitrags_probe(dict(staerken)))
                if probe and _wo_akzeptiert(probe):
                    _wo_greedy_alle_null = all(float(staerken.get(_n, 0.0)) <= 0.0 for _n in sorted(beitrag_deltas))
                    if _wo_greedy_alle_null and REST_BEITRAG_NAME in beitrag_deltas:
                        return _wo_rollback_ueber_dosis("Dosis-Suche endete beim Eingang")
                    return _wo_reweight(probe, staerken, f"Runde {_runde + 3}/{len(kandidaten) + 2}")
            logger.info("WO-D3: T14-Greedy erschöpft (%d Kandidaten) — Ersatzpfad CAP/ROLLBACK", len(kandidaten))

        # Kappung: feste, absteigende Blend-Stufen (zentrale Stärke-Logik).
        if blend_probe is not None:
            for alpha in DEFAULT_BLEND_ALPHAS:
                probe = _clean_deltas(blend_probe(float(alpha)))
                if not probe:
                    continue
                probe_audit = self._gate.evaluate(probe, threshold=threshold)
                if probe_audit.status == VIOLATION:
                    continue
                if any(
                    delta < -max(_EPSILON, abs(float(threshold)) if threshold is not None else 0.0)
                    for delta in probe.values()
                ):
                    # Never-worsen mit derselben Relevanz-Schwelle wie das Gate
                    # (§5b.4 (hoerordnung.instructions.md)-Kalibrierungshebel,
                    # Befund 01.12./§7l): Mikro-Kosten unterhalb der Hör-Schwelle
                    # zählen nicht als wirksamer Verlust — sonst lehnt die CAP-
                    # Leiter jede positive Blend-Stufe ab (auch 6,25 % mit
                    # Restkosten ~0,007 < 0,012) und endet deterministisch im
                    # Voll-Rollback (verzerrung-Befund v7). threshold=None bleibt
                    # strikt (Vertragstests unverändert).
                    continue
                return OrdnungEnforcementResult(
                    action=CAP,
                    blend_factor=float(alpha),
                    tier1_violated=tier1_violated,
                    violated_goals=violated,
                    violations=violations,
                    enforced_deltas=dict(probe),
                    residual_violations=len(probe_audit.violations),
                    events=[
                        "Ordnung erzwungen: verletzender Anteil gekappt "
                        f"(blend_factor={float(alpha):.4f}) — niederrangige(s) "
                        f"Goal(s) {', '.join(improving)} auf Kosten von "
                        f"{', '.join(violated)} zurückgestutzt; höhere Ebenen "
                        f"verlieren nicht mehr für niedrigere{_tier1_note}"
                    ],
                    detail=f"{audit.detail} — erzwungen: CAP (blend_factor={float(alpha):.4f})",
                )

        # Rollback (Muster: ExcellenceOptimizer-Rollback): der verletzende
        # Anteil wird vollständig verworfen — Never-worsen hält trivial.
        return OrdnungEnforcementResult(
            action=ROLLBACK,
            blend_factor=0.0,
            tier1_violated=tier1_violated,
            violated_goals=violated,
            violations=violations,
            enforced_deltas=dict.fromkeys(cleaned, 0.0),
            residual_violations=0,
            events=[
                "Ordnung erzwungen: verletzender Anteil zurückgeworfen "
                "(blend_factor=0.0, Muster ExcellenceOptimizer-Rollback) — "
                f"{audit.detail}{_tier1_note}"
            ],
            detail=f"{audit.detail} — erzwungen: ROLLBACK (blend_factor=0.0)",
        )


__all__ = [
    "ACCEPT",
    "CAP",
    "DEFAULT_BLEND_ALPHAS",
    "REST_BEITRAG_NAME",
    "NOT_APPLICABLE",
    "PASS",
    "ROLLBACK",
    "VIOLATION",
    "OrdnungEnforcementResult",
    "REWEIGHT",
    "WohlklangOrdnungEnforcer",
    "WohlklangOrdnungGate",
    "WohlklangOrdnungResult",
    "blend_with_reference",
    "compute_goal_deltas",
]
