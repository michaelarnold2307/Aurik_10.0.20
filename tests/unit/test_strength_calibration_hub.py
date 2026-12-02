"""Unit-Tests für core/strength_calibration_hub.py — zentraler Stärke-Kalibrierungs-Hub.

Deckt die Vertragstests T1–T8 des Rekalibrierungs-Designs ab
(`docs/reports/current/2026-11-26_rekalibrierung_design_lexikografische_staerke.md`):
Ordnungs-Fähigkeit (lexikografisch, nie gegen Ebene 1), Evidenz-Skalierung
(§G188 (GEBOTE.md)), Determinismus (§G5 (copilot-instructions.md)) — rein funktional, keine Modelle.
"""

from __future__ import annotations

import math
from itertools import pairwise

from backend.core.goal_priority_protocol import GoalPriorityProtocol
from backend.core.strength_calibration_hub import (
    DOSIS_STUFEN,
    evidenz_skalierte_staerke,
    kalibriere,
    ordnungs_dosis,
    ordnungs_faehige_staerke,
)


def test_tier_anker_halten_t1() -> None:
    """T1: Kanonische Hörordnungs-Anker der Tier-Tabelle halten."""
    tiers = GoalPriorityProtocol.HEARING_TIER_MAP
    assert tiers.get("natuerlichkeit") == 1
    assert tiers.get("waerme") == 2
    assert tiers.get("transparenz") == 3
    assert tiers.get("brillanz") == 4
    assert tiers.get("authentizitaet") == 1
    assert tiers.get("timbre_authentizitaet") == 1


def test_brillanz_auf_kosten_stufe1_nicht_faehig_t2() -> None:
    """T2: Tier-4-Gewinn auf Kosten von Stufe 1 ⇒ Stärke 0 (nie gegen Ebene 1)."""
    deltas = {"brillanz": 0.10, "authentizitaet": -0.20}
    assert ordnungs_faehige_staerke(deltas) == 0.0


def test_tier3_auf_kosten_tier2_nicht_faehig() -> None:
    """Niederrangiger Gewinn auf Kosten höherrangiger Ziele ⇒ Stärke 0."""
    deltas = {"transparenz": 0.05, "waerme": -0.03}
    assert ordnungs_faehige_staerke(deltas) == 0.0


def test_reine_verbesserung_ist_faehig_t3() -> None:
    """T3: Maßnahme, die nur verbessert (keine Kosten), bleibt voll aktiv."""
    deltas = {"brillanz": 0.02}
    assert ordnungs_faehige_staerke(deltas) == 1.0


def test_nan_inf_werden_bereinigt() -> None:
    """NaN/Inf-Schutz (§0a (copilot-instructions.md)): unbrauchbare Einträge stürzen nicht ab."""
    deltas = {"brillanz": float("nan"), "authentizitaet": float("inf")}
    assert ordnungs_faehige_staerke(deltas) == 0.0  # leer nach Bereinigung
    assert math.isfinite(evidenz_skalierte_staerke(float("nan")))


def test_evidenz_monoton_und_kappenfrei_t7() -> None:
    """T7: Unsicherheit skaliert monoton als Posterior-Zuverlässigkeit (§G188 (GEBOTE.md))."""
    assert evidenz_skalierte_staerke(0.0) == 1.0
    assert evidenz_skalierte_staerke(1.0) == 0.5
    assert evidenz_skalierte_staerke(3.0) == 0.25
    assert evidenz_skalierte_staerke(-1.0) == 1.0  # negative Unsicherheit geclampt


def test_kalibriere_kombination() -> None:
    """Endstärke = Ordnungs-Fähigkeit × Evidenz."""
    massnahmen = {
        "gut": {"brillanz": 0.02},
        "verletzend": {"brillanz": 0.10, "authentizitaet": -0.20},
    }
    unsicherheiten = {"gut": 1.0, "verletzend": 0.0}
    ergebnis = kalibriere(massnahmen, unsicherheiten)
    assert ergebnis == {"gut": 0.5, "verletzend": 0.0}


def test_kalibriere_deterministisch_t4() -> None:
    """T4: identischer Input ⇒ identische Stärke (§G5 (copilot-instructions.md))."""
    massnahmen = {
        "a": {"brillanz": 0.02},
        "b": {"transparenz": 0.05, "waerme": -0.03},
    }
    assert kalibriere(massnahmen) == kalibriere(massnahmen)


def test_kalibriere_max_staerke_t8() -> None:
    """T8: max_staerke begrenzt die Endstärke (kein fester Prozent-Satz, nur Obergrenze)."""
    massnahmen = {"gut": {"brillanz": 0.02}}
    assert kalibriere(massnahmen, max_staerke=0.8) == {"gut": 0.8}


def test_ungueltige_oder_leere_massnahmen() -> None:
    """Ungültige Maßnahmen-Einträge ⇒ 0.0; leere Eingabe ⇒ leere Ausgabe."""
    assert kalibriere({"kaputt": "kein-dict"}) == {"kaputt": 0.0}
    assert kalibriere({}) == {}


def test_dosis_minimale_nullmenge() -> None:
    """Dosis-Suche (Befund 28.11.): kumulative Verletzung aus einzeln
    zulässigen Beiträgen ⇒ minimale Nullmenge, Helfer bleibt voll aktiv."""
    deltas = {
        "pusher": {"brillanz": 0.10},
        "dropper": {"authentizitaet": 0.10, "natuerlichkeit": -0.003},
        "helfer": {"authentizitaet": 0.02},
    }
    assert ordnungs_dosis(deltas) == {"pusher": 0.0, "dropper": 0.0, "helfer": 1.0}


def test_dosis_konformer_start_bleibt() -> None:
    """Bereits konformer Start (nur Verbesserung) ⇒ alle Stärken bleiben 1.0."""
    assert ordnungs_dosis({"helfer": {"authentizitaet": 0.02}}) == {"helfer": 1.0}


def test_dosis_start_staerken_werden_respektiert() -> None:
    """Start-Stärken (kalibriere-Ausgang) werden respektiert: individuell
    verletzende Maßnahmen bleiben 0.0, Helfer bleibt 1.0."""
    dosis = ordnungs_dosis(
        {"viol": {"brillanz": 0.15, "authentizitaet": -0.05}, "helfer": {"authentizitaet": 0.02}},
        start_staerken={"viol": 0.0, "helfer": 1.0},
    )
    assert dosis == {"viol": 0.0, "helfer": 1.0}


def test_dosis_deterministisch() -> None:
    """Identischer Input ⇒ identische Dosis (§G5 (copilot-instructions.md))."""
    deltas = {
        "a": {"brillanz": 0.10},
        "b": {"authentizitaet": 0.10, "natuerlichkeit": -0.003},
        "c": {"authentizitaet": 0.02},
    }
    assert ordnungs_dosis(deltas) == ordnungs_dosis(deltas)


def test_dosis_rest_wird_mitdosiert() -> None:
    """Befund 28.11.: der untrackte Rest (Pseudo-Beitrag) trägt die Verletzung.
    Der getrackte Helfer kompensiert den Tier-1-Preis teilweise ⇒ die
    maximal-konstruktive Lösung dosiert den Rest auf 0.25 (Ordnung + Never-
    worsen halten) statt ihn ganz zu verwerfen — genau der Zweck der
    kontinuierlichen Stufen (§5b (hoerordnung.instructions.md))."""
    deltas = {
        "__untracked_rest__": {"brillanz": 0.15, "authentizitaet": -0.05},
        "helfer": {"authentizitaet": 0.02},
    }
    assert ordnungs_dosis(deltas) == {"__untracked_rest__": 0.25, "helfer": 1.0}


def test_dosis_stufen_fest_und_absteigend() -> None:
    """DOSIS_STUFEN: feste deterministische Gitter-Stufen, absteigend, mit 0.0.
    Halbierungs-Kette bis 0,015625 (§5b.4-Kurve, Befund 29.11.: konforme
    Teil-Dosen lagen unter der 0,0625-Kante)."""
    assert DOSIS_STUFEN == (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0)
    assert all(g > s for g, s in pairwise(DOSIS_STUFEN))


def test_teildosis_optimum_mit_relevanzschwelle() -> None:
    """§5b.4-Hör-Befund vom 28.11. (MUSHRA n=150): Bei Sättigung ist weder
    Null- noch Volldosis optimal — „ein Mittelwert zwischen A und B würde sehr
    gut klingen“. Mechanik: mit kalibrierter Relevanz-Schwelle (threshold)
    zählen Mikro-Kosten nicht als Verstoß ⇒ die Dosis-Suche behält die volle
    Dosis; ohne Schwelle (strikt, ε=1e-9) wird dosiert. Dieser Test pinnt die
    Kalibrierungs-Hebelwirkung des threshold-Parameters."""
    deltas = {"pusher": {"brillanz": 0.02, "authentizitaet": -0.004}}
    # Strikt (threshold=None): brillanz t4 auf Kosten authentizitaet t1 ⇒ Verstoß.
    strikt = ordnungs_dosis(deltas)
    assert strikt["pusher"] == 0.0
    # Kalibrierte Schwelle 0.01: |−0.004| unterhalb ⇒ kein wirksamer Verstoß,
    # die Sättigungs-Dosis bleibt erhalten (Teildosis-Optimum erreichbar).
    kalibriert = ordnungs_dosis(deltas, threshold=0.01)
    assert kalibriert["pusher"] == 1.0
