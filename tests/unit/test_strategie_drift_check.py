"""Pins für die Strategie-Drift-Prüfung (WOHLKLANG_DURCHBRUCHS_STRATEGIE §7).

Sichert die Register-Kopplung der Strategie: Phantom-Zitate, Status-Drift
und den Stand-Block-Anker — die Maschine erzwingt die Fortschreibung,
damit die Strategie stets den aktuellen Verhältnissen folgt.
"""

from __future__ import annotations

from scripts.strategie_drift_check import pruefe

STRATEGIE_BASIS = """\
# Strategie
Die Defizite betreffen D-K3-141 (offen) und D-K4-12 (geschlossen).

Stand-Block vorhanden.
"""

REGISTER_BASIS = """\
| D-K3-141 | Abnahme | K3 | — | Evidenz | offen | Blocker | Beleg |
| D-K4-12 | K4-alle-Pfade | K4 | — | Evidenz | geschlossen | Blocker | Beleg |
"""


def test_konsistente_strategie_ist_sauber() -> None:
    assert pruefe(STRATEGIE_BASIS, REGISTER_BASIS) == []


def test_phantom_zitat_wird_gemeldet() -> None:
    probleme = pruefe("D-K3-999 existiert nicht. Stand-Block vorhanden.", REGISTER_BASIS)
    assert any("D-K3-999" in p and "fehlt im Register" in p for p in probleme)


def test_status_drift_wird_gemeldet() -> None:
    probleme = pruefe(
        "# Strategie\nD-K3-141 (geschlossen) ist erledigt.\n\nStand-Block vorhanden.",
        REGISTER_BASIS,
    )
    assert any("D-K3-141" in p and "Status-Drift" in p and "offen" in p for p in probleme)


def test_fehler_status_marker_wird_ignoriert() -> None:
    # Kein Status-Wort → kein Drift-Befund (nur Zitat-Prüfung greift).
    probleme = pruefe("D-K3-141 wird bearbeitet.\n\nStand-Block vorhanden.", REGISTER_BASIS)
    assert not any("Status-Drift" in p for p in probleme)


def test_fehler_stand_block_anker_wird_gemeldet() -> None:
    probleme = pruefe("D-K3-141 (offen).", REGISTER_BASIS)
    assert any("Stand-Block" in p for p in probleme)
