"""tests/unit/test_gate_root_coverage.py

D-K4-13: Meta-Test — jedes Gate MUSS die kanonischen Produktions-Wurzeln abdecken.
Fail-closed: fehlende Abdeckung = Test-Fehler (§G9, Vorrangregel Spec > Code).

Geprüft wird der tatsächliche Scope der Gate-Skripte (Modul-Konstanten), nicht das Vorkommen von Wurzelnamen im
Quelltext: die erste Fassung (Substring-Suche) ließ die Verengung von `backend` auf `backend/{core,api,ml,semantic}`
unbemerkt durch (33 Produktionsdateien ungeprüft). Die Dateiebenen-Prüfung aller Gates steht in
`tests/normative/test_gate_scope_covers_production_roots.py`.
"""

from __future__ import annotations

import os

from scripts.check_mypy_real_bugs import DEFAULT_TARGETS
from scripts.compliance_check import DEFAULT_SRC_DIRS
from scripts.gate_roots import PRODUCTION_DIRS, PRODUCTION_EXTRA_FILES, PRODUCTION_ROOTS


def test_mypy_gate_covers_all_production_roots() -> None:
    """mypy-Real-Bug-Gate muss in jeder Produktionswurzel mindestens ein Teilpaket prüfen (D-K4-13).

    Die vollständige Abdeckung von `backend/` ist als dokumentierte Lücke in KNOWN_GAPS des Datei-Meta-Tests geführt.
    """
    missing = [root for root in PRODUCTION_ROOTS if not any(target.startswith(root) for target in DEFAULT_TARGETS)]
    assert not missing, f"mypy-Gate deckt nicht ab: {missing}"


def test_compliance_gate_covers_all_production_roots() -> None:
    """Compliance-Check muss jede Produktionswurzel als GANZES prüfen — keine Teilbäume (D-K4-13)."""
    missing = [d for d in (*PRODUCTION_DIRS, *PRODUCTION_EXTRA_FILES) if d not in DEFAULT_SRC_DIRS]
    assert not missing, f"Compliance-Check deckt nicht ab: {missing}"


def test_gate_roots_module_exists() -> None:
    """scripts/gate_roots.py muss existieren und die kanonische Liste definieren."""
    assert os.path.exists("scripts/gate_roots.py")
    assert len(PRODUCTION_ROOTS) >= 6, f"Zu wenige Produktions-Wurzeln: {len(PRODUCTION_ROOTS)}"
    assert "backend/" in PRODUCTION_ROOTS, "backend/ gilt als Ganzes (§III.14 (copilot-instructions.md))"
