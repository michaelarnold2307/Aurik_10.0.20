"""tests/unit/test_gate_root_coverage.py

D-K4-13: Meta-Test — jedes Gate MUSS die kanonischen Produktions-Wurzeln abdecken.
Fail-closed: fehlende Abdeckung = Test-Fehler (§G9, Vorrangregel Spec > Code).
"""

from __future__ import annotations

import os
import re

from scripts.gate_roots import PRODUCTION_ROOTS


def _read_file(path: str) -> str:
    data = open(path, "rb").read()
    for enc in ("utf-8", "utf-16-le", "utf-16-be"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _gate_covers_roots(gate_path: str) -> set[str]:
    """Prüft welche Produktions-Wurzeln ein Gate-Script referenziert."""
    text = _read_file(gate_path)
    covered = set()
    for root in PRODUCTION_ROOTS:
        # Root ohne trailing slash suchen (z.B. "backend/core" in "backend/core/")
        root_clean = root.rstrip("/")
        if root_clean in text:
            covered.add(root)
    return covered


# Gate-Scripte die ALLE Produktions-Wurzeln abdecken müssen
GATES_REQUIRING_ALL_ROOTS = [
    "scripts/check_mypy_real_bugs.py",
    "scripts/compliance_check.py",
]


def test_mypy_gate_covers_all_production_roots() -> None:
    """mypy-Real-Bug-Gate muss alle Produktions-Wurzeln prüfen (D-K4-13)."""
    covered = _gate_covers_roots("scripts/check_mypy_real_bugs.py")
    missing = set(PRODUCTION_ROOTS) - covered
    assert not missing, f"mypy-Gate deckt nicht ab: {missing}"


def test_compliance_gate_covers_all_production_roots() -> None:
    """Compliance-Check muss alle Produktions-Wurzeln prüfen (D-K4-13)."""
    covered = _gate_covers_roots("scripts/compliance_check.py")
    missing = set(PRODUCTION_ROOTS) - covered
    assert not missing, f"Compliance-Check deckt nicht ab: {missing}"


def test_gate_roots_module_exists() -> None:
    """scripts/gate_roots.py muss existieren und die kanonische Liste definieren."""
    assert os.path.exists("scripts/gate_roots.py")
    assert len(PRODUCTION_ROOTS) >= 9, f"Zu wenige Produktions-Wurzeln: {len(PRODUCTION_ROOTS)}"
