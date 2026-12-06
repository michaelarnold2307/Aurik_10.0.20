"""Normativ-Pin (N6): Notbremsen-Marker und die EINE Live-RAM-Schwelle (§G5 (copilot-instructions.md)).

Live-Notbremsen im Überlebensbereich tragen `# NOTFALL: <Grund>` und vergleichen genau gegen
`ml_memory_budget.EMERGENCY_AVAILABLE_GB`. Ein Marker ohne passende Schwelle oder eine Schwelle ohne Marker wäre
wieder eine lastabhängige Entscheidung unter anderem Namen.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from backend.core.ml_memory_budget import EMERGENCY_AVAILABLE_GB
from scripts.gate_roots import iter_production_files

pytestmark = pytest.mark.normative

_ROOT = Path(__file__).resolve().parents[2]
_COMPARE_RX = re.compile(r"<\s*(\d+(?:\.\d+)?)")
_KNOWN_SITES = (
    "backend/core/unified_restorer_v3.py",
    "backend/core/phases/phase_23_spectral_repair.py",
    "plugins/sgmse_plugin.py",
    "plugins/resemble_enhance_plugin.py",
    "Aurik10/ui/ml_refinement_thread.py",
)


def _markers() -> dict[str, list[tuple[int, str]]]:
    found: dict[str, list[tuple[int, str]]] = {}
    for path, rel in iter_production_files(_ROOT):
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        for index, line in enumerate(lines):
            if line.lstrip().startswith("# NOTFALL:"):
                following = " ".join(lines[index + 1 : index + 4])
                found.setdefault(rel, []).append((index + 1, following))
    return found


def test_the_emergency_threshold_is_the_survival_range() -> None:
    assert EMERGENCY_AVAILABLE_GB == 4.0, "Notbremse = Überlebensbereich (§G5 (copilot-instructions.md): < 4,0 GB)"


def test_every_notfall_marker_compares_against_the_one_threshold() -> None:
    for rel, sites in _markers().items():
        for line_no, following in sites:
            match = _COMPARE_RX.search(following)
            assert match, f"{rel}:{line_no}: `# NOTFALL:` ohne Schwellenvergleich in den nächsten Zeilen"
            assert float(match.group(1)) == EMERGENCY_AVAILABLE_GB, (
                f"{rel}:{line_no}: Notbremse vergleicht gegen {match.group(1)} statt EMERGENCY_AVAILABLE_GB"
            )


def test_the_known_emergency_brakes_carry_the_marker() -> None:
    marked = set(_markers())
    missing = [rel for rel in _KNOWN_SITES if rel not in marked]
    assert not missing, f"Notbremsen ohne `# NOTFALL:`-Marker: {missing}"
