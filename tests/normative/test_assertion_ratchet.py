"""N12-Test-Güte-Ratchet (D-K3-153, Norm-Vorschlag N12) — fail-closed.

Testfunktionen ohne erkennbare Prüfung (kein `assert`, kein `pytest.raises`
im Funktionskörper) dürfen gegenüber `reports/test_assertion_baseline.json`
nur sinken. Jede neue Testfunktion braucht eine Assertion — Tests ohne
Prüfung sind Phantome (Muster: `test_psychoacoustics_noverlap_clamp_runtime`
aus D-K3-125, das dauerhaft ins Leere lief).
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _zahle_ohne_assertion() -> int:
    anzahl = 0
    for pfad in sorted((ROOT / "tests").rglob("test_*.py")):
        try:
            baum = ast.parse(pfad.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        for knoten in ast.walk(baum):
            if not isinstance(knoten, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if not knoten.name.startswith("test_"):
                continue
            hat_assert = any(isinstance(n, ast.Assert) for n in ast.walk(knoten))
            hat_raises = any(
                isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "raises"
                for n in ast.walk(knoten)
            )
            if not hat_assert and not hat_raises:
                anzahl += 1
    return anzahl


def test_ohne_assertion_sinkt_nicht() -> None:
    ist = _zahle_ohne_assertion()
    basis = json.loads((ROOT / "reports" / "test_assertion_baseline.json").read_text(encoding="utf-8"))
    assert ist <= basis["ohne_assertion"], (
        f"N12-Ratchet: {ist} Testfunktionen ohne Assertion > Baseline "
        f"{basis['ohne_assertion']}. Jede neue Testfunktion braucht eine Prüfung "
        f"(Norm N12, D-K3-153)."
    )


def test_baseline_datei_hat_schema() -> None:
    basis = json.loads((ROOT / "reports" / "test_assertion_baseline.json").read_text(encoding="utf-8"))
    assert basis["schema"] == "aurik.test_assertion_inventar/1"
    assert isinstance(basis["ohne_assertion"], int)
