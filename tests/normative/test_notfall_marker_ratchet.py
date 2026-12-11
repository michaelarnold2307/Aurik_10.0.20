"""R23-Ratchet (D-K3-152, Norm-Vorschlag N6) — fail-closed.

§G5 (copilot-instructions.md): Live-RAM-/Swap-Lesestellen im Verarbeitungspfad
brauchen den Marker `# NOTFALL: <Grund>` oder eine dokumentierte
Nicht-Verarbeitungs-Stelle. Die Compliance-Regel R23 meldet die unmarkierten
Stellen (report-only); DIESER Test erzwingt den Ratchet: die Zahl der
unmarkierten Stellen darf gegenüber der Baseline
(`reports/notfall_inventar_baseline.json`) NUR sinken. Jede Abnahme senkt die
Baseline im selben Commit mit — neue unmarkierte Lesestellen sind ein
Commit-Blocker.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from compliance_check import RULES, scan_file

PRODUKTIONS_WURZELN = ("backend", "plugins", "denker", "Aurik10", "cli", "forensics")


def _r23_verstoesse() -> list:
    regel = next(r for r in RULES if r.id == "R23")
    verstoesse = []
    for wurzel in PRODUKTIONS_WURZELN:
        basis = ROOT / wurzel
        if not basis.is_dir():
            continue
        for pfad in sorted(basis.rglob("*.py")):
            verstoesse.extend(scan_file(pfad, [regel], check_fstrings=False))
    return verstoesse


def test_notfall_ratchet_sinkt_nicht() -> None:
    """R23: unmarkierte Live-RAM-/Swap-Lesestellen ≤ Baseline (Ratchet)."""
    verstoesse = _r23_verstoesse()
    n = len(verstoesse)
    baseline_pfad = ROOT / "reports" / "notfall_inventar_baseline.json"
    baseline = json.loads(baseline_pfad.read_text(encoding="utf-8"))
    stellen = sorted({(v.file, v.line) for v in verstoesse})[:10]
    assert n <= baseline["unmarkiert"], (
        f"R23-Ratchet verletzt: {n} unmarkierte Lesestellen > Baseline "
        f"{baseline['unmarkiert']}. Jede neue Live-RAM-/Swap-Lesestelle im "
        f"Verarbeitungspfad braucht '# NOTFALL: <Grund>' im ±3-Zeilen-Fenster "
        f"(§G5 (copilot-instructions.md), D-K3-152). Erste neue Stellen: {stellen}"
    )


def test_baseline_datei_hat_schema() -> None:
    """Die Ratchet-Baseline trägt das Inventar-Schema (fail-closed gegen Verfälschung)."""
    baseline = json.loads((ROOT / "reports" / "notfall_inventar_baseline.json").read_text(encoding="utf-8"))
    assert baseline["schema"] == "aurik.notfall_inventar/1"
    assert baseline["regel"] == "R23"
    assert isinstance(baseline["unmarkiert"], int)
