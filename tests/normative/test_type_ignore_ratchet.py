"""N10-Type-Ignore-Ratchet (D-K3-153, Norm-Vorschlag N10) — fail-closed.

Norm N10: `# type: ignore[code]  # Grund` ist Pflicht; kein Ignore auf dem
Ergebnis eines Aufrufs; Zahl ohne Grund und Zahl der `[misc]`-Ignores nur
sinkend. Dieser Test erzwingt den Ratchet gegen
`reports/type_ignore_baseline.json` — neue Ignores ohne Grund oder mit
`[misc]` blocken den Commit; jede Abnahme senkt die Baseline im selben Commit.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

PRODUKTIONS_WURZELN = ("backend", "plugins", "denker", "Aurik10", "cli", "forensics")
_IGNORE_RX = re.compile(r"#\s*type:\s*ignore(?:\[([^\]]*)\])?(?:\s*(.*))?$")


def _inventar() -> dict[str, int]:
    ohne = 0
    misc = 0
    for wurzel in PRODUKTIONS_WURZELN:
        basis = ROOT / wurzel
        if not basis.is_dir():
            continue
        for pfad in sorted(basis.rglob("*.py")):
            for zeile in pfad.read_text(encoding="utf-8", errors="replace").splitlines():
                m = _IGNORE_RX.search(zeile)
                if not m:
                    continue
                codes, grund = m.group(1), (m.group(2) or "").strip()
                if codes and "misc" in codes:
                    misc += 1
                if not grund:
                    ohne += 1
    return {"ohne_grund": ohne, "misc": misc}


def _baseline() -> dict:
    return json.loads((ROOT / "reports" / "type_ignore_baseline.json").read_text(encoding="utf-8"))


def test_type_ignore_ohne_grund_sinkt_nicht() -> None:
    ist = _inventar()
    basis = _baseline()
    assert ist["ohne_grund"] <= basis["ohne_grund"], (
        f"N10-Ratchet: {ist['ohne_grund']} Ignores ohne Grund > Baseline "
        f"{basis['ohne_grund']}. Jeder neue Ignore braucht '# type: ignore[code]  # Grund' "
        f"(Norm N10, D-K3-153)."
    )


def test_type_ignore_misc_sinkt_nicht() -> None:
    ist = _inventar()
    basis = _baseline()
    assert ist["misc"] <= basis["misc"], (
        f"N10-Ratchet: {ist['misc']} [misc]-Ignores > Baseline {basis['misc']}. "
        f"[misc]-Ignores auf Aufrufer-Ergebnissen verdecken reale Typfehler "
        f"(Muster D-K3-133)."
    )


def test_baseline_datei_hat_schema() -> None:
    basis = _baseline()
    assert basis["schema"] == "aurik.type_ignore_inventar/1"
    assert isinstance(basis["ohne_grund"], int)
    assert isinstance(basis["misc"], int)
