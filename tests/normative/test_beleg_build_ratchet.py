"""N8-Build-Identitäts-Ratchet (D-K3-153, Norm-Vorschlag N8) — fail-closed.

Norm N8 (gebunden an §G5 (copilot-instructions.md)): Jeder maschinenlesbare
Beleg trägt Commit-Hash + dirty-Flag (`build`-Block aus
`scripts/beleg_identity.py`). Ratchet: Die Zahl der Schema-Belege in
`docs/reports/current/` OHNE `build`-Block darf gegenüber
`reports/beleg_build_baseline.json` nur sinken — neue Belege schreiben
`beleg_meta(schema=…)`.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _zahle_ohne_build() -> int:
    anzahl = 0
    for pfad in sorted((ROOT / "docs" / "reports" / "current").glob("*.json")):
        try:
            daten = json.loads(pfad.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(daten, dict) and "schema" in daten and "build" not in daten:
            anzahl += 1
    return anzahl


def test_belege_ohne_build_sinken_nicht() -> None:
    ist = _zahle_ohne_build()
    basis = json.loads((ROOT / "reports" / "beleg_build_baseline.json").read_text(encoding="utf-8"))
    assert ist <= basis["ohne_build"], (
        f"N8-Ratchet: {ist} Schema-Belege ohne build-Block > Baseline "
        f"{basis['ohne_build']}. Neue Belege brauchen `beleg_meta(schema=…)` "
        f"aus scripts/beleg_identity.py (§G5 (copilot-instructions.md), D-K3-153)."
    )


def test_baseline_datei_hat_schema() -> None:
    basis = json.loads((ROOT / "reports" / "beleg_build_baseline.json").read_text(encoding="utf-8"))
    assert basis["schema"] == "aurik.beleg_build_inventar/1"
    assert isinstance(basis["ohne_build"], int)
