#!/usr/bin/env python
"""Wohlklang-System-Gate — die Zielformel-Maschinenkriterien sind enforced.

Validiert die Belege des Ordnungs-Konformitäts-Sweeps und des Modul-Audits:
- Sweep-Beleg vorhanden ⇒ Verletzungs-/Voll-Rollback-Zähler MÜSSEN 0 sein
  (Zielformel + Hörordnung §5a) — sonst Exit 1.
- Kein Beleg vorhanden ⇒ Exit 0 mit Hinweis (Messung noch ausstehend,
  z. B. Kampagnen-Phase) — fail-closed auf Evidenz, nicht auf Abwesenheit.

Verwendung: .venv_aurik/bin/python -B scripts/wohlklang_system_gate.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_REPORT_DIR = _ROOT / "docs" / "reports" / "current"


def _belege() -> list[Path]:
    return sorted(
        p
        for p in _REPORT_DIR.glob("*_wohlklang_ordnungs_sweep.jsonl")
    )


def main() -> int:
    belege = _belege()
    if not belege:
        print("ℹ️ Wohlklang-System-Gate: kein Sweep-Beleg vorhanden — Messung ausstehend (kein Verstoß).")
        return 0
    neuester = belege[-1]
    verletzungen = 0
    rollbacks = 0
    for line in neuester.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            z = json.loads(line)
        except json.JSONDecodeError:
            print(f"❌ Wohlklang-System-Gate: unlesbare Zeile in {neuester.name}", file=sys.stderr)
            return 1
        if z.get("violiert"):
            verletzungen += 1
        if z.get("voll_rollback"):
            rollbacks += 1
    if verletzungen or rollbacks:
        print(
            f"❌ Wohlklang-System-Gate: {neuester.name} weist {verletzungen} Ordnungs-Verletzungen "
            f"und {rollbacks} Voll-Rollbacks aus — Zielformel-Kriterium (Zähler → 0) verletzt.",
            file=sys.stderr,
        )
        return 1
    print(f"✅ Wohlklang-System-Gate: {neuester.name} — 0 Verletzungen, 0 Voll-Rollbacks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
