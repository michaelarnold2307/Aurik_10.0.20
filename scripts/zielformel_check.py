#!/usr/bin/env python
"""Zielformel-Pin — die oberste Leitlinie darf nie still entfernt/aufgeweicht werden.

Prüft fail-closed, dass die Zielformel in der normativen Spitze
(`.github/copilot-instructions.md`) vollständig und in der richtigen
Prioritätsfolge steht. Entfernt/umformuliert jemand die Leitlinie, fällt
der Pre-Commit-Gate — die Zieldefinition ist damit tamper-proof.

Verwendung: .venv_aurik/bin/python -B scripts/zielformel_check.py
Exit 0 = Zielformel vollständig; Exit 1 = Verstoß (mit Fehlertext).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_QUELLE = _ROOT / ".github" / "copilot-instructions.md"

_PFLICHT = [
    ("Header", r"## Zielformel — oberste Leitlinie"),
    ("Schwelle", r"Maskierungsschwelle − 6 dB"),
    ("Prioritätsfolge-Header", r"Prioritätsfolge \(unumkehrbar\)"),
    ("P1-Schadensfreiheit", r"Schadensfreiheit.*Hörordnung Ebene 1 \+ Never-worsen-Boden"),
    ("P2-Hörbarkeit", r"Hörbarkeits-Reduktion.*§G13"),  # §G13 (copilot-instructions.md)
    ("P3-Ordnung", r"Ordnungs-Konformität.*lexikografische Ordnung"),
    ("P4-Wohlklang", r"Wohlklang-Steigerung.*Ebene 4"),
    ("Maximum-Schranke", r"Maximum.*innerhalb\**\s+dieser Schranken"),
    ("Über-Bearbeitungs-Verbot", r"mehr\s*Bearbeitung als .*?nötig ist, ist ein \*\*Verstoß\*\*"),
]


def main() -> int:
    text = _QUELLE.read_text(encoding="utf-8")
    fehler: list[str] = []
    for name, muster in _PFLICHT:
        if not re.search(muster, text, re.S):
            fehler.append(f"Zielformel unvollständig: '{name}' fehlt (Muster: {muster})")
    # Prioritätsfolge in der richtigen Reihenfolge (über re.search-Positionen)
    pos = [m.start() if (m := re.search(muster, text, re.S)) else -1 for _, muster in _PFLICHT[2:6]]
    if any(p < 0 for p in pos):
        fehler.append("Zielformel: Prioritätsfolge nicht vollständig auffindbar")
    elif not (pos[0] < pos[1] < pos[2] < pos[3]):
        fehler.append("Zielformel: Prioritätsfolge in falscher Reihenfolge (P1–P4 gefordert)")
    if fehler:
        for f in fehler:
            print(f"❌ {f}", file=sys.stderr)
        return 1
    print("✅ Zielformel vollständig und in korrekter Prioritätsfolge.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
