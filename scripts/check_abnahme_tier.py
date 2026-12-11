"""scripts/check_abnahme_tier.py — N7 Abnahme-Tier-Deklaration (commit-msg-Hook).

Norm-Vorschlag N7 (gebunden an §G15 (copilot-instructions.md) „System-Abnahme
vor Modul-Abnahme“): Der Commit deklariert seinen Abnahme-Tier in der
Commit-Body-Zeile `Abnahme-Tier: 0|1`.

- Tier 0 (bit-identisch: Logging, Typing, Doku, Tests, Gate-Skripte,
  Kommentare): Modul-/Gate-Tests + Beleg der Bit-Identität genügen.
- Tier 1 (klangwirksam): zwingend eine Body-Zeile `System-Abnahme: <Beleg>`
  (Rollback-Zähler, B1≡B2, Never-worsen — §G15 (copilot-instructions.md)).

Fehlt die Deklaration oder deklariert Tier 1 ohne System-Abnahme-Zeile,
blockt der Hook (Exit 1). `SKIP=aurik-abnahme-tier` hebt ihn auf.
"""

from __future__ import annotations

import sys
from pathlib import Path


def _pruefe(nachricht: str) -> list[str]:
    fehler: list[str] = []
    zeilen = nachricht.splitlines()
    tier_zeile = [z for z in zeilen if z.strip().startswith("Abnahme-Tier:")]
    if not tier_zeile:
        fehler.append(
            "Commit-Body braucht die Zeile 'Abnahme-Tier: 0' (bit-identisch) "
            "oder 'Abnahme-Tier: 1' (klangwirksam) — Norm-Vorschlag N7, "
            "§G15 (copilot-instructions.md)."
        )
        return fehler
    tier = tier_zeile[0].split(":", 1)[1].strip()
    if tier not in ("0", "1"):
        fehler.append(f"Abnahme-Tier muss 0 oder 1 sein, nicht '{tier}' (N7/§G15 (copilot-instructions.md)).")
        return fehler
    if tier == "1":
        abnahme = [z for z in zeilen if z.strip().startswith("System-Abnahme:")]
        if not abnahme or not abnahme[0].split(":", 1)[1].strip():
            fehler.append(
                "Tier 1 (klangwirksam) braucht eine Body-Zeile 'System-Abnahme: <Beleg>' "
                "(Rollback-Zähler, B1≡B2, Never-worsen — "
                "§G15 (copilot-instructions.md))."
            )
    return fehler


def main(argv: list[str] | None = None) -> int:
    argv = list(argv or sys.argv[1:])
    if not argv:
        print("Aufruf: check_abnahme_tier.py <commit-msg-Datei>", file=sys.stderr)
        return 2
    text = Path(argv[0]).read_text(encoding="utf-8", errors="replace")
    fehler = _pruefe(text)
    if fehler:
        for f in fehler:
            print(f"❌ {f}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
