#!/usr/bin/env python3
"""Strategie-Drift-Prüfung — WOHLKLANG_DURCHBRUCHS_STRATEGIE vs. Register.

Die Strategie (§7 „Selbst-Verbesserung“) ist an das SOTA-Defizit-Register
gekoppelt. Dieses Werkzeug prüft fail-closed (Exit 1 bei Drift):

  (a) Jede im Strategie-Dokument zitierte `D-K…`-ID existiert im Register
      (keine Phantom-Zitate nach Zeilen-Löschungen/Umbenennungen).
  (b) Jede Status-Markierung `D-K… (status)` im Dokument stimmt mit dem
      Register-Status der Zeile überein (Zellen-Index 5). Status-Änderungen
      im Register zwingen damit zur Fortschreibung der Strategie.
  (c) Ein „Stand-Block“-Marker existiert (Review-Pflicht-Anker).

Deterministisch, report-only (kein Flag-Flip, keine Register-Änderung).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STRATEGIE = ROOT / "docs" / "guides" / "WOHLKLANG_DURCHBRUCHS_STRATEGIE.md"
REGISTER = ROOT / ".github" / "SOTA_DEFICIT_REGISTER.md"

ID_RE = re.compile(r"D-K\d-\d+")
STATUS_WOERTER = ("offen", "in-arbeit", "geschlossen", "bewusst-akzeptiert")
STATUS_MARKER_RE = re.compile(r"(D-K\d-\d+)\s*\((\w[\w-]*)\)")


def _register_status_map(text: str) -> dict[str, str]:
    """ID -> Status aus den 8-Zellen-Registerzeilen (Status = Zelle 5)."""
    status: dict[str, str] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("| D-K"):
            continue
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if len(cells) >= 6 and ID_RE.fullmatch(cells[0]):
            status[cells[0]] = cells[5]
    return status


def pruefe(strategie_text: str, register_text: str) -> list[str]:
    """Rückgabe = Liste der Drift-Verstöße (leer = sauber)."""
    probleme: list[str] = []
    status_map = _register_status_map(register_text)

    zitiert = set(ID_RE.findall(strategie_text))
    for eid in sorted(zitiert):
        if eid not in status_map:
            probleme.append(f"Zitat `{eid}` fehlt im Register (Phantom-Zitat nach Register-Änderung)")

    for match in STATUS_MARKER_RE.finditer(strategie_text):
        eid, behauptet = match.group(1), match.group(2)
        if behauptet not in STATUS_WOERTER:
            continue
        if eid not in status_map:
            continue  # bereits als Phantom-Zitat gemeldet
        ist = status_map[eid]
        if ist != behauptet:
            probleme.append(
                f"Status-Drift `{eid}`: Strategie behauptet `{behauptet}`, Register sagt `{ist}` — "
                f"Strategie fortschreiben (Review-Trigger §7)"
            )

    if "Stand-Block" not in strategie_text:
        probleme.append("Kein „Stand-Block“-Marker im Strategie-Dokument (§7 Review-Pflicht)")
    return probleme


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--strategie", default=str(STRATEGIE))
    parser.add_argument("--register", default=str(REGISTER))
    args = parser.parse_args(argv)

    strategie_pfad = Path(args.strategie)
    register_pfad = Path(args.register)
    if not strategie_pfad.is_file():
        print(f"FEHLER: Strategie-Dokument fehlt: {strategie_pfad}")
        return 1
    if not register_pfad.is_file():
        print(f"FEHLER: Register fehlt: {register_pfad}")
        return 1

    probleme = pruefe(
        strategie_pfad.read_text(encoding="utf-8"),
        register_pfad.read_text(encoding="utf-8"),
    )
    if probleme:
        for p in probleme:
            print(f"❌ {p}")
        return 1
    print("✅ Strategie-Register-Drift: keine Verstöße")
    return 0


if __name__ == "__main__":
    sys.exit(main())
