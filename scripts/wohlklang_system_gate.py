#!/usr/bin/env python
"""Wohlklang-System-Gate — die Zielformel-Maschinenkriterien sind enforced.

Validiert die Belege des Ordnungs-Konformitäts-Sweeps und des Modul-Audits:
- Sweep-Beleg vorhanden ⇒ Verletzungs-/Voll-Rollback-Zähler MÜSSEN 0 sein
  (Zielformel + Hörordnung §5a) — sonst Exit 1.
- Kein Beleg vorhanden ⇒ Exit 0 mit Hinweis (Messung noch ausstehend,
  z. B. Kampagnen-Phase) — fail-closed auf Evidenz, nicht auf Abwesenheit.

Evidenzwahl (N9, Parallelbetrieb — AGENTS.md): Gates lesen nur GETRACKTE Evidenz (Git-Index, also auch frisch gestagte
Belege des laufenden Commits), gewählt nach der jüngsten Commit-Zeit und nicht nach dem Dateinamen. Vergleichsläufe
(Basis ohne Fix) sind keine Gate-Evidenz: Dateien mit `basis`/`baseline`/`vergleich` im Namen oder in
`docs/reports/current/wohlklang_sweep_vergleichslaeufe.txt` (Zeile `<Datei> — <Grund>`) werden übersprungen.
Befund 2026-12-04: eine ungetrackte Arbeitskopie bzw. ein Vergleichslauf unter dem kanonischen Namen machte das Gate
im Hauptbaum rot, obwohl die getrackte Evidenz grün war. `AURIK_GATE_INCLUDE_UNTRACKED=1` stellt das alte Verhalten
(alle Dateien nach Namen) für lokale Kampagnen-Läufe wieder her.

Verwendung: .venv_aurik/bin/python -B scripts/wohlklang_system_gate.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_REPORT_DIR = _ROOT / "docs" / "reports" / "current"
_PATTERN = "*_wohlklang_ordnungs_sweep*.jsonl"
_MANIFEST_NAME = "wohlklang_sweep_vergleichslaeufe.txt"
_COMPARISON_TOKENS = ("basis", "baseline", "vergleich")
_NEWEST = float("inf")


def _git(*args: str) -> str | None:
    try:
        proc = subprocess.run(["git", *args], cwd=_ROOT, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return proc.stdout


def _comparison_runs() -> set[str]:
    """Namen der als Vergleichslauf deklarierten Dateien (Manifest) — der Grund hinter ` — ` ist Pflicht."""
    manifest = _REPORT_DIR / _MANIFEST_NAME
    if not manifest.is_file():
        return set()
    names: set[str] = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        entry = line.strip()
        if not entry or entry.startswith("#") or " — " not in entry:
            continue
        name, _, reason = entry.partition(" — ")
        if name.strip() and reason.strip():
            names.add(name.strip())
    return names


def _is_comparison(path: Path, declared: set[str]) -> bool:
    return path.name in declared or any(token in path.name.lower() for token in _COMPARISON_TOKENS)


def _commit_time(rel: str) -> float:
    """Zeitpunkt des jüngsten Commits der Datei; nie committet (nur gestagt) ⇒ jüngster Beleg."""
    out = _git("log", "-1", "--format=%ct", "--", rel)
    return float(out.strip()) if out and out.strip() else _NEWEST


def _belege() -> list[Path]:
    """Gate-Evidenz, ältester zuerst: getrackt, kein Vergleichslauf, geordnet nach Commit-Zeit."""
    declared = _comparison_runs()
    if os.environ.get("AURIK_GATE_INCLUDE_UNTRACKED") == "1":
        return [p for p in sorted(_REPORT_DIR.glob(_PATTERN)) if not _is_comparison(p, declared)]
    listed = _git("ls-files", "-z", "--", f"docs/reports/current/{_PATTERN}")
    if listed is None:
        print("⚠️ Wohlklang-System-Gate: keine Git-Umgebung — Evidenz nach Dateinamen (alle Dateien).", file=sys.stderr)
        return [p for p in sorted(_REPORT_DIR.glob(_PATTERN)) if not _is_comparison(p, declared)]
    tracked = [_ROOT / name for name in listed.split("\0") if name]
    tracked = [p for p in tracked if p.is_file() and not _is_comparison(p, declared)]
    return sorted(tracked, key=lambda p: (_commit_time(p.relative_to(_ROOT).as_posix()), p.name))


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
