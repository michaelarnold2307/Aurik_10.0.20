"""Commit-Nachrichten-Vertrag (N7/N9, §G15 (copilot-instructions.md), AGENTS.md §2) — commit-msg-Hook.

Zwei Pflichten, die kein Datei-Gate prüfen kann, weil sie die Nachricht betreffen:

1. SKIP-Begründungspflicht: Wird beim Commit `SKIP=<hook,…>` gesetzt, nennt die Nachricht für JEDEN ausgelassenen
   Hook eine Begründung in der Zeile
       Pre-Commit-Auslassung (SKIP, begründet): <hook> (<Grund, mind. 10 Zeichen>), <hook2> (<Grund>)
   Befund 2026-12-04: Hooks wurden unter Last oder wegen Fremd-Altlasten ausgelassen; die Auslassung stand nur
   im Chat, nicht im Commit. Das Contract-Gate selbst ist nicht auslassbar.
2. Abnahme-Tier (Warnstufe, §G15 (copilot-instructions.md)): Ändert der Commit den Produktionspfad, nennt die Nachricht
   `Abnahme-Tier: 0` (Modul-/Gate-Abnahme, nichts klangwirksam) oder `Abnahme-Tier: 1` (System-Abnahme am
   Gesamtpfad belegt). Fehlt die Zeile, warnt der Hook (Exit 0) — harte Konsequenzen brauchen erst eine Kalibrierung.

Aufruf als commit-msg-Hook: `python scripts/commit_msg_contract.py <Nachrichtendatei>`.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
from pathlib import Path

try:
    from scripts.gate_roots import is_production_path
except ImportError:  # Standalone-Aufruf (sys.path[0] = scripts/)
    from gate_roots import is_production_path

logger = logging.getLogger(__name__)

HOOK_ID = "aurik-commit-msg-contract"
SKIP_LINE_PREFIX = "Pre-Commit-Auslassung (SKIP, begründet):"
MIN_REASON_CHARS = 10
TIER_RX = re.compile(r"^Abnahme-Tier:\s*[01]\b", re.MULTILINE)


def skipped_hooks(skip_env: str | None) -> list[str]:
    """Hook-IDs aus der `SKIP`-Umgebungsvariable (kommagetrennt, wie Pre-Commit sie liest)."""
    return [item.strip() for item in (skip_env or "").replace(" ", ",").split(",") if item.strip()]


def missing_skip_reasons(message: str, skipped: list[str]) -> list[str]:
    """Ausgelassene Hooks ohne begründeten Eintrag in der `Pre-Commit-Auslassung`-Zeile (HOOK_ID selbst: Verstoß)."""
    reason_lines = [line for line in message.splitlines() if line.startswith(SKIP_LINE_PREFIX)]
    problems = []
    for hook in skipped:
        if hook == HOOK_ID:
            problems.append(f"{hook}: das Commit-Vertrag-Gate lässt sich nicht selbst auslassen")
            continue
        pattern = re.compile(rf"(?<![\w-]){re.escape(hook)}\s*\(([^)]{{{MIN_REASON_CHARS},}})\)")
        if not any(pattern.search(line) for line in reason_lines):
            problems.append(
                f"{hook}: Begründung fehlt — Zeile `{SKIP_LINE_PREFIX} {hook} (<Grund, mind. {MIN_REASON_CHARS} Zeichen>)`"
            )
    return problems


def tier_warning(message: str, staged: list[str]) -> str | None:
    """Warnung, wenn der Commit den Produktionspfad ändert, die Nachricht aber keinen Abnahme-Tier nennt."""
    touched = [name for name in staged if is_production_path(name)]
    if touched and not TIER_RX.search(message):
        return (
            f"{len(touched)} Produktionsdatei(en) geändert (z. B. {touched[0]}), aber keine Zeile "
            "`Abnahme-Tier: 0|1` — 0 = Modul-/Gate-Abnahme, 1 = System-Abnahme am Gesamtpfad (§G15 (copilot-instructions.md))."
        )
    return None


def staged_files() -> list[str]:
    done = subprocess.run(["git", "diff", "--cached", "--name-only"], capture_output=True, text=True, check=False)
    return done.stdout.splitlines() if done.returncode == 0 else []


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        print("commit_msg_contract: keine Nachrichtendatei übergeben", file=sys.stderr)
        return 2
    message = Path(args[0]).read_text(encoding="utf-8", errors="replace")
    problems = missing_skip_reasons(message, skipped_hooks(os.environ.get("SKIP")))
    for problem in problems:
        print(f"❌ SKIP ohne Begründung — {problem}", file=sys.stderr)
    warning = tier_warning(message, staged_files())
    if warning:
        print(f"⚠️  {warning}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
