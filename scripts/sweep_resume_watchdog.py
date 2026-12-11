#!/usr/bin/env python3
"""Sweep-Resume-Watchdog — fängt externe Kills (OOM-Killer/Runtime) verlustfrei ab.

Der Wohlklang-Sweep (`scripts/wohlklang_ordnungs_sweep.py`) ist ein Stundenlauf
mit hoher RAM-Last: Volltitel-Korpus, Plugin-Ladezyklen (LAION-CLAP/PANNs/…)
und PLM-Evictions. Unter Speicherdruck (99 % RAM, 424 MB frei) kann der
OOM-Killer den Prozess OHNE Traceback beenden — Befund 2026-12-09: zwei
Abbrüche ohne EXIT-Marker, die Evidenz-JSONL blieb unversehrt (jede Messzeile
wird erst nach Titel-Abschluss geschrieben ⇒ Resume verlustfrei).

Dieser Watchdog startet den Sweep neu, solange weniger als `--ziel`
Messzeilen vorliegen. Jeder Abbruch wird mit Exit-Code geloggt (§V6 (copilot-instructions.md)
(VERBOTEN.md): kein Stillfehler). Deterministisch (§G5 (copilot-instructions.md)):
er startet nur denselben seed-gebundenen Befehl erneut — keine Messung wird
verändert. Kein Kill laufender Sweeps (der Sweep darf Stunden je Titel brauchen;
Timeout je Versuch 24 h).

Nutzung:
  python scripts/sweep_resume_watchdog.py --ziel 10 --ausgang <jsonl> \
      -- <sweep-befehl mit --ausgang <jsonl>>

Beispiel:
  AURIK_FORCE_CPU=1 AURIK_NO_RT_LIMIT=1 setsid .venv_aurik/bin/python -B \
    scripts/sweep_resume_watchdog.py --ziel 10 \
    --ausgang docs/reports/current/2026-12-06_wohlklang_ordnungs_sweep.jsonl -- \
    .venv_aurik/bin/python -B scripts/wohlklang_ordnungs_sweep.py \
    --paare 10 --seed 42 --verzeichnis data/wohlklang_sweep_volltitel_20261206 \
    --ausgang docs/reports/current/2026-12-06_wohlklang_ordnungs_sweep.jsonl

Exit-Codes: 0 = Ziel erreicht; 3 = Ziel nach --max-versuche nicht erreicht
(fail-closed — kein stiller Teilerfolg); 2 = Argument-/Dateifehler.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s WATCHDOG %(message)s")
logger = logging.getLogger("sweep_resume_watchdog")

ROOT = Path(__file__).resolve().parent.parent

VERSUCHS_TIMEOUT_S = 24 * 3600
WARTE_NACH_ABBRUCH_S = 60


def _zaehle_messzeilen(ausgang: Path) -> int:
    """Zählt abgeschlossene Messzeilen (Zeilen ohne Manifest-`titles`-Key)."""
    if not ausgang.is_file():
        return 0
    zaehler = 0
    try:
        with ausgang.open(encoding="utf-8") as stream:
            for zeile in stream:
                if not zeile.strip():
                    continue
                daten = json.loads(zeile)
                if "titles" not in daten:
                    zaehler += 1
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Evidenz nicht zählbar (%s) — zähle als 0 (fail-closed)", exc)
        return 0
    return zaehler


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ziel", type=int, default=10, help="Zahl der Ziel-Messzeilen")
    ap.add_argument("--ausgang", required=True, type=Path, help="Sweep-Evidenz (JSONL)")
    ap.add_argument("--max-versuche", type=int, default=20, help="Maximale Neustarts")
    ap.add_argument("--warte-sek", type=int, default=WARTE_NACH_ABBRUCH_S)
    args, befehl = ap.parse_known_args(argv)
    if not befehl or befehl[0] == "--":
        befehl = befehl[1:] if befehl and befehl[0] == "--" else []
    if not befehl:
        ap.error("Kein Sweep-Befehl nach '--' angegeben")
    if args.ziel < 1 or args.max_versuche < 0 or args.warte_sek < 0:
        ap.error("ziel >= 1; max-versuche und warte-sek >= 0")

    ausgang = Path(args.ausgang)
    for versuch in range(1, args.max_versuche + 1):
        fertig = _zaehle_messzeilen(ausgang)
        if fertig >= args.ziel:
            logger.info("Ziel erreicht: %d/%d Messzeilen — Watchdog beendet.", fertig, args.ziel)
            return 0
        log_pfad = Path(f"/tmp/sweep_watchdog_{Path(befehl[0]).name or 'sweep'}_v{versuch}.log")
        logger.info(
            "Versuch %d/%d: %d/%d Messzeilen — starte %s (Log: %s)",
            versuch,
            args.max_versuche,
            fertig,
            args.ziel,
            befehl[0],
            log_pfad,
        )
        with log_pfad.open("w", encoding="utf-8") as log_stream:
            try:
                proc = subprocess.run(
                    befehl,
                    cwd=str(ROOT),
                    stdout=log_stream,
                    stderr=subprocess.STDOUT,
                    timeout=VERSUCHS_TIMEOUT_S,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                logger.warning(
                    "Versuch %d: Zeitüberschreitung nach %d s (%s) — Resume folgt.", versuch, VERSUCHS_TIMEOUT_S, exc
                )
                proc = None
            except OSError as exc:
                logger.error("Versuch %d: Start fehlgeschlagen (%s) — Abbruch des Watchdogs.", versuch, exc)
                return 3
        if proc is not None and proc.returncode != 0:
            logger.warning(
                "Versuch %d: Sweep endete mit Exit %d (externer Kill/OOM ohne Traceback möglich) — Resume folgt.",
                versuch,
                proc.returncode,
            )
        if versuch < args.max_versuche:
            logger.info("Warte %d s vor dem nächsten Versuch.", args.warte_sek)
            time.sleep(args.warte_sek)

    fertig = _zaehle_messzeilen(ausgang)
    if fertig >= args.ziel:
        logger.info("Ziel erreicht: %d/%d Messzeilen — Watchdog beendet.", fertig, args.ziel)
        return 0
    logger.error(
        "Watchdog abgelaufen: %d/%d Messzeilen nach %d Versuchen (fail-closed).", fertig, args.ziel, args.max_versuche
    )
    return 3


if __name__ == "__main__":
    sys.exit(main())
