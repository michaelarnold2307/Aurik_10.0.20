#!/usr/bin/env python3
"""Paar-Ablations-Runner D-K4-14 (Modus B2) — Mess-Werkzeug, kein Flag.

Hintergrund (Register D-K4-14/D-K3-110): 15 Phasen mit Modus-B-Delta
sub-0,001 gelten als „neutral“, sind aber nur auf 6 Titeln gemessen. Der
Interaktions-Beweis läuft als Paar-Ablation: für jedes ungeordnete
Phasen-Paar wird die gemeinsame Auslassung `AURIK_PHASE_AUSLASSEN="A,B"`
(mehrfachfähig, `phase_auslassungen_anwenden` in unified_restorer_v3.py)
je Titel gemessen und gegen die Basis-Messung (keine Auslassung) aus dem
Modus-B-Beleg verglichen.

Fail-closed-Neutral-Regel (§G5 (copilot-instructions.md), deterministisch):
Ein Paar zählt nur dann als „neutral bestätigt“, wenn für JEDE nicht
ausgelassene Phase P und JEDE Ziel-Dimension gilt
|delta_basis(P) − delta_abl(P)| < 0,001 UND der Ablations-Lauf weder
violiert noch voll-rollbackt. Basis-Zeile fehlt ⇒ `neutral: null` + Grund
(nie als neutral gezählt). Verletzung/Rollback im Ablations-Lauf ⇒ NICHT
neutral (die Auslassung hat etwas ausgelöst — Beweis der Wirksamkeit).

Resume-Schlüssel: (stamm, sortierte Auslassungs-IDs). Tier-1 zuerst: die
Reihenfolge der `--phasen`-Liste bestimmt die combinations-Reihenfolge
(Tier-1-Paare zuerst übergeben ⇒ zuerst gemessen).

Laufzeit: 78 Paare × 6 Titel, je Titel ~12 min Pipeline ⇒ ~8–10 Tage seriell.
NICHT parallel zum Wohlklang-Sweep/DRT-12 (Skript-Docstring des
Modul-Audits). Start nach Sweep-Green, `nice -n 19`.

Beispiel:
    AURIK_FORCE_CPU=1 AURIK_NO_RT_LIMIT=1 nice -n 19 .venv_aurik/bin/python -B \\
      scripts/wohlklang_modul_audit_pair.py \\
      --basis docs/reports/current/2026-12-03_wohlklang_modul_audit.jsonl \\
      --phasen phase_04_surface_noise_reduction,phase_08_impulse_removal,... \\
      --verzeichnis data/schadens_proben --ausgang docs/reports/current/\\
      2026-12-XX_wohlklang_paar_ablationen.jsonl
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.wohlklang_modul_audit import messe_titel, waehle_titel

logger = logging.getLogger(__name__)

_AUSLASSUNG_ENV = "AURIK_PHASE_AUSLASSEN"
_NEUTRAL_GRENZE = 0.001
_SCHEMA = "aurik.wohlklang_paar_ablation/1"


def bewerte_paar_neutral(
    basis_flach: dict[str, dict[str, float]],
    abl_flach: dict[str, dict[str, float]],
    ausgelassene: set[str],
    violiert: bool,
    voll_rollback: bool,
) -> tuple[bool | None, float]:
    """Fail-closed-Neutral-Entscheidung (reine Funktion, §G5 (GEBOTE.md)).

    True  = neutral bestätigt (alle Nicht-Auslassungs-Deltas < 0,001 und kein
            Verletzungs-/Rollback-Ereignis),
    False = wirksam belegt (Delta >= 0,001 ODER Verletzung/Rollback),
    None  = nicht entscheidbar (Basis leer).
    """
    if not basis_flach:
        return None, 0.0
    if violiert or voll_rollback:
        return False, float("inf")
    max_delta = 0.0
    for pid, goals in basis_flach.items():
        if pid in ausgelassene:
            continue
        abl_goals = abl_flach.get(pid, {})
        for goal, basis_val in goals.items():
            abl_val = abl_goals.get(goal, basis_val)
            max_delta = max(max_delta, abs(float(basis_val) - float(abl_val)))
    return max_delta < _NEUTRAL_GRENZE, round(max_delta, 6)


def _basis_laden(pfad: Path) -> dict[str, dict[str, dict[str, float]]]:
    basis: dict[str, dict[str, dict[str, float]]] = {}
    if not pfad.exists():
        return basis
    for line in pfad.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            z = json.loads(line)
        except Exception as exc:
            logger.warning("JSON-Zeile unlesbar (Überspringe): %s (%s)", line[:80], exc)
            continue
        stamm = str(z.get("stamm", ""))
        if stamm:
            basis[stamm] = {str(k): dict(v) for k, v in dict(z.get("phase_deltas") or {}).items()}
    return basis


def _resume_laden(pfad: Path) -> set[tuple[str, str]]:
    fertig: set[tuple[str, str]] = set()
    if not pfad.exists():
        return fertig
    for line in pfad.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            z = json.loads(line)
        except Exception as exc:
            logger.warning("JSON-Zeile unlesbar (Überspringe): %s (%s)", line[:80], exc)
            continue
        fertig.add((str(z.get("stamm", "")), str(z.get("auslassung", ""))))
    return fertig


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--basis", required=True, help="Modus-B-Basis-Beleg (JSONL, phase_deltas je Titel)")
    ap.add_argument("--phasen", required=True, help="Komma-Liste der Phasen-IDs (Tier-1 zuerst)")
    ap.add_argument("--verzeichnis", default=str(REPO_ROOT / "data" / "schadens_proben"))
    ap.add_argument("--paare", type=int, default=6, help="Zahl der Titel (deterministische Auswahl)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rezepte", default="", help="Komma-Liste; leer = alle")
    ap.add_argument("--fenster", type=float, default=0.0, help=">0 = nur Fenster dieser Länge")
    ap.add_argument("--ausgang", required=True, help="JSONL-Sammel-Beleg")
    args = ap.parse_args(argv)

    phasen = [p.strip() for p in args.phasen.split(",") if p.strip()]
    if len(phasen) < 2:
        print("FEHLER: --phasen braucht >= 2 Phasen-IDs")
        return 2
    paare_liste = list(itertools.combinations(phasen, 2))
    rezepte = {r.strip() for r in args.rezepte.split(",") if r.strip()}
    auswahl = waehle_titel(Path(args.verzeichnis), rezepte, args.paare, args.seed)
    if not auswahl:
        print("FEHLER: keine Titel im Verzeichnis")
        return 2

    basis = _basis_laden(Path(args.basis))
    ausgang = Path(args.ausgang)
    ausgang.parent.mkdir(parents=True, exist_ok=True)
    fertig = _resume_laden(ausgang)
    if fertig:
        print(f"PAAR-RESUME: {len(fertig)} Läufe bereits fertig", flush=True)

    gesamt = neutral = wirksam = unklar = 0
    alt_env = os.environ.get(_AUSLASSUNG_ENV)
    try:
        for pfad in auswahl:
            stamm = pfad.name
            basis_flach = basis.get(stamm, {})
            for a, b in paare_liste:
                auslassung = ",".join(sorted((a, b)))
                schluessel = (stamm, auslassung)
                if schluessel in fertig:
                    continue
                gesamt += 1
                os.environ[_AUSLASSUNG_ENV] = auslassung
                try:
                    zeile = messe_titel(pfad, args.fenster)
                finally:
                    if alt_env is None:
                        os.environ.pop(_AUSLASSUNG_ENV, None)
                    else:
                        os.environ[_AUSLASSUNG_ENV] = alt_env
                if zeile is None:
                    unklar += 1
                    continue
                abl_flach = {str(k): dict(v) for k, v in dict(zeile.get("phase_deltas") or {}).items()}
                entscheid, max_delta = bewerte_paar_neutral(
                    basis_flach,
                    abl_flach,
                    {a, b},
                    bool(zeile.get("violiert")),
                    bool(zeile.get("voll_rollback")),
                )
                if entscheid is True:
                    neutral += 1
                elif entscheid is False:
                    wirksam += 1
                else:
                    unklar += 1
                out = {
                    "schema": _SCHEMA,
                    "stamm": stamm,
                    "phasen": sorted((a, b)),
                    "auslassung": auslassung,
                    "max_abs_delta": max_delta,
                    "neutral": entscheid,
                    "violiert": bool(zeile.get("violiert")),
                    "voll_rollback": bool(zeile.get("voll_rollback")),
                    "ablauf_phasen": len(abl_flach),
                }
                with ausgang.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(out, ensure_ascii=False) + "\n")
                print(
                    f"[{stamm} | {auslassung}] neutral={entscheid} max|Δ|={max_delta} "
                    f"violiert={out['violiert']} rollback={out['voll_rollback']}",
                    flush=True,
                )
    finally:
        if alt_env is None:
            os.environ.pop(_AUSLASSUNG_ENV, None)
        else:
            os.environ[_AUSLASSUNG_ENV] = alt_env

    print(
        f"PAAR_ABLATION_DONE: {gesamt} neu | neutral={neutral} wirksam={wirksam} "
        f"unklar={unklar} (Basis fehlt/messfehler) | Resume={len(fertig)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
