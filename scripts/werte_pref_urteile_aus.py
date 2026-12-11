#!/usr/bin/env python3
"""Pref-Urteile je Defekt-Rezept auswerten (Sitzung → Manifest-Join).

Liest schluessel.json (versuche → paar_id/bestand/kandidat/erstes) + die
Antworten (id → antwort) und bricht die Gewinn-Richtung je Rezept auf.
Report-only, deterministisch, kein Flag.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SITZUNG = REPO_ROOT / "output_audio" / "hoersitzung" / "sitzung_pref"
DEFAULT_MANIFEST = REPO_ROOT / "docs" / "reports" / "current" / "2026-12-05_pref_paare_balanciert.jsonl"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sitzung", type=Path, default=DEFAULT_SITZUNG)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument(
        "--export",
        type=Path,
        default=None,
        help="Trainer-Format JSONL ausgeben ({a,b,choice,titel} je entschiedenem Paar)",
    )
    args = ap.parse_args(argv)

    man = {}
    for l in args.manifest.read_text(encoding="utf-8").splitlines():
        l = l.strip()
        if l:
            z = json.loads(l)
            man[z["id"]] = z

    schluessel = json.loads((args.sitzung / "versiegelt" / "schluessel.json").read_text(encoding="utf-8"))
    antworten = {}
    for f in (args.sitzung / "antworten").glob("*.jsonl"):
        for l in f.read_text(encoding="utf-8").splitlines():
            l = l.strip()
            if l:
                d = json.loads(l)
                antworten[d["id"]] = d.get("antwort")

    cnt: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])  # [restauriert, schaden, gleich]
    export: list[dict] = []
    for tid, v in schluessel["versuche"].items():
        if v.get("block") != "pref_balanciert":
            continue
        m = man.get(v.get("paar_id", ""))
        a = antworten.get(tid)
        if a not in ("1", "2", "="):
            continue
        # Export über ALLE pref-Entscheidungen (auch rezept_kontrast); die
        # Rezept-Tabelle unten filtert auf schaden_vs_restauriert.
        gewaehlt = v.get("erstes") if a == "1" else ("kandidat" if v.get("erstes") == "bestand" else "bestand")
        if a in ("1", "2"):
            export.append(
                {
                    "a": v.get("bestand"),
                    "b": v.get("kandidat"),
                    "choice": "A" if gewaehlt == "bestand" else "B",
                    "titel": v.get("titel", ""),
                }
            )
        if not m or m.get("klasse") != "schaden_vs_restauriert":
            continue
        # Rezept aus dem bestand-Pfad (immer die Schaden-Seite)
        rezept = re.search(r"\(([^)]+)\)\.wav$", v.get("bestand", ""))
        rz = rezept.group(1) if rezept else "?"
        if a == "=":
            cnt[rz][2] += 1
        elif gewaehlt == "kandidat":
            cnt[rz][0] += 1
        else:
            cnt[rz][1] += 1

    print("REZEPT | restauriert | schaden | gleich")
    for rz, (r, s, e) in sorted(cnt.items(), key=lambda kv: -kv[1][1]):
        print(f"{rz:14s} | {r:3d} | {s:3d} | {e:2d}")
    if args.export:
        args.export.parent.mkdir(parents=True, exist_ok=True)
        with open(args.export, "w", encoding="utf-8") as fh:
            json.dump({"pairs": export}, fh, ensure_ascii=False, indent=2)
        print(f"EXPORT: {len(export)} entschiedene Paare nach {args.export}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
