#!/usr/bin/env python3
"""erstelle_praeferenz_dataset — maschinenlesbarer Hör-Urteils-Datensatz (D-K4-11/F15).

Zweck: Der Zielformel-Verdrahtungs-Vertrag (2026-12-08) verlangt ein
hörgestütztes Ziel für das Witness-Re-Training (D-K3-154) und ein
musik-spezifisches Preference-/Wohlklang-Orakel (F15). Die Rohdaten liegen
bereits in den Hörsitzungen — dieses Skript exportiert sie als
trainingsfähigen Datensatz, ohne ein Urteil zu erfinden:

    python3 -B scripts/erstelle_praeferenz_dataset.py [--ausgang <ordner>]

Je Paar-Versuch und Hörer wird eine Zeile geschrieben
(``aurik.praeferenz_urteil/1``):

    {"schema", "sitzung_id", "hoerer", "block", "paar_id", "titel",
     "bestand", "kandidat", "sha256_bestand", "sha256_kandidat",
     "antwort", "gewinner", "simuliert", "zeit"}

``gewinner`` ∈ {"kandidat", "bestand", null} — die Richtungs-Auflösung kommt
aus ``scripts/hoersitzung._gewinner`` (EINE Quelle, §G9 (copilot-instructions.md)).
Sha256-Werte werden aus dem versiegelten Schlüssel übernommen (dort bereits
verifiziert gerechnet) — keine Neuhashung, keine Abweichung.

Deterministisch (§G5 (copilot-instructions.md)): sortierte Iteration, kein
Zufall, keine Zeit in der Logik. Simulierte Sitzungen werden markiert, nie
verworfen. Fail-closed (§V6 (copilot-instructions.md)): unlesbare Sitzungen
werden mit Grund ausgewiesen, nie still übergangen.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.hoersitzung import _gewinner, _lade_antworten

SCHEMA_URTEIL = "aurik.praeferenz_urteil/1"
SCHEMA_MANIFEST = "aurik.praeferenz_manifest/1"
SITZUNG_BASIS = _ROOT / "output_audio" / "hoersitzung"


def _sammlen(basis: Path) -> tuple[list[dict[str, Any]], list[str]]:
    zeilen: list[dict[str, Any]] = []
    warnungen: list[str] = []
    for sitzung in sorted(p for p in basis.glob("sitzung_*") if p.is_dir()):
        plan_pfad = sitzung / "plan.json"
        schluessel_pfad = sitzung / "versiegelt" / "schluessel.json"
        if not (plan_pfad.is_file() and schluessel_pfad.is_file()):
            warnungen.append(f"{sitzung.name}: Plan/Schlüssel fehlt — übersprungen")
            continue
        try:
            plan = json.loads(plan_pfad.read_text(encoding="utf-8"))
            schluessel = json.loads(schluessel_pfad.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            warnungen.append(f"{sitzung.name}: unlesbar ({exc}) — übersprungen")
            continue
        if plan.get("plan_sha256") != schluessel.get("plan_sha256"):
            warnungen.append(f"{sitzung.name}: Plan/Schlüssel-Mismatch — übersprungen (§V6 (copilot-instructions.md))")
            continue
        simuliert = bool(plan.get("simuliert", False))
        sitzung_id = plan.get("sitzung_id", sitzung.name)
        versuche = {vid: v for vid, v in schluessel.get("versuche", {}).items() if v.get("art") == "paar"}
        protokolle = sorted((sitzung / "antworten").glob("*.jsonl"))
        if not protokolle:
            warnungen.append(f"{sitzung.name}: keine Hörer-Antworten — übersprungen")
            continue
        for protokoll in protokolle:
            antworten = _lade_antworten(protokoll)
            for vid, eintrag in sorted(versuche.items()):
                antwort = antworten.get(vid)
                if antwort is None:
                    continue
                zeilen.append(
                    {
                        "schema": SCHEMA_URTEIL,
                        "sitzung_id": sitzung_id,
                        "hoerer": protokoll.stem,
                        "block": eintrag.get("block"),
                        "paar_id": eintrag.get("paar_id"),
                        "titel": eintrag.get("titel"),
                        "bestand": eintrag.get("bestand"),
                        "kandidat": eintrag.get("kandidat"),
                        "sha256_bestand": eintrag.get("sha256_bestand"),
                        "sha256_kandidat": eintrag.get("sha256_kandidat"),
                        "antwort": antwort.get("antwort"),
                        "gewinner": _gewinner(eintrag, antwort.get("antwort", "=")),
                        "simuliert": simuliert,
                        "zeit": antwort.get("zeit"),
                    }
                )
    return zeilen, warnungen


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Hör-Urteils-Datensatz exportieren (D-K4-11/F15)")
    ap.add_argument("--basis", type=Path, default=SITZUNG_BASIS)
    ap.add_argument("--ausgang", type=Path, default=_ROOT / "data" / "praeferenz_dataset")
    args = ap.parse_args(argv)

    zeilen, warnungen = _sammlen(args.basis)
    if not zeilen:
        print("FEHLER: keine auswertbaren Hör-Urteile gefunden.", file=sys.stderr)
        for w in warnungen:
            print(f"  - {w}", file=sys.stderr)
        return 2

    ausgang = Path(args.ausgang)
    ausgang.mkdir(parents=True, exist_ok=True)
    jsonl = ausgang / f"{date.today().isoformat()}_praeferenz_urteile.jsonl"
    with jsonl.open("w", encoding="utf-8") as f:
        for zeile in zeilen:
            f.write(json.dumps(zeile, ensure_ascii=False) + "\n")

    n_echt = sum(1 for z in zeilen if not z["simuliert"])
    n_kandidat = sum(1 for z in zeilen if z["gewinner"] == "kandidat")
    n_bestand = sum(1 for z in zeilen if z["gewinner"] == "bestand")
    manifest = {
        "schema": SCHEMA_MANIFEST,
        "datum": date.today().isoformat(),
        "urteile_gesamt": len(zeilen),
        "urteile_echt": n_echt,
        "siege_kandidat": n_kandidat,
        "siege_bestand": n_bestand,
        "gleichstaende": len(zeilen) - n_kandidat - n_bestand,
        "hoerer": sorted({z["hoerer"] for z in zeilen}),
        "sitzungen": sorted({z["sitzung_id"] for z in zeilen}),
        "paare": sorted({z["paar_id"] for z in zeilen}),
        "quelle": "scripts/erstelle_praeferenz_dataset.py",
        "warnungen": warnungen,
    }
    (ausgang / f"{date.today().isoformat()}_praeferenz_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(f"Datensatz: {jsonl}")
    print(
        f"  {len(zeilen)} Urteile ({n_echt} echt, {len(zeilen) - n_echt} simuliert) | "
        f"Kandidat {n_kandidat} : Bestand {n_bestand} : Gleich {manifest['gleichstaende']} | "
        f"{len(manifest['paare'])} Paare, {len(manifest['sitzungen'])} Sitzungen, {len(manifest['hoerer'])} Hörer"
    )
    for w in warnungen:
        print(f"  WARNUNG: {w}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
