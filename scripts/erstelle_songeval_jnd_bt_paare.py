#!/usr/bin/env python3
"""§0b / D-K4-11: SongEval → BT-Urteile mit JND-Schwelle (Δ ≥ 0,5).

Design D-K4-11: „SongEval nur mit JND-Differenzschwelle“ — Cross-Item-Paare
(verschiedene Songs) sind ein schwächeres Signal als AIME/ODAQ; die
Annotator-Mittelwert-Differenz ≥ 0,5 (Skala 1–5) macht die Wahl-Richtung
verlässlich. Qualitätsmaß = Mittel aus Clarity + Naturalness (die
hörqualitäts-nächsten Dimensionen; reine Gesangs-Clips = Musik, kein Speech).
Deterministisch (§G5 (GEBOTE.md), Seed 42), Seiten balanciert, Anti-Entartungs-Guard
35–65 % fail-closed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from datetime import date
from pathlib import Path

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
SONGEVAL_DATA = REPO_ROOT / "data" / "mushra_songeval"
SONGEVAL_META = SONGEVAL_DATA / "metadata.jsonl"
SEG_DIR = REPO_ROOT / "data" / "songeval_segmente"
_JND = 0.5
_SEED = 42
_KERN_S = 30
_KERN_OFFSET_S = 10
_DIMENSIONEN = ("Clarity", "Naturalness")


def _lade_items() -> list[tuple[Path, float]]:
    items: list[tuple[Path, float]] = []
    for zeile in SONGEVAL_META.read_text(encoding="utf-8").splitlines():
        if not zeile.strip():
            continue
        d = json.loads(zeile)
        ann = d.get("annotation") or []
        werte = [float(a["Clarity"]) + float(a["Naturalness"]) for a in ann if "Clarity" in a and "Naturalness" in a]
        if not werte:
            continue
        pfad = SONGEVAL_DATA / d["file_name"]
        items.append((pfad, float(np.mean(werte)) / 2.0))
    return items


def _schreibe_segment(pfad: Path, idx: int) -> Path:
    ziel = SEG_DIR / f"songeval_{idx:06d}.wav"
    if ziel.is_file():
        return ziel
    audio, sr = sf.read(str(pfad), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    a, b = _KERN_OFFSET_S * sr, (_KERN_OFFSET_S + _KERN_S) * sr
    if b > len(audio):
        a, b = 0, len(audio)
    ziel.parent.mkdir(parents=True, exist_ok=True)
    sf.write(ziel, audio[a:b], sr, subtype="PCM_16")
    return ziel


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jnd", type=float, default=_JND)
    ap.add_argument("--max-paare", type=int, default=2000, help="0 = alle JND-Paare")
    ap.add_argument("--seed", type=int, default=_SEED)
    ap.add_argument("--ausgang", type=str, default="")
    args = ap.parse_args(argv)

    items = _lade_items()
    print(f"SongEval-Items: {len(items)}", flush=True)

    kandidaten: list[tuple[int, int, float]] = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            d = items[i][1] - items[j][1]
            if abs(d) >= args.jnd:
                kandidaten.append((i, j, d))
    print(f"JND-Kandidaten (Δ ≥ {args.jnd}): {len(kandidaten)}", flush=True)

    rng = random.Random(args.seed)
    rng.shuffle(kandidaten)
    if args.max_paare and len(kandidaten) > args.max_paare:
        kandidaten = kandidaten[: args.max_paare]

    pairs: list[dict] = []
    verworfen = 0
    for i, j, d in kandidaten:
        try:
            pa = _schreibe_segment(items[i][0], i)
            pb = _schreibe_segment(items[j][0], j)
        except Exception as exc:
            print(f"VERWORFEN: Segment-Fehler {items[i][0].name}/{items[j][0].name}: {exc}", flush=True)
            verworfen += 1
            continue
        a_besser = d > 0
        tausche = rng.random() < 0.5
        mos_i, mos_j = round(items[i][1], 2), round(items[j][1], 2)
        if tausche:
            pa, pb = pb, pa
            a_besser = not a_besser
            mos_i, mos_j = mos_j, mos_i
        pairs.append(
            {
                "a": str(pa),
                "b": str(pb),
                "choice": "A" if a_besser else "B",
                "titel": Path(str(pa)).stem,
                "mos_a": mos_i,
                "mos_b": mos_j,
                "quelle": "SongEval-JND",
            }
        )
    if verworfen and len(kandidaten) > 0 and verworfen / len(kandidaten) > 0.02:
        print(f"FATAL: {verworfen}/{len(kandidaten)} Paare verworfen (> 2 %) — Abbruch.", file=sys.stderr)
        return 2
    if not pairs:
        print("FATAL: keine verwertbaren Paare.", file=sys.stderr)
        return 2

    anteil_a = sum(1 for p in pairs if p["choice"] == "A") / len(pairs)
    if not (0.35 <= anteil_a <= 0.65):
        print(
            f"FATAL: Paarsatz entartet — choice=A-Anteil {anteil_a:.3f} außerhalb [0,35; 0,65] "
            "(D-K4-11 Anti-Entartungs-Guard).",
            file=sys.stderr,
        )
        return 1

    datum = date.today().isoformat()
    ziel = (
        Path(args.ausgang)
        if args.ausgang
        else (REPO_ROOT / "docs" / "reports" / "current" / f"{datum}_songeval_jnd_bt_paare.json")
    )
    manifest = {
        "schema": "aurik.preference_urteile/2",
        "quelle": "ASLP-lab/SongEval (CC-BY-NC-SA-4.0)",
        "jnd": args.jnd,
        "seed": args.seed,
        "n_paare": len(pairs),
        "verworfen_segment_fehler": verworfen,
        "choice_a_anteil": anteil_a,
        "qualitaetsmass": "Mittel(Clarity, Naturalness) je Annotator, dann Item-Mittel",
        "dimensionen": list(_DIMENSIONEN),
        "meta_sha256": hashlib.sha256(SONGEVAL_META.read_bytes()).hexdigest(),
        "generiert": datum,
        "pairs": pairs,
    }
    ziel.write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Manifest: {ziel} ({len(pairs)} Paare, A-Anteil {anteil_a:.3f}, verworfen {verworfen})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
