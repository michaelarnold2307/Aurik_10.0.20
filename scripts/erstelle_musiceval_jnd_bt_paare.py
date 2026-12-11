#!/usr/bin/env python3
"""§0b / D-K4-11: MusicEval → BT-Urteile mit JND-Differenzschwelle (ΔMOS ≥ 0,5).

Design D-K4-11: „MusicEval nur mit JND-Differenzschwelle“ — Cross-Item-Paare
(verschiedene Musik) sind ein SCHWÄCHERES Signal als AIME (menschliche
Paarvergleiche); die Experten-MOS-Differenz ≥ JND (0,5) macht die
Wahl-Richtung verlässlich. Deterministisch (§G5 (GEBOTE.md), Seed 42), Seiten balanciert,
Anti-Entartungs-Guard 35–65 % fail-closed.

Ausgabe (konsumierbar von `scripts/train_preference_orakel.py`):
- Segment-WAVs (16-bit, native 16 kHz mono) unter `data/musiceval_segmente/`
  Dateiname `musiceval_<idx>.wav` — `_titel_aus` im Trainer liefert den
  vollen Namen ⇒ GroupKFold je AUDIO (kein Audio steht in Train UND Test).
- Manifest `docs/reports/current/<datum>_musiceval_jnd_bt_paare.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import sys
from datetime import date
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
MUSICEVAL_DATA = REPO_ROOT / "data" / "mushra_musiceval" / "data"
SEG_DIR = REPO_ROOT / "data" / "musiceval_segmente"
_JND = 0.5
_SEED = 42


def _lade_items() -> list[tuple[bytes, float, int]]:
    items: list[tuple[bytes, float, int]] = []
    idx = 0
    for pfad in sorted(MUSICEVAL_DATA.glob("*.parquet")):
        t = pq.read_table(pfad)
        audios = t.column("audio").to_pylist()
        mos = t.column("overall quality").to_pylist()
        for audio, m in zip(audios, mos):
            items.append((audio["bytes"], float(m), idx))
            idx += 1
    return items


def _schreibe_segment(roh: bytes, idx: int) -> Path:
    ziel = SEG_DIR / f"musiceval_{idx:06d}.wav"
    if ziel.is_file():
        return ziel
    audio, sr = sf.read(io.BytesIO(roh), dtype="float32")
    ziel.parent.mkdir(parents=True, exist_ok=True)
    sf.write(ziel, audio, sr, subtype="PCM_16")
    return ziel


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jnd", type=float, default=_JND, help="MOS-Differenzschwelle (Default 0,5)")
    ap.add_argument("--max-paare", type=int, default=2000, help="0 = alle JND-Paare")
    ap.add_argument("--seed", type=int, default=_SEED)
    ap.add_argument("--ausgang", type=str, default="")
    args = ap.parse_args(argv)

    items = _lade_items()
    print(f"MusicEval-Items: {len(items)}", flush=True)

    # JND-Kandidaten: i<j und |ΔMOS| ≥ JND (deterministische Listenreihenfolge).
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
    for i, j, d in kandidaten:
        roh_a, roh_b = items[i][0], items[j][0]
        pa = _schreibe_segment(roh_a, i)
        pb = _schreibe_segment(roh_b, j)
        # d = mos_i - mos_j; d > 0 ⇒ i ist besser. Seiten balanciert (50/50, Seed).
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
                "quelle": "MusicEval-JND",
            }
        )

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
        else (REPO_ROOT / "docs" / "reports" / "current" / f"{datum}_musiceval_jnd_bt_paare.json")
    )
    quell_sha = hashlib.sha256(b"".join(sorted(p.name.encode() for p in MUSICEVAL_DATA.glob("*.parquet")))).hexdigest()
    manifest = {
        "schema": "aurik.preference_urteile/2",
        "quelle": "BAAI/MusicEval (CC-BY-NC-4.0, AudioMOS-2025)",
        "jnd": args.jnd,
        "seed": args.seed,
        "n_paare": len(pairs),
        "choice_a_anteil": anteil_a,
        "quelle_sha256_dateinamen": quell_sha,
        "generiert": datum,
        "pairs": pairs,
    }
    ziel.write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Manifest: {ziel} ({len(pairs)} Paare, A-Anteil {anteil_a:.3f})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
