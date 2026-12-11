#!/usr/bin/env python3
"""§0b / D-K4-11: ODAQ → BT-Urteile mit JND-Schwelle (ΔMUSHRA ≥ 10 = 0,5 MOS).

Design D-K4-11: „ODAQ nur mit JND-Differenzschwelle“. ODAQ (Fraunhofer IIS,
ODAQ-Collection) liegt lokal vollständig vor (`data/odaq/`, 1,3 GB):
`ODAQ_listening_test/*.xml` (MUSHRA-Scores 0–100 je Trial/System, 26 Rater)
+ `ODAQ_DE_raw_outputs/<trial>/*.wav` (reference + degradierte Systeme).
Paare werden NUR INNERHALB eines Trials gebildet (gleicher Content) — das
stärkste JND-Signal nach AIME (kein Cross-Item-Confound).

**Musik-Domänen-Regel (Betreiber-Vorgabe „Kein Speech trainieren“, 2026-12-10):**
nur die MUSIK_TRIALS werden verarbeitet; Sprach-/Sprach-Musik-Trials
(SH_*, *speech*) sind hart ausgeschlossen (fail-closed, Zählung im Manifest).

Deterministisch (§G5 (GEBOTE.md), Seed 42), Seiten balanciert, Anti-Entartungs-Guard
35–65 % fail-closed; Segment = 30-s-Kern ab Sekunde 30 (gleiche Fensterlage
für alle Systeme eines Trials ⇒ fairer Vergleich), kürzere Dateien voll.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import random
import sys
from datetime import date
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
ODAQ_ROOT = REPO_ROOT / "data" / "odaq"
XML_DIR = ODAQ_ROOT / "ODAQ_listening_test"
RAW_DIR = ODAQ_ROOT / "ODAQ_DE_raw_outputs"
SEG_DIR = REPO_ROOT / "data" / "odaq_segmente"

# Nur reine Musik-Items (Betreiber-Vorgabe: kein Speech im Training).
MUSIK_TRIALS: tuple[str, ...] = (
    "DE_CosmosLandromat_remix1_LD6",
    "DE_CosmosLandromat_remix3_LD3",
    "DE_ElephantsDream_LD0",
    "DE_Meridian_remix1_LD3",
    "DE_Meridian_remix2_LD6",
    "DE_SitaSings_remix1_LD0",
    "DE_SitaSings_remix2_LD6",
)
SPEECH_MUSTER: tuple[str, ...] = ("SH_", "speech")
_JND = 10.0  # MUSHRA 0–100: 0,5 MOS × 20 Punkte/MOS = 10 Punkte
_SEED = 42
_KERN_S = 30  # 30-s-Segment
_KERN_OFFSET_S = 30


def _ist_musik(trial: str) -> bool:
    return trial in MUSIK_TRIALS


def _lade_scores() -> dict[tuple[str, str], list[float]]:
    scores: dict[tuple[str, str], list[float]] = {}
    for pfad in sorted(glob.glob(str(XML_DIR / "*.xml"))):
        root = ElementTree.parse(pfad).getroot()
        for trial in root.iter("trial"):
            name = trial.get("trialName") or ""
            if not _ist_musik(name):
                continue  # Sprach-/Nicht-Musik-Trials: hart ausgeschlossen
            for tf in trial.iter("testFile"):
                file = tf.get("fileName") or ""
                try:
                    wert = float(tf.get("score") or "")
                except ValueError:
                    continue
                scores.setdefault((name, file), []).append(wert)
    return scores


def _schreibe_segment(trial: str, file: str) -> Path | None:
    ziel = SEG_DIR / f"odaq_{trial}__{file}"
    if ziel.is_file():
        return ziel
    quelle = RAW_DIR / trial / file
    if not quelle.is_file():
        return None
    audio, sr = sf.read(str(quelle), dtype="float32")
    a, b = _KERN_OFFSET_S, _KERN_OFFSET_S + _KERN_S
    if b * sr > len(audio):
        a, b = 0, len(audio)  # kurze Datei: voll
    ziel.parent.mkdir(parents=True, exist_ok=True)
    sf.write(ziel, audio[a * sr : b * sr], sr, subtype="PCM_16")
    return ziel


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jnd", type=float, default=_JND, help="MUSHRA-Differenzschwelle (Default 10 = 0,5 MOS)")
    ap.add_argument("--seed", type=int, default=_SEED)
    ap.add_argument("--ausgang", type=str, default="")
    args = ap.parse_args(argv)

    scores = _lade_scores()
    mittel: dict[tuple[str, str], float] = {k: float(np.mean(v)) for k, v in sorted(scores.items())}
    trials = sorted({t for t, _ in mittel})
    print(f"Musik-Trials: {len(trials)}, System-Scores: {len(mittel)}", flush=True)

    # Systeme ohne WAV im Trial-Ordner (LP35/LP70 sind im veröffentlichten
    # Set nicht enthalten) deterministisch vor der Paarbildung ausschließen;
    # die 2-%-Schranke bewacht nur noch unerwartete Ausfälle (sf.read etc.).
    kandidaten: list[tuple[str, str, str, float]] = []
    verworfen = 0
    for trial in trials:
        systeme = [f for f in sorted(f_ for t, f_ in mittel if t == trial) if (RAW_DIR / trial / f).is_file()]
        for i in range(len(systeme)):
            for j in range(i + 1, len(systeme)):
                d = mittel[(trial, systeme[i])] - mittel[(trial, systeme[j])]
                if abs(d) >= args.jnd:
                    kandidaten.append((trial, systeme[i], systeme[j], d))
    print(f"JND-Kandidaten (Δ ≥ {args.jnd}): {len(kandidaten)}", flush=True)

    rng = random.Random(args.seed)
    rng.shuffle(kandidaten)

    pairs: list[dict] = []
    for trial, fa, fb, d in kandidaten:
        pa = _schreibe_segment(trial, fa)
        pb = _schreibe_segment(trial, fb)
        if pa is None or pb is None:
            print(f"VERWORFEN: Segment-Fehler {trial}/{fa} bzw. {fb}", flush=True)
            verworfen += 1
            continue
        a_besser = d > 0
        if rng.random() < 0.5:
            pa, pb = pb, pa
            a_besser = not a_besser
        pairs.append(
            {
                "a": str(pa),
                "b": str(pb),
                "choice": "A" if a_besser else "B",
                "titel": f"odaq_{trial}",
                "trial": trial,
                "quelle": "ODAQ-JND",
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
        else (REPO_ROOT / "docs" / "reports" / "current" / f"{datum}_odaq_jnd_bt_paare.json")
    )
    xml_sha = hashlib.sha256(
        b"".join(sorted(Path(p).read_bytes() for p in glob.glob(str(XML_DIR / "*.xml"))))
    ).hexdigest()
    manifest = {
        "schema": "aurik.preference_urteile/2",
        "quelle": "ODAQ-Collection (Fraunhofer IIS, lokal data/odaq/)",
        "jnd": args.jnd,
        "seed": args.seed,
        "n_paare": len(pairs),
        "verworfen_fehlende_wav": verworfen,
        "choice_a_anteil": anteil_a,
        "musik_trials": list(MUSIK_TRIALS),
        "ausgeschlossen_speech": list(SPEECH_MUSTER),
        "xml_sha256": xml_sha,
        "generiert": datum,
        "pairs": pairs,
    }
    ziel.write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Manifest: {ziel} ({len(pairs)} Paare, A-Anteil {anteil_a:.3f}, verworfen {verworfen})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
