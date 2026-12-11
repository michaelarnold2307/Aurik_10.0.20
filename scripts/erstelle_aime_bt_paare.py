#!/usr/bin/env python3
"""§0b / D-K4-11: AIME-Survey → BT-Urteils-Manifest („AIME direkt (BT)“).

Quelle: HF `disco-eth/AIME-survey` (CC-BY-4.0), 15.600 menschliche
Paarvergleiche; Subset `question-type == "Music Quality"` (7.800 Paare).
Jedes Paar referenziert 10-s-Segmente (begin/end) in 30-s-Tracks des
`disco-eth/AIME`-Audio-Korpus (6.500 Tracks, 13 Quellmodelle).

Ausgabe (konsumierbar von `scripts/train_preference_orakel.py`):
- Segment-WAVs (16-bit, native 48 kHz) unter `data/aime_segmente/`
  Dateiname `aime_t<track>__<begin>__<end>.wav` — `_titel_aus` im Trainer
  gruppiert über das Präfix `aime_t<track>` (GroupKFold je Track ⇒
  ex-ante-Holdout gegen Track-Leckage, §4-Satz D-K4-11).
- Manifest `docs/reports/current/<datum>_aime_bt_paare.json` mit
  `pairs[].choice ∈ {A, B}` (A = Segment von model-1), deterministisch
  in Survey-Reihenfolge (§G5 (GEBOTE.md), kein RNG).

Guards (fail-closed):
- choice-Anteil je Seite in [0,40; 0,60], sonst Exit 1 (Anti-Entartung).
- Fehlende Track-Referenzen: Abbruch mit Exit 2 (keine stille Lücke).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from datetime import date
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
AIME_AUDIO = REPO_ROOT / "data" / "mushra_aime" / "data"
AIME_SURVEY = REPO_ROOT / "data" / "mushra_aime_survey" / "data" / "train-00000-of-00001.parquet"
SEG_DIR = REPO_ROOT / "data" / "aime_segmente"
ID_INDEX = REPO_ROOT / "data" / "mushra_aime" / "id_index.json"

_QUESTION_FILTER = "Music Quality"


def _sekunden(zeit: str) -> int:
    h, m, s = (int(teil) for teil in zeit.split(":"))
    return h * 3600 + m * 60 + s


def _baue_id_index() -> dict[str, list]:
    """id → [dateiname, zeilenindex] über alle 210 AIME-Parquets (einmalig)."""
    if ID_INDEX.is_file():
        return json.loads(ID_INDEX.read_text(encoding="utf-8"))
    index: dict[str, list] = {}
    for pfad in sorted(AIME_AUDIO.glob("train-*.parquet")):
        t = pq.read_table(pfad, columns=["id"])
        ids = t.column("id").to_pylist()
        for zeile, track_id in enumerate(ids):
            if track_id in index:
                raise SystemExit(f"ID-Index: doppelte id {track_id} ({pfad.name})")
            index[str(track_id)] = [pfad.name, zeile]
    ID_INDEX.write_text(json.dumps(index, sort_keys=True), encoding="utf-8")
    return index


def _norm_id(track_id: str | int) -> str:
    # Survey: int (9…6494); Audio-Korpus: 5-stellig mit führenden Nullen.
    return f"{int(track_id):05d}"


def _segment_pfad(track_id: str | int, begin: str, end: str) -> Path:
    nid = _norm_id(track_id)
    return SEG_DIR / f"aime_t{nid}__{begin.replace(':', '')}__{end.replace(':', '')}.wav"


def _fenster_passt(n_samples: int, a_s: int, b_s: int, sr: int) -> bool:
    # Survey-Anomalien kurzer Tracks (z. B. 3,84 s) referenzieren teils
    # 0–10-s-Fenster — solche Fenster werden deterministisch verworfen.
    return b_s * sr <= n_samples


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--max-paare", type=int, default=0, help="0 = alle Music-Quality-Paare (Determinismus-Test/Kappung)"
    )
    ap.add_argument("--ausgang", type=str, default="")
    args = ap.parse_args(argv)

    survey = pq.read_table(AIME_SURVEY).to_pandas()
    survey = survey[survey["question-type"] == _QUESTION_FILTER].reset_index(drop=True)
    if args.max_paare:
        survey = survey.head(args.max_paare)
    n = len(survey)
    print(f"Music-Quality-Paare: {n}", flush=True)

    survey_bytes = AIME_SURVEY.read_bytes()
    survey_sha = hashlib.sha256(survey_bytes).hexdigest()

    id_index = _baue_id_index()
    print(f"ID-Index: {len(id_index)} Tracks", flush=True)

    # Pass 1: Segment-Bedarf je Parquet-Datei sammeln (Survey-Reihenfolge bleibt
    # im Manifest erhalten; die Extraktion läuft je Datei gebündelt → RAM-arm).
    bedarf: dict[str, list[tuple[int, int, int, str]]] = {}

    def _bedarf_anmelden(track_id: str, begin: str, end: str) -> Path:
        eintrag = id_index.get(_norm_id(track_id))
        if eintrag is None:
            raise KeyError(track_id)
        datei, zeile = eintrag
        a, b = _sekunden(begin), _sekunden(end)
        if b <= a:
            raise ValueError(f"Fenster {begin}-{end} ungueltig")
        ziel = _segment_pfad(track_id, begin, end)
        if not ziel.is_file():
            bedarf.setdefault(datei, []).append((zeile, a, b, str(ziel)))
        return ziel

    paare_survey: list[dict] = []
    for zeile, row in survey.iterrows():
        t1, t2 = str(row["track-1-id"]), str(row["track-2-id"])
        b1, e1, b2, e2 = row["track-1-begin"], row["track-1-end"], row["track-2-begin"], row["track-2-end"]
        try:
            pa = _bedarf_anmelden(t1, b1, e1)
            pb = _bedarf_anmelden(t2, b2, e2)
        except (KeyError, ValueError) as exc:
            print(f"FATAL: Paar {zeile} ({t1}/{t2}) unbrauchbar: {exc}", file=sys.stderr)
            return 2
        paare_survey.append(
            {
                "a": str(pa),
                "b": str(pb),
                "choice": "A" if int(row["answer"]) == 1 else "B",
                "titel": f"aime_t{_norm_id(t1)}",
                "model_a": str(row["model-1"]),
                "model_b": str(row["model-2"]),
                "quelle": "AIME-survey",
            }
        )

    # Pass 2: je Datei laden und alle benötigten Fenster schneiden; Fenster,
    # die über die Track-Länge hinausgehen (Survey-Anomalien kurzer Tracks),
    # werden deterministisch als fehlerhaft markiert — die zugehörigen Paare
    # verwirft Pass 3 (Zählung im Manifest, Fehlerquote-Schranke).
    SEG_DIR.mkdir(parents=True, exist_ok=True)
    fehlerhaft: set[str] = set()
    for datei, fenster in sorted(bedarf.items()):
        t = pq.read_table(AIME_AUDIO / datei)
        for zeile, a, b, zielname in fenster:
            roh = t.column("audio")[zeile].as_py()["bytes"]
            audio, sr = sf.read(io.BytesIO(roh), dtype="float32")
            if not _fenster_passt(len(audio), a, b, sr):
                print(
                    f"VERWORFEN: Fenster {a}-{b}s außerhalb Track {datei}:{zeile} (n={len(audio) / sr:.1f}s)",
                    flush=True,
                )
                fehlerhaft.add(zielname)
                continue
            sf.write(zielname, audio[a * sr : b * sr], sr, subtype="PCM_16")
        print(f"Datei {datei}: {len(fenster)} Fenster extrahiert", flush=True)

    pairs = [p for p in paare_survey if p["a"] not in fehlerhaft and p["b"] not in fehlerhaft]
    verworfen = len(paare_survey) - len(pairs)
    if verworfen and len(paare_survey) > 0 and verworfen / len(paare_survey) > 0.02:
        print(
            f"FATAL: {verworfen}/{len(paare_survey)} Paare verworfen (> 2 % Fehlerquote) — Abbruch.",
            file=sys.stderr,
        )
        return 2
    if not pairs:
        print("FATAL: keine verwertbaren Paare.", file=sys.stderr)
        return 2

    anteil_a = sum(1 for p in pairs if p["choice"] == "A") / len(pairs)
    if not (0.40 <= anteil_a <= 0.60):
        print(
            f"FATAL: Paarsatz entartet — choice=A-Anteil {anteil_a:.3f} außerhalb [0,40; 0,60] "
            "(D-K4-11 Anti-Entartungs-Guard).",
            file=sys.stderr,
        )
        return 1

    datum = date.today().isoformat()
    ziel = (
        Path(args.ausgang)
        if args.ausgang
        else REPO_ROOT / "docs" / "reports" / "current" / f"{datum}_aime_bt_paare.json"
    )
    manifest = {
        "schema": "aurik.preference_urteile/2",
        "quelle": "disco-eth/AIME-survey (CC-BY-4.0) + disco-eth/AIME",
        "survey_sha256": survey_sha,
        "filter": _QUESTION_FILTER,
        "n_paare": len(pairs),
        "verworfen_fenster_ausserhalb": verworfen,
        "choice_a_anteil": anteil_a,
        "generiert": datum,
        "pairs": pairs,
    }
    ziel.write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Manifest: {ziel} ({len(pairs)} Paare, A-Anteil {anteil_a:.3f})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
