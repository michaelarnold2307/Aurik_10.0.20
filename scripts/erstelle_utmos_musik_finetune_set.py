#!/usr/bin/env python3
"""§0b / D-K4-4: Musik-MOS-Finetune-Datensatz für UTMOSv2 (echte menschliche Labels).

Das Pseudo-MOS-Substrat (`overfitprolabse/subjective_audio_quality`) ist vom
Host-Netz nicht beschaffbar (Download hängt bei 0/74 LFS-Dateien) — ersetzt
durch die BESCHAFFTEN echten menschlichen Musik-Ratings (Betreiber-Richtung
models/utmosv2/ als Trainings-Basis, 2026-12-10):

- MusicEval  (`overall quality`, Experten-MOS 1–5)   → data/musiceval_segmente/
- ODAQ        (MUSHRA 0–100 → MOS = score/20)        → data/odaq_segmente/
- SongEval    (Mittel Clarity+Naturalness 1–5)       → data/songeval_segmente/
- AES_natural (Production_Quality 1–10 → MOS = /2)   → data/aes_segmente/

Musik-Domänen-Regel: alle vier Quellen sind Musik (kein Speech).

Ausgabe (konsumierbar von `models/utmosv2/train.py` via data_config):
`data/utmos_musik_finetune/data_config.json` + je Quelle eine
`mos_list.csv` (utt_id, mos) — deterministisch (§G5 (GEBOTE.md)), KEINE Audio-Kopien
(die Segment-Ordner werden direkt referenziert).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))  # für `from scripts.erstelle_odaq_jnd_bt_paare import …`
AUSGANG = REPO_ROOT / "data" / "utmos_musik_finetune"


def _musiceval() -> pd.DataFrame:
    import glob

    import pyarrow.parquet as pq

    rows: list[dict] = []
    for pfad in sorted(glob.glob(str(REPO_ROOT / "data" / "mushra_musiceval" / "data" / "*.parquet"))):
        t = pq.read_table(pfad)
        audios = t.column("audio").to_pylist()
        mos = t.column("overall quality").to_pylist()
        ids = [f"musiceval_{i:06d}" for i in range(len(rows), len(rows) + len(audios))]
        rows.extend(
            {"utt_id": uid, "mos": float(m)}
            for uid, m in zip(ids, mos)
            if Path(REPO_ROOT / "data" / "musiceval_segmente" / f"{uid}.wav").is_file()
        )
    return pd.DataFrame(rows)


def _odaq() -> pd.DataFrame:
    # Scores direkt aus den ODAQ-MUSHRA-XMLs (gleiche Quelle wie das
    # Manifest — das Manifest speichert keine mos-Felder).
    from scripts.erstelle_odaq_jnd_bt_paare import _ist_musik, _lade_scores

    seg = REPO_ROOT / "data" / "odaq_segmente"
    rows: list[dict] = []
    scores = _lade_scores()
    for (trial, file), werte in sorted(scores.items()):
        if not _ist_musik(trial):
            continue
        stem = f"odaq_{trial}__{file}".replace(".wav", "")
        if (seg / f"{stem}.wav").is_file():
            rows.append({"utt_id": stem, "mos": float(np.mean(werte)) / 20.0})  # MUSHRA 0–100 → 1–5
    return pd.DataFrame(rows)


def _songeval() -> pd.DataFrame:
    meta = REPO_ROOT / "data" / "mushra_songeval" / "metadata.jsonl"
    rows: list[dict] = []
    if meta.is_file():
        for i, zeile in enumerate(meta.read_text(encoding="utf-8").splitlines()):
            if not zeile.strip():
                continue
            d = json.loads(zeile)
            ann = d.get("annotation") or []
            werte = [
                float(a["Clarity"]) + float(a["Naturalness"]) for a in ann if "Clarity" in a and "Naturalness" in a
            ]
            if werte and Path(REPO_ROOT / "data" / "songeval_segmente" / f"songeval_{i:06d}.wav").is_file():
                rows.append({"utt_id": f"songeval_{i:06d}", "mos": float(np.mean(werte)) / 2.0})
    return pd.DataFrame(rows)


def _aes() -> pd.DataFrame:
    man = REPO_ROOT / "docs" / "reports" / "current" / "2026-12-10_aes_natural_jnd_bt_paare.json"
    rows: list[dict] = []
    if man.is_file():
        m = json.loads(man.read_text(encoding="utf-8"))
        scores: dict[str, list[float]] = {}
        for p in m["pairs"]:
            for seite in ("a", "b"):
                name = Path(p[seite]).stem
                mos = p.get("mos_a") if seite == "a" else p.get("mos_b")
                if mos is not None:
                    scores.setdefault(name, []).append(mos)
        rows = [
            {"utt_id": n, "mos": float(np.mean(v)) / 2.0}  # 1–10 → 1–5
            for n, v in sorted(scores.items())
        ]
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--max-je-quelle", type=int, default=4000, help="Kappung je Quelle (Determinismus)")
    args = ap.parse_args(argv)

    quellen = {
        "musiceval": (_musiceval, REPO_ROOT / "data" / "musiceval_segmente"),
        "odaq": (_odaq, REPO_ROOT / "data" / "odaq_segmente"),
        "songeval": (_songeval, REPO_ROOT / "data" / "songeval_segmente"),
        "aes": (_aes, REPO_ROOT / "data" / "aes_segmente"),
    }
    AUSGANG.mkdir(parents=True, exist_ok=True)
    data_entries: list[dict] = []
    gesamt = 0
    for name, (baue, verzeichnis) in quellen.items():
        try:
            df = baue()
        except Exception as exc:
            print(f"QUELLE {name} UEBERSPRUNGEN: {exc}", flush=True)
            continue
        if df.empty:
            print(f"QUELLE {name}: 0 Eintraege — übersprungen", flush=True)
            continue
        df = df.sort_values("utt_id").head(args.max_je_quelle)
        csv_pfad = AUSGANG / f"mos_list_{name}.csv"
        df.to_csv(csv_pfad, index=False)
        data_entries.append(
            {
                "name": f"aurik_{name}",
                "dir": str(verzeichnis),
                "mos_list": str(csv_pfad),
                "n": int(len(df)),
                "mos_skala_hinweis": (
                    "MUSHRA 0-100 → /20"
                    if name == "odaq"
                    else "Production_Quality 1-10 → /2"
                    if name == "aes"
                    else "1-5"
                ),
            }
        )
        gesamt += len(df)
        print(f"QUELLE {name}: {len(df)} Einträge", flush=True)

    if not data_entries:
        print("FATAL: keine Finetune-Quellen verfügbar.", file=sys.stderr)
        return 2

    config = {
        "schema": "aurik.utmos_finetune_data/1",
        "zweck": "D-K4-4 Musik-MOS-Finetune UTMOSv2 auf echten menschlichen Musik-Ratings",
        "generiert": date.today().isoformat(),
        "n_gesamt": gesamt,
        "data": data_entries,
    }
    (AUSGANG / "data_config.json").write_text(json.dumps(config, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"data_config.json: {gesamt} Einträge gesamt → {AUSGANG}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
