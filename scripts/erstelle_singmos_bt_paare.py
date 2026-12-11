#!/usr/bin/env python3
"""D-K4-11/D-K4-4: SingMOS-Pro-Labels → Bradley-Terry-Paarvergleiche.

Die SingMOS-Pro-metadata.json trägt je Äußerung mehrere menschliche
judge_scores (1–5). Paare entstehen aus ZWEI SYSTEMEN derselben Äußerung
(raw_wav_id): Gewinner = höherer mittlerer judge_score, aber nur bei
JND-Differenz (|Δ| ≥ 0,5) — unter der Schwelle liegende Paare werden
verworfen (D-K4-11-Design: keine Rausch-Labels). Anti-Entartung wie beim
balancierten §4-Satz: Seiten-Balance 35–65 % (deterministisch abwechselnd,
Seed 42, §G5 (copilot-instructions.md)); a_rolle/b_rolle als Metadatum.

Ausgabe: `docs/reports/current/2026-12-09_singmos_bt_paare.jsonl`
(schema aurik.pref_paare_singmos/1). Konsum: MuQ-Embedding-Batch +
`scripts/train_preference_orakel.py` (Guards: Mehrheit + musik_mos + Brier).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
METADATA = REPO_ROOT / "data" / "mushra_singmos_pro" / "metadata.json"
OUT = REPO_ROOT / "docs" / "reports" / "current" / "2026-12-09_singmos_bt_paare.jsonl"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jnd", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ausgang", type=Path, default=OUT)
    args = ap.parse_args(argv)

    zeilen = json.loads(METADATA.read_text(encoding="utf-8"))
    by_song: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for z in zeilen:
        scores = [s for s in (z.get("judge_score") or []) if isinstance(s, (int, float))]
        if not scores:
            continue
        by_song[z["raw_wav_id"]][z["system"]].extend(scores)

    paare: list[dict] = []
    for song, systeme in sorted(by_song.items()):
        sys_names = sorted(systeme)
        for i in range(len(sys_names)):
            for j in range(i + 1, len(sys_names)):
                a, b = sys_names[i], sys_names[j]
                ma = sum(systeme[a]) / len(systeme[a])
                mb = sum(systeme[b]) / len(systeme[b])
                if abs(ma - mb) < args.jnd:
                    continue
                winner, loser = (a, b) if ma > mb else (b, a)
                paare.append(
                    {
                        "klasse": "singmos_systeme",
                        "raw_wav_id": song,
                        "a": winner,
                        "b": loser,
                        "a_rolle": "gewinner",
                        "b_rolle": "verlierer",
                        "delta": round(abs(ma - mb), 3),
                        "wav_rel": f"wav/{song}.wav" if song else "",
                    }
                )

    # Deterministische Seiten-Balancierung (D-K4-11-Muster): a = Gewinner
    # abwechselnd unter a/b verteilen, Anti-Entartungs-Guard 35–65 %.
    n = len(paare)
    for idx, p in enumerate(paare):
        if idx % 2 == 1:
            p["a"], p["b"] = p["b"], p["a"]
            p["a_rolle"], p["b_rolle"] = p["b_rolle"], p["a_rolle"]
    winner_unter_a = sum(1 for p in paare if p["a_rolle"] == "gewinner")
    anteil = winner_unter_a / n if n else 0.0
    if not (0.35 <= anteil <= 0.65):
        print(f"FEHLER: Seiten-Balance {anteil:.2%} außerhalb 35–65 % — Abbruch (D-K4-11)")
        return 1

    args.ausgang.parent.mkdir(parents=True, exist_ok=True)
    with open(args.ausgang, "w", encoding="utf-8") as fh:
        for p in paare:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"SINGMOS_BT_DONE: {n} Paare (JND ≥ {args.jnd}, Balance {anteil:.1%}) nach {args.ausgang}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
