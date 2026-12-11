#!/usr/bin/env python3
"""§0b / D-K4-11: AIME-Embedding-Nachzug — fehlende MuQ-MuLan-Embeddings ergänzen.

Der v1-Kill unterbrach die Embedding-Extraktion des AIME-Re-Trains: der
Befund 2026-12-10 trägt nur 4.126/7.788 Paare mit Embedding. Dieses Skript
zieht die fehlenden Embeddings durch DIESELBE Kette wie der Trainer
(`plugins.muq_plugin.extract_embedding`, key = `pfad.name:sha256`, Cache
`/tmp/aurik_pref_emb_cache.jsonl`) — deterministisch (§G5 (GEBOTE.md); Cache-Einträge
bleiben unangetastet, nur FEHLENDE keys werden ergänzt, streaming).

Danach: AIME-Re-Train erneut fahren (nutzt dann den vollen Cache).
GPU: ohne AURIK_FORCE_CPU (MuQ-MuLan ROCm-Kern, §III.9-verifiziert).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train_preference_orakel import (
    EMB_CACHE,
    _lade_emb_cache,
    _sha256,
)

_MANIFEST = REPO_ROOT / "docs" / "reports" / "current" / "2026-12-10_aime_bt_paare.json"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--limit", type=int, default=0, help="max. neue Embeddings (0 = alle)")
    args = ap.parse_args(argv)

    manifest = json.loads(_MANIFEST.read_text(encoding="utf-8"))
    pairs = manifest["pairs"]
    cache = _lade_emb_cache()
    vorher = len(cache)

    # Eindeutige Segment-Menge (viele Paare teilen sich Segmente).
    pfade: list[Path] = []
    gesehen: set[str] = set()
    for p in pairs:
        for seite in ("a", "b"):
            pfad = Path(p[seite])
            if pfad.name not in gesehen:
                gesehen.add(pfad.name)
                pfade.append(pfad)

    import soundfile as sf

    from plugins.muq_plugin import extract_embedding

    neu, fehler, uebersprungen_lim = 0, 0, 0
    with open(EMB_CACHE, "a", encoding="utf-8") as fh:
        for pfad in pfade:
            key = f"{pfad.name}:{_sha256(pfad)}"
            if key in cache:
                continue
            if args.limit and neu >= args.limit:
                uebersprungen_lim += 1
                continue
            try:
                y, sr = sf.read(str(pfad), always_2d=True)
                audio = np.ascontiguousarray(y.T.astype(np.float32))
                emb = extract_embedding(audio, sr)
            except Exception as exc:
                print(f"FEHLER {pfad.name}: {exc}", flush=True)
                fehler += 1
                continue
            if emb is None:
                print(f"FEHLER {pfad.name}: extract_embedding=None", flush=True)
                fehler += 1
                continue
            arr = np.asarray(emb, dtype=np.float32).reshape(-1)
            fh.write(json.dumps({"key": key, "emb": arr.tolist()}) + "\n")
            fh.flush()
            cache[key] = arr.tolist()
            neu += 1
            if neu % 200 == 0:
                print(f"neu={neu} fehler={fehler} cache={len(cache)}", flush=True)

    print(
        f"FERTIG: vorher={vorher} neu={neu} fehler={fehler} "
        f"limit_uebersprungen={uebersprungen_lim} cache_jetzt={len(cache)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
