#!/usr/bin/env python3
"""D-K4-10-Beschaffung: RIR-Korpus mit exaktem GT-RT60 (synthetisch, pyroomacoustics).

Der RT60-Trainer (train_job_c3_rt60) verweigerte bisher jeden Flag-Flip:
Datenlage = 1 RIR-Simulation (statistisch nicht belastbar). Dieser Generator
liefert einen KORPUS aus 50 Räumen (Ziel-T60 logarithmisch 0,2–1,5 s) mit
exakt berechenbarem Ground-Truth-RT60 (Sabine: RT60 = 0.1611·V/(S·α) aus den
Raum-/Absorptions-Parametern — bei synthetischen RIRs per Definition exakt).

Deterministisch (§G5 (copilot-instructions.md), Seed 42): gleiche
Raum-Parameter ⇒ bit-identische RIRs. Ausgabe `data/rir_korpus/`:
WAV float32 (48 kHz) + `manifest.jsonl` ({datei, t60_gt, dims_m, alpha}).

Ehrlich gebucht: synthetischer Korpus (nicht Echt-RIR); echte RIR-Messungen
(OpenAIR CC-BY-SA) bleiben der nächste Beschaffungsschritt — OpenAIR-Login/
ZIP-Download wird separat nachgezogen (D-K4-15).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyroomacoustics as pra
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUSGANG = REPO_ROOT / "data" / "rir_korpus"


def _sabine_alpha(vol: float, surface: float, t60: float) -> float:
    """Alpha, das per Sabine-Formel exakt das Ziel-T60 ergibt."""
    alpha = 0.1611 * vol / (surface * t60)
    return float(min(max(alpha, 0.02), 0.95))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raeume", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sr", type=int, default=48000)
    ap.add_argument("--ausgang", type=Path, default=DEFAULT_AUSGANG)
    args = ap.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    args.ausgang.mkdir(parents=True, exist_ok=True)
    manifest = []

    for i in range(args.raeume):
        # Raum-Parameter: deterministisch, Ziel-T60 logarithmisch 0,2–1,5 s.
        dims = (
            float(rng.uniform(3.0, 10.0)),
            float(rng.uniform(3.0, 8.0)),
            float(rng.uniform(2.4, 4.0)),
        )
        t60_ziel = float(10 ** rng.uniform(np.log10(0.2), np.log10(1.5)))
        vol = dims[0] * dims[1] * dims[2]
        surface = 2.0 * (dims[0] * dims[1] + dims[0] * dims[2] + dims[1] * dims[2])
        alpha = _sabine_alpha(vol, surface, t60_ziel)

        room = pra.ShoeBox(dims, fs=args.sr, materials=pra.Material(energy_absorption=alpha), max_order=12)
        src = np.random.default_rng(args.seed + i).standard_normal(args.sr // 2) * 0.3
        room.add_source([dims[0] * 0.3, dims[1] * 0.4, dims[2] * 0.5], signal=src)
        room.add_microphone([dims[0] * 0.7, dims[1] * 0.6, dims[2] * 0.5])
        room.compute_rir()
        rir = np.asarray(room.rir[0][0], dtype=np.float32)
        # Normieren + auf 2 s kürzen (RT60-Messfenster reicht, Hallfahnen <= 1,5 s).
        rir = rir[: args.sr * 2]
        peak = float(np.max(np.abs(rir))) + 1e-12
        rir = (rir / peak * 0.9).astype(np.float32)

        name = f"rir_sim_{i + 1:04d}_w{dims[0]:.1f}_l{dims[1]:.1f}_h{dims[2]:.1f}_rt60_{t60_ziel:.2f}.wav"
        sf.write(args.ausgang / name, rir, args.sr, subtype="PCM_16")
        manifest.append(
            {
                "datei": name,
                "t60_gt": round(t60_ziel, 4),
                "dims_m": [round(d, 2) for d in dims],
                "alpha": round(alpha, 4),
                "synthetisch": True,
                "generator": "pyroomacoustics-sabine",
            }
        )

    with open(args.ausgang / "manifest.jsonl", "w", encoding="utf-8") as fh:
        for m in manifest:
            fh.write(json.dumps(m, ensure_ascii=False) + "\n")
    print(f"RIR_KORPUS_DONE: {len(manifest)} Räume nach {args.ausgang}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
