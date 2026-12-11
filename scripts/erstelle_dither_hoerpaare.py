#!/usr/bin/env python3
"""D-K3-134 §4-Vorarbeit: Dither-A/B-Hörpaare (Bestand vs. N4-Kern).

A = Bestandspfad `apply_powr_dither` (Gain 0,57 — der Produktions-
`quantize_to_int`-Kern, D-K3-132); B = N4-Kern `apply_powr_dither_feedback`
(Gain 1,00, erfüllt die N4-Messschwellen aus `dither_abnahme_messung.py`).

Material: MUSDB18HQ-Test-Mixtures, Auskling-Passagen (letzte 3 s je Titel),
auf −60 dBFS Ziel-RMS skaliert ⇒ echter Sub-LSB-Gehalt (Ausklänge/Hallfahnen
unter dem 16-bit-LSB), wo sich die Dither-Kerne hörbar unterscheiden.
(3 s statt 12 s: der Bestands-Kern braucht ~12,5 s CPU je Sekunde Audio —
Block-Schleife; das N4-Kriterium ist ein Amplituden-/ATH-Unterschied, kein
Langzeit-Phänomen, die Aussagekraft bleibt.)
Seed 42 (§G5 (copilot-instructions.md)), Content-Seed je Titel (sha256,
Muster `dither.py::_rng_for_audio`). Kein Flag, keine Pipeline, CPU-light.

Der Swap selbst bleibt §4 + Maintainer-Sign-off (D-K3-134): dieses Skript
erzeugt nur die Vorarbeit — n ≥ 6 blinde A/B, Never-worsen „Kandidat ≥
Bestand“, Vorzeichentest — über `hoersitzung.py` (Block `dither_powr`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
DEFAULT_VERZEICHNIS = REPO_ROOT / "data" / "musdb18hq" / "test"
DEFAULT_AUSGANG = REPO_ROOT / "study_stimuli" / "hoerproben" / "dither_powr"


def _content_seed(audio: np.ndarray) -> int:
    digest = hashlib.sha256(np.asarray(audio, dtype=np.float32).tobytes()).digest()
    return int.from_bytes(digest[:8], "little") % (2**31)


def _auskling_fenster(audio: np.ndarray, sr: int, sekunden: float = 3.0) -> np.ndarray:
    n = min(audio.shape[-1], int(sr * sekunden))
    return audio[..., -n:]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paare", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--verzeichnis", type=Path, default=DEFAULT_VERZEICHNIS)
    ap.add_argument("--ausgang", type=Path, default=DEFAULT_AUSGANG)
    args = ap.parse_args(argv)

    from backend.core.dsp.powr_dither import apply_powr_dither, apply_powr_dither_feedback

    titel = sorted(p.name for p in args.verzeichnis.iterdir() if (p / "mixture.wav").is_file())
    if len(titel) < args.paare:
        print(f"FEHLER: nur {len(titel)} Titel gefunden, {args.paare} verlangt")
        return 2
    rng = np.random.default_rng(args.seed)
    auswahl = sorted(rng.choice(titel, size=args.paare, replace=False))

    args.ausgang.mkdir(parents=True, exist_ok=True)
    schluessel: dict[str, str] = {}

    for slug in auswahl:
        pfad = args.verzeichnis / slug / "mixture.wav"
        audio, sr = sf.read(pfad, dtype="float32", always_2d=True)
        fenster = _auskling_fenster(audio.T, sr)  # (C, N)
        if sr != 48000:
            # MUSDB18HQ ist 44,1 kHz; die §III.8-Zusage gilt für 48 kHz.
            # Deterministisches Resampling (160/147) — BEIDE Seiten identisch,
            # der Dither-Kern bleibt der einzige Unterschied im A/B.
            from scipy.signal import resample_poly

            fenster = resample_poly(fenster, 48000, sr, axis=-1).astype(np.float32)
            sr = 48000
        # −60 dBFS Ziel-RMS ⇒ Sub-LSB-Gehalt; Peak-Deckel 0,9.
        rms = float(np.sqrt(np.mean(fenster.astype(np.float64) ** 2)) + 1e-12)
        scale = min(10 ** (-60.0 / 20.0) / rms, 0.9 / (float(np.max(np.abs(fenster))) + 1e-12))
        leise = (fenster * scale).astype(np.float32)
        leise = np.clip(leise, -1.0, 1.0)
        seed = _content_seed(leise)

        # Kern-Konvention ist (N, C) (samples-first, soundfile-Layout);
        # die Stereo-Invariante (C, N) gilt pipeline-intern.
        leise_nc = np.asarray(leise.T, dtype=np.float64)
        a = apply_powr_dither(leise_nc, sr, 16, seed=seed)
        b = apply_powr_dither_feedback(leise_nc, sr, 16, seed=seed)

        # Kerne liefern Float (noch nicht quantisiert) — wie `quantize_to_int`
        # RUNDEN statt trunkieren (§V5 (copilot-instructions.md)).
        def _q(z: np.ndarray) -> np.ndarray:
            return np.round(np.clip(np.asarray(z, dtype=np.float64), -1.0, 1.0) * 32767.0).astype(np.int16)

        a16 = _q(a)
        b16 = _q(b)
        if np.array_equal(a16, b16):
            print(f"WARNUNG {slug}: A == B — kein Dither-Unterschied (Paar übersprungen)")
            continue

        slug_safe = slug.replace(" ", "_")
        sf.write(args.ausgang / f"{slug_safe}_A.wav", a16, sr, subtype="PCM_16")
        sf.write(args.ausgang / f"{slug_safe}_B.wav", b16, sr, subtype="PCM_16")
        schluessel[slug_safe] = "A=bestand_powr"  # A = Bestandspfad, B = N4-Kern (deterministisch)

    (args.ausgang / "schluessel.json").write_text(
        json.dumps(schluessel, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"DITHER_HOERPAARE_DONE: {len(schluessel)} Paare nach {args.ausgang}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
