#!/usr/bin/env python3
"""Cantus-§4-Hörproben-Erzeuger — D-K4-16 Schließplan (2), Mess-/Render-Werkzeug.

A/B-Definition laut `scripts/verify_cantus_gate.py`:
  A = Wiener-DSP-Fallback (heutiger Produktionspfad, `CantusPlugin()` ohne
      Modell ⇒ `dsp_fallback`, §V6 (copilot-instructions.md)),
  B = Cantus-v3-Kandidat (`CantusPlugin(model_path=…cantus_dit_v3_kandidat.onnx)`)
      auf demselben degradierten Eingang.
Konsumiert `data/cantus_real/*_degraded.wav` (60 Paare Vorrat, erzeugt von
`scripts/erstelle_cantus_real_paare.py`); deterministische Seed-42-Auswahl
(§G5 (copilot-instructions.md)).

Pegel: beide Seiten auf Ziel-RMS 0,15 + Peak-Deckel 0,95 (einheitliche
Formel, Hörordnung §7 — Muster Witness-Generator D-K3-151); A≠B wird
fail-closed geprüft (byte-identisch ⇒ Paar verworfen).

Gegenprobe-Kautel (D-K3-161(a)): die Gegenprobe MUSS außerhalb der
domain_adapt-Trainingsdomäne `data/cantus_real` liegen (z. B. degradierter
MUSDB18HQ-Test-Vocal außerhalb der 20 R5-Titel) — dieser Erzeuger baut NUR
die Haupt-Paare; der `cantus_gegenprobe`-Block gehört in `hoersitzung.py`
(Folgeschritt).

Schema `aurik.hoerproben_cantus/1`, JSONL-Manifest je Paar.
NICHT parallel zur DRT-12-Kampagne/Wohlklang-Sweep laufen lassen.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

logger = logging.getLogger(__name__)

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))  # plugins-Import braucht den Repo-Root (§G5-Determinismus, D-K4-16)
_KANDIDAT = _REPO / "models" / "cantus" / "cantus_dit_v3_kandidat.onnx"
_CANTUS_REAL = _REPO / "data" / "cantus_real"
_SR = 48000
_MATERIAL = "mp3_low"  # in _TARGET_MATERIALS des Plugins — öffnet das Material-Gate (wie verify_cantus_gate.py)
_RESTORABILITY = 10.0  # weit unter der 30er-Schwelle — der Schritt wird geplant (wie verify_cantus_gate.py)
_ZIEL_RMS = 0.15
_PEAK_DECKEL = 0.95
_SCHEMA = "aurik.hoerproben_cantus/1"


def _lade_mono(pfad: Path) -> tuple[np.ndarray, int]:
    _wf = wavfile.read(str(pfad))
    if not isinstance(_wf, tuple) or len(_wf) < 2:  # Bug 12: Index-basiert statt Unpacking (§V36)
        raise ValueError("wavfile.read() ohne (sr, data)-Tupel")
    sr = int(_wf[0])
    roh = _wf[1]
    mono = np.asarray(roh, dtype=np.float32)
    if np.issubdtype(np.asarray(roh).dtype, np.integer):
        mono = mono / 32768.0
    if mono.ndim == 2:
        mono = mono.mean(axis=1)
    return mono.astype(np.float32), int(sr)


def _auf_48k(mono: np.ndarray, sr_src: int) -> np.ndarray:
    if sr_src == _SR:
        return mono
    from scipy.signal import resample_poly

    return np.asarray(resample_poly(mono, _SR, sr_src), dtype=np.float32)


def _pegel_gematcht(x: np.ndarray) -> np.ndarray:
    rms = float(np.sqrt(np.mean(x**2) + 1e-12))
    if rms <= 1e-9:
        return x
    out = x * (_ZIEL_RMS / rms)
    peak = float(np.max(np.abs(out)))
    if peak > _PEAK_DECKEL:
        out = out * (_PEAK_DECKEL / peak)
    return out.astype(np.float32)


def _waehle_degradierte(anzahl: int, seed: int) -> list[Path]:
    alle = sorted(_CANTUS_REAL.glob("*_degraded.wav"))
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(alle), size=min(anzahl, len(alle)), replace=False)
    return [alle[int(i)] for i in sorted(idx)]


def _baue_paar(pfad: Path) -> dict | None:
    """A = Wiener-Basis, B = Cantus-v3 — beide pegel-gematcht; None bei A==B."""
    from plugins.cantus_plugin import CantusPlugin

    mono, sr = _lade_mono(pfad)
    x48 = _auf_48k(mono, sr)
    basis = CantusPlugin()
    try:
        a = np.asarray(basis.enhance(x48, _SR, _MATERIAL, restorability_score=_RESTORABILITY).audio, dtype=np.float32)
    finally:
        del basis
        gc.collect()
    kandidat = CantusPlugin(model_path=_KANDIDAT)
    try:
        b = np.asarray(
            kandidat.enhance(x48, _SR, _MATERIAL, restorability_score=_RESTORABILITY).audio, dtype=np.float32
        )
    finally:
        del kandidat
        gc.collect()
    if np.array_equal(a, b):
        logger.warning("Cantus-Hörpaar %s: A==B (byte-identisch) — Paar verworfen", pfad.name)
        return None
    return {
        "stamm": pfad.name.removesuffix("_degraded.wav"),
        "quelle": str(pfad),
        "a": _pegel_gematcht(a),
        "b": _pegel_gematcht(b),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paare", type=int, default=6, help="Zahl der Paare (n>=6 für §4)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--verzeichnis", default=str(_CANTUS_REAL))
    ap.add_argument("--ausgang", default=str(_REPO / "study_stimuli" / "hoerproben" / "cantus"))
    args = ap.parse_args(argv)

    if not _KANDIDAT.exists():
        print(f"FEHLER: Kandidat fehlt: {_KANDIDAT}")
        return 2
    auswahl = _waehle_degradierte(args.paare, args.seed)
    if len(auswahl) < args.paare:
        print(f"WARNUNG: nur {len(auswahl)} degradierte Quellen gefunden (Ziel {args.paare})")

    out = Path(args.ausgang)
    out.mkdir(parents=True, exist_ok=True)
    gebaut = 0
    for pfad in auswahl:
        paar = _baue_paar(pfad)
        if paar is None:
            continue
        ordner = out / paar["stamm"]
        ordner.mkdir(parents=True, exist_ok=True)
        wavfile.write(str(ordner / "probe01_a.wav"), _SR, np.asarray(paar["a"] * 32767.0, dtype=np.int16))
        wavfile.write(str(ordner / "probe01_b.wav"), _SR, np.asarray(paar["b"] * 32767.0, dtype=np.int16))
        with (ordner / "manifest.jsonl").open("w", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "schema": _SCHEMA,
                        "stamm": paar["stamm"],
                        "quelle": paar["quelle"],
                        "a_rolle": "wiener_basis",
                        "b_rolle": "cantus_v3",
                        "ziel_rms": _ZIEL_RMS,
                        "peak_deckel": _PEAK_DECKEL,
                        "a_rms": round(float(np.sqrt(np.mean(paar["a"] ** 2))), 4),
                        "b_rms": round(float(np.sqrt(np.mean(paar["b"] ** 2))), 4),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
        gebaut += 1
        print(f"[{gebaut}] {paar['stamm']}: A=wiener B=cantus_v3 (RMS a/b gematcht)", flush=True)

    print(f"CANTUS_HOERPAARE_DONE: {gebaut} Paare nach {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
