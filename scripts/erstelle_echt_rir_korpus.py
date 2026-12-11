#!/usr/bin/env python3
"""§0b / D-K4-10: Echt-RIR-Korpus aus MIT IR Survey + OpenAIR-Auswahl.

Echte Raumimpulsantworten (kein synthetischer Ersatz) — Beschaffungsweg
2026-12-10 (Betreiber-Quelle `github.com/Graphi07/room-impulse-responses`):
- MIT IR Survey (McDermott Lab): 271 mono RIRs, 32 kHz,
  `data/rir_quellen/mit_ir_survey/Audio/h*.wav`
- OpenAIR über den York-Spiegel (webfiles.york.ac.uk — openairlib.net ist
  SSL-blockiert): 8 Räume (B-Format, 48 kHz) unter
  `data/rir_quellen/openair_echt/<raum>/` (entpackte ZIPs)

Referenz-T60 = T30-Schroeder-Rückwärtsintegration (ISO-3382-2-ähnlich),
deterministisch gemessen — ehrlich dokumentiert: das ist die anerkannte
Messmethode für echte Räume, kein Hersteller-GT. Filter: T30 ∈ [0,05; 2,5] s
UND 35-dB-Abfall erreicht (sonst Messung unzuverlässig → verwerfen).

Ausgabe (DFN-Namenskonvention „echt“, vom Trainer parse-bar):
`data/rir_korpus_echt/rir_sim_echt_<idx>_rt60_<t30>.wav` (48 kHz mono,
deterministisch resampled) + `manifest.jsonl`.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
MIT_DIR = REPO_ROOT / "data" / "rir_quellen" / "mit_ir_survey" / "Audio"
OPENAIR_DIR = REPO_ROOT / "data" / "rir_quellen" / "openair_echt"
AUSGANG = REPO_ROOT / "data" / "rir_korpus_echt"
T60_MIN, T60_MAX = 0.05, 2.5
ZIEL_SR = 48000


def _t30_schroeder(x: np.ndarray, sr: int) -> float | None:
    """T30 nach Schroeder-Rückwärtsintegration (deterministisch)."""
    h = x.astype(np.float64) ** 2
    sch = np.cumsum(h[::-1])[::-1]
    sch_db = 10.0 * np.log10(sch + 1e-12)
    p = sch_db - sch_db[0]
    i5 = np.where(p <= -5.0)[0]
    i35 = np.where(p <= -35.0)[0]
    if len(i5) == 0 or len(i35) == 0:
        return None  # 35-dB-Abfall nicht erreicht ⇒ Messung unzuverlässig
    return 60.0 / 30.0 * (i35[0] - i5[0]) / sr


def _resample48(x: np.ndarray, sr: int) -> np.ndarray:
    from scipy.signal import resample_poly

    if sr == ZIEL_SR:
        return x
    gcd = np.gcd(sr, ZIEL_SR)
    return resample_poly(x, ZIEL_SR // gcd, sr // gcd).astype(np.float32)


def _normalisiere(x: np.ndarray) -> np.ndarray:
    peak = float(np.max(np.abs(x))) or 1.0
    return (x / peak).astype(np.float32)


def _sammle_quellen() -> list[tuple[Path, str, str, str]]:
    """(pfad, quelle, raum, lizenz) — deterministisch sortiert."""
    quellen: list[tuple[Path, str, str, str]] = []
    for pfad in sorted(glob.glob(str(MIT_DIR / "h*.wav"))):
        raum = Path(pfad).stem.split("_", 1)[1] if "_" in Path(pfad).stem else "unbekannt"
        quellen.append((Path(pfad), "MIT-IR-Survey", raum, "research-use (McDermott Lab)"))
    # OpenAIR: ZIPs entpacken (falls noch nicht) und B-Format-WAVs einsammeln.
    for zip_pfad in sorted(OPENAIR_DIR.glob("*.zip")):
        raum = zip_pfad.stem
        ziel = OPENAIR_DIR / raum
        if not ziel.is_dir():
            with zipfile.ZipFile(zip_pfad) as z:
                z.extractall(ziel)
        wavs = sorted(ziel.rglob("*.wav"))
        # B-Format: je Messposition die 4 Kanäle; W-Kanal (0. Ordnung) = Kanal 0.
        # Positionen gruppieren: Namen enden typisch auf _w.wav/_x.wav/_y.wav/_z.wav
        w_kanal = [w for w in wavs if w.name.lower().endswith(("_w.wav", "-w.wav"))]
        if not w_kanal:
            w_kanal = [w for w in wavs if "b-format" in str(w.parent).lower() or "b_format" in str(w.parent).lower()]
        for w in w_kanal[:4]:  # je Raum max 4 Positionen (Vielfalt ohne Übergewicht)
            quellen.append((w, "OpenAIR", raum, "CC-BY-SA"))
    return quellen


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--max-echt", type=int, default=400, help="Maximale Anzahl echter RIRs im Korpus")
    args = ap.parse_args(argv)

    quellen = _sammle_quellen()
    print(f"Quellen: {len(quellen)}", flush=True)

    AUSGANG.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []
    idx = 0
    verworfen = 0
    for pfad, quelle, raum, lizenz in quellen:
        if idx >= args.max_echt:
            break
        try:
            x, sr = sf.read(str(pfad), dtype="float32")
        except Exception as exc:
            print(f"VERWORFEN: Lesefehler {pfad.name}: {exc}", flush=True)
            verworfen += 1
            continue
        if x.ndim > 1:
            x = x[:, 0]  # B-Format: W-Kanal
        x = _resample48(x, sr)
        t30 = _t30_schroeder(x, ZIEL_SR)
        if t30 is None or not (T60_MIN <= t30 <= T60_MAX):
            print(f"VERWORFEN: {pfad.name} T30={t30}", flush=True)
            verworfen += 1
            continue
        datei = AUSGANG / f"rir_sim_echt_{idx:04d}_rt60_{t30:.3f}.wav"
        sf.write(datei, _normalisiere(x), ZIEL_SR, subtype="PCM_16")
        manifest.append(
            {
                "datei": datei.name,
                "quelle": quelle,
                "raum": raum,
                "t30_schroeder": round(t30, 4),
                "lizenz": lizenz,
                "urspruenglich": str(pfad.relative_to(REPO_ROOT)),
            }
        )
        idx += 1

    (AUSGANG / "manifest.jsonl").write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in manifest) + "\n", encoding="utf-8"
    )
    print(f"Echt-RIR-Korpus: {idx} Dateien, {verworfen} verworfen → {AUSGANG}", flush=True)
    return 0 if idx > 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
