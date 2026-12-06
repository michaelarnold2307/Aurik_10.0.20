#!/usr/bin/env python3
"""THD-/Verzerrungs-Analyse des Quellmaterials — D-K3-141 Schritt 1.

Hintergrund (Hörer-Feedback 2026-12-05, D-K3-141): Das Quellmaterial ist
stark übersteuert/verzerrt; die digitale Clipping-Hypothese wurde bereits
widerlegt (204 Dateien, 0 Clipping-Samples, normale Pegel). Dieses Skript
quantifiziert die Verzerrung im Material selbst:

  * Harmonik-Profil (H2–H5 relativ zu H1) über
    `backend/core/dsp/tube_harmonic_fingerprint.detect_tube_harmonic_fingerprint`
    — Signatur "clip" = ungerade Harmonische dominant = Verzerrung.
  * HNR (dB) über `backend/core/dsp/hnr_guard.compute_hnr`.
  * Crest-Faktor (True-Peak 4×-Oversampling), Kurtosis, Skewness,
    Spektral-Flatness, HF-Anteil > 15 kHz, Zero-Crossing-Rate,
    Flat-Top-Läufe (analoge/digitale Vollaussteuerung).

Vergleichsgruppen: Clean-Referenz (cantus_pairs), Schadens-Proben
(schadens_proben/*.wav) und deren restaurierte Versionen.

Deterministisch (§G5 (copilot-instructions.md)): keine Zufallszahlen,
keine Zeitabhängigkeit in Entscheidungslogik. Ausgabe:
docs/reports/current/2026-12-05_thd_quellmaterial_analyse.json
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import stats
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.core.dsp.hnr_guard import compute_hnr
from backend.core.dsp.tube_harmonic_fingerprint import (
    detect_tube_harmonic_fingerprint,
)

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
CLEAN_REF = REPO_ROOT / "data/cantus_pairs/train/Alexander Ross - Goodbye Bolero__clean.wav"
SCHADEN_DIR = REPO_ROOT / "data/schadens_proben"
OUT_JSON = REPO_ROOT / "docs/reports/current/2026-12-05_thd_quellmaterial_analyse.json"

SEGMENT_S = 30.0
SEGMENT_FRACTIONS = (0.25, 0.50, 0.75)
HF_CUTOFF_HZ = 15000.0
CLIP_THRESHOLD = 0.999


def _true_peak_db(x: np.ndarray, sr: int) -> float:
    """True-Peak über 4×-Polyphasen-Oversampling, in dBFS (0 dBFS = 1.0)."""
    if x.size == 0:
        return -np.inf
    x4 = resample_poly(x.astype(np.float64), 4, 1)
    peak = float(np.abs(x4).max())
    if peak <= 0.0:
        return -np.inf
    return 20.0 * np.log10(peak)


def _spectral_flatness_db(x: np.ndarray, sr: int, frame: int = 2048, hop: int = 1024) -> float:
    """Median der Spektral-Flatness in dB über Fenster (0 = tonal, negativ = flach)."""
    vals: list[float] = []
    for i in range(0, len(x) - frame, hop):
        w = x[i : i + frame] * np.hanning(frame)
        psd = np.abs(np.fft.rfft(w)) ** 2 + 1e-12
        geo = np.exp(np.mean(np.log(psd)))
        vals.append(10.0 * np.log10(geo / np.mean(psd)))
    if not vals:
        return 0.0
    return float(np.median(vals))


def _hf_ratio(x: np.ndarray, sr: int, frame: int = 4096, hop: int = 2048) -> float:
    """Medianer Energieanteil oberhalb HF_CUTOFF_HZ."""
    bins = np.fft.rfftfreq(frame, 1.0 / sr)
    cutoff_idx = int(np.searchsorted(bins, HF_CUTOFF_HZ))
    ratios: list[float] = []
    for i in range(0, len(x) - frame, hop):
        w = x[i : i + frame] * np.hanning(frame)
        psd = np.abs(np.fft.rfft(w)) ** 2
        total = float(psd.sum())
        if total <= 0.0:
            continue
        ratios.append(float(psd[cutoff_idx:].sum() / total))
    if not ratios:
        return 0.0
    return float(np.median(ratios))


def _flat_top_stats(x: np.ndarray) -> tuple[int, int]:
    """(Anzahl Samples >= CLIP_THRESHOLD, längster zusammenhängender Lauf)."""
    mask = np.abs(x) >= CLIP_THRESHOLD
    count = int(mask.sum())
    if count == 0:
        return 0, 0
    runs = np.diff(np.where(np.concatenate(([mask[0]], mask[:-1] != mask[1:], [True])))[0])[::2]
    return count, int(runs.max()) if runs.size else 0


def _aktive_segment_start(mono: np.ndarray, sr: int, frac: float) -> int | None:
    """Start-Sample eines 30-s-Segments, zentriert auf einem AKTIVEN Frame.

    Fixe Positionsbruchteile treffen bei null-gepaddeten/lückigen Dateien
    ins Leere (Befund 2026-12-05: Clean-Referenz hat bei 50 %/75 % 30 s
    digitale Stille). Stattdessen: 100-ms-RMS-Hüllkurve, aktive Frames
    >= -40 dBFS; Segmentzentrum = aktiver Frame am Quantil `frac` der
    sortierten aktiven Frames. Deterministisch. None, wenn keine aktive
    Region existiert.
    """
    hop = int(0.1 * sr)
    n = len(mono)
    if n < hop:
        return None
    frames = n // hop
    mono_cut = mono[: frames * hop].reshape(frames, hop)
    rms = np.sqrt(np.mean(mono_cut**2, axis=1))
    rms_db = 20.0 * np.log10(rms + 1e-12)
    aktiv = np.where(rms_db >= -40.0)[0]
    if aktiv.size == 0:
        return None
    quantil_frame = int(aktiv[int(round((aktiv.size - 1) * frac))])
    seg_len = int(SEGMENT_S * sr)
    center = quantil_frame * hop + hop // 2
    start = center - seg_len // 2
    return int(max(0, min(start, n - seg_len)))


def _analyse_file(path: Path, sr_target: int = 48000, segment_starts: list[int] | None = None) -> dict | None:
    """Metriken einer Datei.

    segment_starts: optionale feste Start-Samples (Paar-Messung: beide Dateien
    eines Schaden→Restauriert-Paares an DENSELBEN Positionen, §G5-
    Vergleichbarkeit). None = aktivitätsbasierte Quantilwahl.
    """
    try:
        y, sr = sf.read(str(path), always_2d=True)
    except Exception as exc:
        logger.warning("Lesefehler %s: %s", path.name, exc)
        return None
    if y.size == 0:
        return None
    if sr != sr_target:
        # Nur 44.1k->48k-konforme Dateien liegen hier vor; anderes => Resample
        y = resample_poly(y, sr_target, sr)
        sr = sr_target
    mono = np.mean(y, axis=1).astype(np.float64)
    n = len(mono)
    seg_len = int(SEGMENT_S * sr)

    hnr_list: list[float] = []
    kurt_list: list[float] = []
    skew_list: list[float] = []
    zc_list: list[float] = []
    sf_list: list[float] = []
    hf_list: list[float] = []
    h2_list: list[float] = []
    h3_list: list[float] = []
    h4_list: list[float] = []
    h5_list: list[float] = []
    conf_list: list[float] = []
    voiced_total = 0
    f0_list: list[float] = []
    sig_types: list[str] = []
    clip_flags: list[bool] = []

    for frac in SEGMENT_FRACTIONS:
        if segment_starts is not None:
            start = int(segment_starts[len(hnr_list)]) if len(hnr_list) < len(segment_starts) else None
            if start is None:
                break
            start = max(0, min(start, n - seg_len))
        else:
            start = _aktive_segment_start(mono, sr, frac)
        if start is None:
            # Keine aktive Region (Datei = Stille/Padding) — Null-Metriken
            hnr_list.append(0.0)
            kurt_list.append(float("nan"))
            skew_list.append(float("nan"))
            zc_list.append(0.0)
            sf_list.append(0.0)
            hf_list.append(0.0)
            h2_list.append(0.0)
            h3_list.append(0.0)
            h4_list.append(0.0)
            h5_list.append(0.0)
            conf_list.append(0.0)
            sig_types.append("stille")
            clip_flags.append(False)
            f0_list.append(0.0)
            continue
        seg = mono[start : start + seg_len]
        seg32 = seg.astype(np.float32)

        hnr_list.append(compute_hnr(seg32, sr))
        kurt_list.append(float(stats.kurtosis(seg)))
        skew_list.append(float(stats.skew(seg)))
        zc_list.append(float(np.mean(np.abs(np.diff(np.signbit(seg))))))
        sf_list.append(_spectral_flatness_db(seg, sr))
        hf_list.append(_hf_ratio(seg, sr))

        prof = detect_tube_harmonic_fingerprint(seg32, sr, material_type="unknown")
        h2_list.append(prof.h2_ratio)
        h3_list.append(prof.h3_ratio)
        h4_list.append(prof.h4_ratio)
        h5_list.append(prof.h5_ratio)
        conf_list.append(prof.confidence)
        voiced_total += int(prof.voiced_frames_analyzed)
        f0_list.append(prof.f0_estimate_hz)
        sig_types.append(prof.signature_type)
        clip_flags.append(bool(prof.is_clip_distortion))

    ft_count, ft_run = _flat_top_stats(mono)
    peak_db = 20.0 * np.log10(float(np.abs(mono).max())) if np.abs(mono).max() > 0 else -np.inf
    rms_db = 20.0 * np.log10(float(np.sqrt(np.mean(mono**2))) + 1e-12)

    from collections import Counter

    return {
        "datei": path.name,
        "sr": int(sr),
        "dauer_s": round(n / sr, 2),
        "segment_starts": [int(s) for s in segment_starts] if segment_starts else [],
        "peak_dbfs": round(peak_db, 2),
        "true_peak_dbfs": round(_true_peak_db(mono, sr), 2),
        "rms_dbfs": round(rms_db, 2),
        "crest_db": round(_true_peak_db(mono, sr) - rms_db, 2),
        "flat_top_samples": ft_count,
        "flat_top_max_run": ft_run,
        "kurtosis_median": round(float(np.nanmedian(kurt_list)), 3),
        "skew_median": round(float(np.nanmedian(skew_list)), 3),
        "hnr_db_median": round(float(np.nanmedian(hnr_list)), 2),
        "hnr_db_min": round(float(np.min(hnr_list)), 2),
        "spectral_flatness_db_median": round(float(np.median(sf_list)), 2),
        "hf_ratio_median": round(float(np.median(hf_list)), 4),
        "zc_rate_median": round(float(np.median(zc_list)), 4),
        "h2_ratio_median": round(float(np.median(h2_list)), 3),
        "h3_ratio_median": round(float(np.median(h3_list)), 3),
        "h4_ratio_median": round(float(np.median(h4_list)), 3),
        "h5_ratio_median": round(float(np.median(h5_list)), 3),
        "signature_typ": Counter(sig_types).most_common(1)[0][0],
        "clip_signatur_segmente": int(sum(clip_flags)),
        "clip_signatur_anteil": round(float(np.mean(clip_flags)), 3),
        "confidence_median": round(float(np.median(conf_list)), 3),
        "voiced_frames_gesamt": voiced_total,
        "f0_hz_median": round(float(np.median(f0_list)), 1),
    }


def _gruppen() -> list[dict]:
    gruppen: list[dict] = [{"gruppe": "clean_referenz", "pfad": str(CLEAN_REF)}]
    if SCHADEN_DIR.is_dir():
        bases = sorted(p for p in SCHADEN_DIR.glob("*.wav") if "_restauriert" not in p.name)
        rests = sorted(p for p in SCHADEN_DIR.glob("*_restauriert.wav"))
        for p in bases:
            gruppen.append({"gruppe": "schaden", "pfad": str(p)})
        for p in rests:
            gruppen.append({"gruppe": "restauriert", "pfad": str(p)})
    return gruppen


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    gruppen = _gruppen()
    ergebnisse: list[dict] = []
    fehler: list[str] = []
    for g in gruppen:
        res = _analyse_file(Path(g["pfad"]))
        if res is None:
            fehler.append(g["pfad"])
            continue
        res["gruppe"] = g["gruppe"]
        ergebnisse.append(res)
        logger.info("%-12s %s", g["gruppe"], res["datei"])

    # --- Interpretation: Clean vs. Schaden vs. restauriert -----------------
    def _agg(feld: str, gruppe: str) -> float:
        werte = [r[feld] for r in ergebnisse if r["gruppe"] == gruppe]
        if not werte:
            return float("nan")
        return float(np.median(werte))

    interpretation = {
        "clean_hnr_db": round(_agg("hnr_db_median", "clean_referenz"), 2),
        "schaden_hnr_db": round(_agg("hnr_db_median", "schaden"), 2),
        "restauriert_hnr_db": round(_agg("hnr_db_median", "restauriert"), 2),
        "schaden_clip_signatur_anteil": round(_agg("clip_signatur_anteil", "schaden"), 3),
        "restauriert_clip_signatur_anteil": round(_agg("clip_signatur_anteil", "restauriert"), 3),
        "restauriert_h3_median": round(_agg("h3_ratio_median", "restauriert"), 3),
        "schaden_h3_median": round(_agg("h3_ratio_median", "schaden"), 3),
    }

    out = {
        "schema": "aurik.thd_analyse/1",
        "datum": "2026-12-05",
        "zweck": "D-K3-141 Schritt 1: THD-/Verzerrungs-Quantifizierung des Quellmaterials",
        "methode": (
            "3x30s-Segmente (25/50/75%) je Datei; HNR (hnr_guard.compute_hnr), "
            "Harmonik-Profil H2–H5 (tube_harmonic_fingerprint), True-Peak 4x, "
            "Kurtosis/Skewness/Spektral-Flatness/HF-Ratio/ZCR; deterministisch."
        ),
        "gruppen": {
            "clean_referenz": str(CLEAN_REF),
            "schaden": str(SCHADEN_DIR / "*.wav (ohne _restauriert)"),
            "restauriert": str(SCHADEN_DIR / "*_restauriert.wav"),
        },
        "ergebnisse": ergebnisse,
        "interpretation": interpretation,
        "fehler": fehler,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    logger.info("Ausgabe: %s (%d Dateien analysiert, %d Fehler)", OUT_JSON, len(ergebnisse), len(fehler))
    return 1 if fehler else 0


if __name__ == "__main__":
    sys.exit(main())
