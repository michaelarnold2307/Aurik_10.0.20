"""SOTA-VOCAL-INPAINT S1: Baseline-Benchmark für Gesangslücken auf MUSDB18HQ.

Misst, wie gut kurze Lücken in echten Gesangsspuren heute geschlossen werden:

- **DSP-Messlatte**: phase_55 `_inpaint_gap_dsp` (harmonischer AR-Prior +
  Diffusion, 50 Schritte) — der DSP-Arm, nicht die Gesamtphase.
- **DiffWave Zero-Shot** (Sprach-Checkpoint, LJ-Speech): der HAUPTWEG-Kandidat
  für S2 (Vokal-Finetune) — hier ohne Finetune als Ausgangsbasis.
- **Stille-Baseline**: Lücke bleibt Null (Referenz für ΔSDR).

AudioLDM2-Zero-Shot entfällt: `plugins/audiolm2_plugin.py` ist im aktuellen
Checkout ein Dateisystem-Artefakt (listdir-Eintrag ohne stat) — dokumentiert
im Report.

Metrik je Lücke (300 ms, deterministisch platzierte, Seed 42):
SDR(fill, original) + ΔSDR vs. Stille-Baseline.

Report: docs/reports/current/<datum>_vocal_inpaint_baseline.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

_ROOT = Path(__file__).resolve().parent.parent
_MUSDB = _ROOT / "data" / "musdb18hq" / "test"
_REPORT_DIR = _ROOT / "docs" / "reports" / "current"
_TARGET_SR = 48000
_GAP_S = 0.300
_N_GAPS = 5


def masked_gap(clean: np.ndarray, start: int, end: int) -> np.ndarray:
    damaged = clean.copy()
    damaged[start:end] = 0.0
    return damaged


def report_sdr(value: float, digits: int | None = None) -> float | str | None:
    """Nicht gemessen (-inf) ist null, perfekter SDR (+inf) bleibt unterscheidbar."""
    if np.isneginf(value):
        return None
    if np.isposinf(value):
        return "+inf"
    if np.isnan(value):
        raise ValueError("Undefinierter SDR im Messbericht")
    return round(value, digits) if digits is not None else value


def _cascade_arm(
    fn,
    vocals: np.ndarray,
    p: int,
    gap_len: int,
    gap_ms: float,
    lo_ms: float = 0.0,
    hi_ms: float = 1e9,
) -> tuple[float, float]:
    """Q11-Arm: Kaskaden-Funktion je Lücke messen (nie blockierend)."""
    if not (lo_ms <= gap_ms <= hi_ms):
        return float("-inf"), 0.0
    try:
        t0 = time.perf_counter()
        fill = fn(masked_gap(vocals, p, p + gap_len), p, p + gap_len, _TARGET_SR)
        dt = time.perf_counter() - t0
        if fill is None or len(fill) < gap_len:
            return float("-inf"), dt
        return _sdr(fill[:gap_len], vocals[p : p + gap_len]), dt
    except Exception as _q11_exc:
        print(f"  Q11-Arm {getattr(fn, '__name__', '?')} nicht verfügbar: {_q11_exc}")
        return float("-inf"), 0.0


def _sdr(est: np.ndarray, ref: np.ndarray) -> float:
    err = est - ref
    den = float(np.sum(err**2))
    num = float(np.sum(ref**2))
    if den <= 1e-30:
        return float(np.inf) if num > 1e-30 else 0.0
    return float(10.0 * np.log10(num / den))


def _load_vocals(track_dir: Path, seconds: int, seed: int) -> np.ndarray:
    _wf = wavfile.read(str(track_dir / "vocals.wav"))
    if not isinstance(_wf, tuple) or len(_wf) < 2:  # Bug 12: Index-basiert statt Unpacking
        raise ValueError("wavfile.read() ohne (sr, data)-Tupel")
    sr = int(_wf[0])
    wav = np.asarray(_wf[1])
    if wav.dtype == np.int16:
        wav = wav.astype(np.float32) / 32768.0
    else:
        wav = wav.astype(np.float32)
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    if sr != _TARGET_SR:
        g = int(np.gcd(sr, _TARGET_SR))
        wav = resample_poly(wav, _TARGET_SR // g, sr // g).astype(np.float32)
    n = int(seconds * _TARGET_SR)
    rng = np.random.default_rng(seed)
    if len(wav) > n + _TARGET_SR:
        start = int(rng.integers(_TARGET_SR, len(wav) - n - _TARGET_SR))
        wav = wav[start : start + n]
    else:
        wav = wav[:n]
    peak = float(np.max(np.abs(wav))) if wav.size else 1.0
    result: np.ndarray = (wav / peak).astype(np.float32) if peak > 0 else wav
    return result


def _pick_gap_positions(vocals: np.ndarray, n_gaps: int, gap_len: int, seed: int) -> list[int]:
    """Deterministische Lückenpositionen in aktiven Gesangsregionen."""
    rng = np.random.default_rng(seed)
    frame = _TARGET_SR // 10  # 100-ms-Energie-Frames
    energy = np.array([float(np.mean(vocals[i : i + frame] ** 2)) for i in range(0, len(vocals) - frame, frame)])
    thr = float(np.median(energy[energy > 1e-9])) * 0.5 if np.any(energy > 1e-9) else 0.0
    active_frames = [i for i, e in enumerate(energy) if e > max(thr, 1e-7)]
    if not active_frames:
        return []
    chosen = rng.choice(active_frames, size=min(n_gaps, len(active_frames)), replace=False)
    positions = sorted(int(c * frame + frame // 2) for c in chosen)
    # Ränder: Lücke muss vollständig im Signal liegen
    return [p for p in positions if p + gap_len < len(vocals)]


def short_gap_probe(tracks: list[Path], seconds: int, seed: int, *, include_janssen: bool = False) -> dict:
    """Gepaarte Komponentenmessung, nicht die Detektion oder der Hörentscheid der Phase."""
    from backend.core.dsp.adaptive_ar_prediction_burg import (
        JANSSEN_CONTEXT,
        JANSSEN_ITERATIONS,
        JANSSEN_ORDER,
        ar_fill_gap,
        janssen_fill_gap,
    )
    from backend.core.phases.phase_55_diffusion_inpainting import (
        _AR_ORDER,
        _CONTEXT_FRAMES,
        _HOP,
        _adaptive_steps,
        _inpaint_gap_dsp,
    )
    from backend.core.version import AURIK_VERSION
    from plugins.flow_audio_sota import FlowAudioModel
    from scripts.beleg_identity import beleg_meta

    flow = FlowAudioModel()
    rows = []
    for track in tracks:
        clean = _load_vocals(track, seconds, seed)
        positions = _pick_gap_positions(clean, _N_GAPS, round(0.3 * _TARGET_SR), seed)
        if not positions:
            raise ValueError(f"{track.name}: keine vergleichbare aktive Gesangsstelle")
        start = positions[0]
        for ms in (8, 20, 50, 80, 150, 300):
            end = start + round(ms * _TARGET_SR / 1000)
            truth = clean[start:end]
            if not np.any(truth):
                raise ValueError(f"{track.name}: Referenzlücke {ms} ms enthält nur Stille")
            damaged = masked_gap(clean, start, end)
            linear = np.linspace(damaged[start - 1], damaged[end], len(truth) + 2)[1:-1]
            ar = ar_fill_gap(damaged, start, end, order=_AR_ORDER, ctx=_CONTEXT_FRAMES * _HOP)
            if not np.isfinite(ar).all() or not (
                np.array_equal(ar[:start], clean[:start]) and np.array_equal(ar[end:], clean[end:])
            ):
                raise ValueError(f"{track.name}, {ms} ms: AR-Rekonstruktion ungültig oder Kontrollregion verändert")
            dsp = _inpaint_gap_dsp(damaged, start, end)
            adaptive = _inpaint_gap_dsp(damaged, start, end, n_steps=_adaptive_steps(ms))
            out = flow.inpaint(damaged.copy(), start, end, _TARGET_SR)
            if out is None or out.shape != clean.shape or not np.isfinite(out).all():
                raise ValueError(f"{track.name}, {ms} ms: keine gültige FlowAudio-Rekonstruktion")
            janssen_row: dict[str, float | str | None] = {}
            if include_janssen:
                janssen_row = {"janssen_db": None, "burg_high_order_db": None, "janssen_seconds": None}
                if ms <= 80:
                    before = time.perf_counter()
                    joint = janssen_fill_gap(damaged, start, end)
                    elapsed = time.perf_counter() - before
                    high_order = ar_fill_gap(damaged, start, end, order=JANSSEN_ORDER, ctx=JANSSEN_CONTEXT)
                    for reconstructed in (joint, high_order):
                        if not np.isfinite(reconstructed).all() or not (
                            np.array_equal(reconstructed[:start], clean[:start])
                            and np.array_equal(reconstructed[end:], clean[end:])
                        ):
                            raise ValueError(f"{track.name}, {ms} ms: Hochordnungs-AR verletzt Kontrollregionen")
                    janssen_row = {
                        "janssen_db": report_sdr(_sdr(joint[start:end], truth)),
                        "burg_high_order_db": report_sdr(_sdr(high_order[start:end], truth)),
                        "janssen_seconds": elapsed,
                    }
            rows.append(
                {
                    "track": track.name,
                    "start_sample": start,
                    "ms": ms,
                    "linear_db": _sdr(linear, truth),
                    "burg_ar_db": _sdr(ar[start:end], truth),
                    "dsp_50_db": _sdr(dsp, truth),
                    "dsp_adaptive_db": _sdr(adaptive, truth),
                    "flow_audio_db": _sdr(out[start:end], truth),
                    "flow_control_max": max(
                        np.max(abs(out[:start] - clean[:start])).item(), np.max(abs(out[end:] - clean[end:])).item()
                    ),
                    **janssen_row,
                }
            )
    return {
        **beleg_meta(
            "aurik.short_gap_probe/3" if include_janssen else "aurik.short_gap_probe/2", version=AURIK_VERSION
        ),
        "burg_order": _AR_ORDER,
        "burg_context_samples_per_side": _CONTEXT_FRAMES * _HOP,
        "seed": seed,
        "sample_rate": _TARGET_SR,
        "seconds": seconds,
        "metric": "SDR in der verdeckten Lücke; Stille = 0 dB",
        **(
            {
                "janssen": {
                    "order": JANSSEN_ORDER,
                    "context_samples_per_side": JANSSEN_CONTEXT,
                    "max_iterations": JANSSEN_ITERATIONS,
                    "max_gap_ms": 80,
                    "production_enabled": False,
                }
            }
            if include_janssen
            else {}
        ),
        "rows": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", type=int, default=3)
    ap.add_argument("--seconds", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--short-gap-report", type=Path, help="8–300-ms-Komponentenvergleich statt 300-ms-S1; JSON-Ziel")
    ap.add_argument(
        "--janssen", action="store_true", help="Gap-wise Janssen und Burg gleicher Ordnung bis 80 ms messen"
    )
    args = ap.parse_args()
    if args.janssen and not args.short_gap_report:
        ap.error("--janssen erfordert --short-gap-report")

    sys.path.insert(0, str(_ROOT))
    tracks = sorted(p for p in _MUSDB.glob("*") if (p / "vocals.wav").is_file())
    if not 1 <= args.tracks <= len(tracks) or args.seconds < 1:
        ap.error("Angeforderte Zahl Gesangstitel nicht verfügbar oder ungültige Dauer")
    rng = np.random.default_rng(args.seed)
    chosen = sorted(tracks[i] for i in rng.choice(len(tracks), size=args.tracks, replace=False))
    if args.short_gap_report:
        report = short_gap_probe(chosen, args.seconds, args.seed, include_janssen=args.janssen)
        args.short_gap_report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"{len(report['rows'])} gepaarte Messungen: {args.short_gap_report}")
        return 0

    from backend.core.phases.phase_55_diffusion_inpainting import (
        _inpaint_gap_dsp,
        _try_consistency_model_inpainting,
        _try_cqtdiff_plus_plugin,
        _try_dac_token_inpainting,
        _try_gacela_plugin,
    )
    from plugins.diffwave_plugin import inpaint as diffwave_inpaint

    gap_len = int(_GAP_S * _TARGET_SR)
    results: dict = {"seed": args.seed, "gap_ms": _GAP_S * 1000.0, "tracks": [], "summary": {}}
    agg_dsp: list[float] = []
    agg_dw: list[float] = []

    for track in chosen:
        print(f"Track: {track.name}")
        vocals = _load_vocals(track, args.seconds, args.seed)
        positions = _pick_gap_positions(vocals, _N_GAPS, gap_len, args.seed)
        if not positions:
            print(f"S1: keine aktive Gesangslücke in {track.name}; Messung unvollständig.", file=sys.stderr)
            return 2
        row: dict = {"track": track.name, "gaps": []}
        for p in positions:
            orig = vocals[p : p + gap_len]

            # DSP-Messlatte (aktiver Pipeline-Pfad)
            dsp_audio = masked_gap(vocals, p, p + gap_len)
            t0 = time.perf_counter()
            dsp_fill = _inpaint_gap_dsp(dsp_audio, p, p + gap_len, _TARGET_SR)
            dsp_dt = time.perf_counter() - t0
            dsp_sdr = _sdr(dsp_fill, orig)

            # DiffWave Zero-Shot
            t0 = time.perf_counter()
            dw_out = diffwave_inpaint(masked_gap(vocals, p, p + gap_len), p, p + gap_len, _TARGET_SR, n_steps=50)
            dw_dt = time.perf_counter() - t0
            if dw_out is None or len(dw_out) != len(vocals):
                dw_sdr = float("-inf")
            else:
                dw_sdr = _sdr(dw_out[p : p + gap_len], orig)

            # Stille-Baseline
            sil_sdr = _sdr(np.zeros_like(orig), orig)

            # Q11 (2026-09-14): bestehende phase_55-Kaskade je Lücke — der
            # billigste Beweis, ob ein Vokal-Finetune überhaupt nötig ist.
            cqtd_sdr, cqtd_dt = _cascade_arm(_try_cqtdiff_plus_plugin, vocals, p, gap_len, _GAP_S * 1000.0, lo_ms=50.0)
            cons_sdr, cons_dt = _cascade_arm(_try_consistency_model_inpainting, vocals, p, gap_len, _GAP_S * 1000.0)
            dac_sdr, dac_dt = _cascade_arm(_try_dac_token_inpainting, vocals, p, gap_len, _GAP_S * 1000.0, lo_ms=50.0)
            gac_sdr, gac_dt = _cascade_arm(
                _try_gacela_plugin, vocals, p, gap_len, _GAP_S * 1000.0, lo_ms=375.0, hi_ms=1500.0
            )

            row["gaps"].append(
                {
                    "pos_s": round(p / _TARGET_SR, 2),
                    "sdr_dsp_db": report_sdr(dsp_sdr, 2),
                    "sdr_diffwave_db": report_sdr(dw_sdr, 2),
                    "sdr_silence_db": round(sil_sdr, 2),
                    "sdr_cqtdiff_db": report_sdr(cqtd_sdr, 2),
                    "sdr_consistency_db": report_sdr(cons_sdr, 2),
                    "sdr_dac_db": report_sdr(dac_sdr, 2),
                    "sdr_gacela_db": report_sdr(gac_sdr, 2),
                    "delta_dsp_db": report_sdr(dsp_sdr - sil_sdr, 2),
                    "delta_diffwave_db": report_sdr(dw_sdr - sil_sdr, 2),
                    "dsp_s": round(dsp_dt, 2),
                    "diffwave_s": round(dw_dt, 2),
                }
            )
            agg_dsp.append(dsp_sdr - sil_sdr)
            agg_dw.append(dw_sdr - sil_sdr)
            print(
                f"  gap@{p / _TARGET_SR:6.2f}s: DSP SDR={dsp_sdr:+6.2f} (Δ{dsp_sdr - sil_sdr:+.1f} vs Stille)  "
                f"DiffWave SDR={dw_sdr:+6.2f} (Δ{dw_sdr - sil_sdr:+.1f})"
            )
        results["tracks"].append(row)

    dw_complete = all(v != float("-inf") for v in agg_dw)
    results["summary"] = {
        "audio_ldm2_zero_shot": "entfällt — plugins/audiolm2_plugin.py ist ein Dateisystem-Artefakt (listdir ohne stat)",
        "dsp_mean_delta_vs_silence_db": report_sdr(float(np.mean(agg_dsp))),
        "dsp_min_delta_vs_silence_db": report_sdr(min(agg_dsp)),
        "dsp_better_than_silence_always": bool(all(v > 0 for v in agg_dsp)),
        "n_gaps": len(agg_dsp),
        "n_diffwave": sum(v != float("-inf") for v in agg_dw),
        "diffwave_mean_delta_vs_silence_db": report_sdr(float(np.mean(agg_dw))) if dw_complete else None,
        "diffwave_min_delta_vs_silence_db": report_sdr(min(agg_dw)) if dw_complete else None,
        "diffwave_better_than_silence_always": all(v > 0 for v in agg_dw) if dw_complete else None,
        "diffwave_minus_dsp_mean_db": float(np.mean([w - d for w, d in zip(agg_dw, agg_dsp)]))
        if np.isfinite(agg_dw).all() and np.isfinite(agg_dsp).all()
        else None,
    }
    _REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out = _REPORT_DIR / f"{date.today().isoformat()}_vocal_inpaint_baseline.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"\nReport: {out}")
    print(json.dumps(results["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
