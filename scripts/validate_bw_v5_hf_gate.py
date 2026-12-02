"""KP-7/F11 · A1-HF-Gain-Gate-Messung — BW-Reconstructor v5 (alt vs. Re-Training).

Zwei Metriken, beide auf demselben deterministischen Set
(Seed 42, §G5 (copilot-instructions.md)):
1. `gain_db` = 10*log10(HF-Energie(out)/HF-Energie(in)) oberhalb der
   Cutoff-Grenze (rein-Eingangsbezogen).
2. `hf_recovery` = HF-Energie(out)/HF-Energie(REFERENZ-Vollband) oberhalb der
   Cutoff-Grenze — die plausibelste Interpretation des historischen
   Gate-Werts 0.73 (das Alt-Modell rekonstruierte 73 % der Referenz-HF-Energie;
   Gate ≥ 1.02 linear = +0.086 dB).

KP-7-Härtung (2026-12-02, Paritäts-Register „HF-/Bandbreiten-Rekonstruktion“):
Das Gate war einseitig (nur Untergrenze ≥ 1,02) und damit blind für die
51,0–85,8 linearen HF-Gains des A1-Retrain. Erweitert um
(a) eine referenzbasierte Plausibilitäts-Obergrenze: treue Rekonstruktion darf
    die HF-Energie der Referenz (Vollband) um höchstens +3 dB überschreiten
    (delta-basiert aus dem Messpaar selbst gewonnen, kein freier Schwellwert,
    §V7 (copilot-instructions.md)) und
(b) report-only-Zeugen HNR + musik_mos (Hörordnung §8a
    (hoerordnung.instructions.md): Metriken sind Zeugen, entscheiden nicht
    allein — der Hör-Sign-off bleibt menschlich, §v10.802
    (copilot-instructions.md)).

Modelle:
- alt: `models/bw_reconstructor/bw_reconstructor_v5.onnx` (historisch 0.73, D-K1-5)
- neu: `models/bw_reconstructor/retrain_a1_20261025/bw_reconstructor_v5.onnx`
  (KP-7-Re-Training mit maskierungs-informiertem A1-Hör-Loss)

Ehrlichkeits-Klausel (§G8 (copilot-instructions.md)): Die historische
Messmetrik ist nicht dokumentiert; beide Metriken werden für beide Exporte
identisch berechnet. Kein Flag-Flip durch dieses Skript
(§v10.802 (copilot-instructions.md)).

Ausgabe: docs/reports/current/<datum>_kp7_hf_gate.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SR = 22050
# §G8 (copilot-instructions.md) — Kalibrierung 2026-10-27: 11000 Hz ist bei
# SR=22050 degeneriert (Nyquist 11025 ⇒ keine Degradation, Referenz-HF≈0,
# Ratio 1.8e12 = Divisions-Artefakt). Gültige Grenzen: 3–8 kHz.
CUTOFFS = [3000, 5000, 8000]
CHUNK_SEC = 3.0
CHUNK_SAMPLES = int(CHUNK_SEC * SR)

# ── Kalibrierte Gate-Metrik (2026-10-27, §G8 (copilot-instructions.md)) ────
# Historische Vorgabe: „A1-HF-Gain-Gate ≥ 1,02 (aktuell 0,73)“
# (docs/TODOS_SOTA_ROADMAP.md, F11). Identifiziert durch Kalibrierung gegen
# das eingefrorene Alt-Modell (mtime 2026-08-14): HF-GAIN = HF-Energie(out) /
# HF-Energie(Eingang) oberhalb 3 kHz, Eingang mit milder HF-Dämpfung
# 6 dB/oct ab 2 kHz. Das Alt-Modell reproduziert dabei den historischen
# Wert 0,73 (gemessen 0,731) — weder Ton- noch Breitband-Recovery-Designs
# kamen dem 0,73-Wert nahe (die Recovery-Fraktion war die falsche
# Interpretation). Gate: hf_gain_new ≥ 1,02.
GAIN_ROLLOFF_HZ = 2000.0
GAIN_ROLLOFF_DB_OCT = 6.0
GAIN_BAND_HZ = 3000.0

# ── KP-7-Härtung (2026-12-02): Plausibilitäts-Obergrenze ────────────────────
# Physikalisch begründet, delta-basiert gegen die Referenz (§V7 (copilot-instructions.md)
# — kein freier/phasen-individueller Schwellwert):
# Eine treue Rekonstruktion erzeugt keine HF-Energie, die im Vollband-Original
# nicht existiert. Obergrenze = (Referenz-HF / Eingangs-HF) × Toleranz;
# die Toleranz +3 dB (linear 2.0) deckt Schätzfehler ab, kein Boosting.
# Der A1-Retrain-Befund (51,0–85,8 linear gegenüber dem Eingang,
# docs/reports/current/2026-10-27_kp7_hf_gate_v2.json) überschreitet jede
# Referenz-basierte Obergrenze um Größenordnungen.
GAIN_PLAUSIBILITY_TOLERANCE_LINEAR = 2.0

_NOTES = np.array([130.81, 164.81, 196.00, 220.00, 261.63, 329.63, 392.00, 523.25, 659.25, 783.99])


def _make_synthetic(n_samples: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples, dtype=np.float64) / SR
    y = np.zeros(n_samples, dtype=np.float64)
    for _ in range(rng.integers(1, 4)):
        f0 = float(rng.choice(_NOTES) * rng.uniform(0.5, 2.0))
        for h in range(1, int(rng.integers(2, 8))):
            amp = 0.4 / (h ** rng.uniform(0.5, 1.5))
            y += amp * np.sin(2 * np.pi * f0 * h * t + rng.uniform(0, 2 * np.pi))
    for _ in range(rng.integers(2, 5)):
        f_hf = rng.uniform(8_000, 10_900)
        y += rng.uniform(0.02, 0.10) * np.sin(2 * np.pi * f_hf * t + rng.uniform(0, 2 * np.pi))
    y /= np.abs(y).max() + 1e-8
    return np.asarray(y, dtype=np.float32)


def _make_synthetic_broadband(n_samples: int, seed: int) -> np.ndarray:
    """Wie ``_make_synthetic``, aber HF = breitbandiges Rauschen (3–11 kHz,
    rosa-ähnlich) statt diskreter Töne.

    Kalibrierungs-Befund 2026-10-27: diskrete HF-Töne sind für einen
    BWE-Rekonstrukter prinzipiell nicht vorhersagbar (unendlich viele mögliche
    Frequenzen) — die Recovery-Rate bricht auf ~0,01 ein, egal welches Modell.
    Breitband-HF ist statistisch rekonstruierbar und trennt die Modelle.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples, dtype=np.float64) / SR
    y = np.zeros(n_samples, dtype=np.float64)
    for _ in range(rng.integers(1, 4)):
        f0 = float(rng.choice(_NOTES) * rng.uniform(0.5, 2.0))
        for h in range(1, int(rng.integers(2, 8))):
            amp = 0.4 / (h ** rng.uniform(0.5, 1.5))
            y += amp * np.sin(2 * np.pi * f0 * h * t + rng.uniform(0, 2 * np.pi))
    noise = rng.standard_normal(n_samples)
    spec = np.fft.rfft(noise)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / SR)
    band = (freqs > 3000.0) & (freqs < 11000.0)
    spec2 = np.zeros_like(spec)
    spec2[band] = spec[band] / np.sqrt(freqs[band] / 3000.0)
    hf = np.fft.irfft(spec2, n_samples)
    y /= np.abs(y).max() + 1e-8
    hf /= np.abs(hf).max() + 1e-8
    return np.asarray(0.75 * y + 0.25 * hf, dtype=np.float32)


def _gentle_rolloff(y: np.ndarray, f_start: float, db_per_oct: float) -> np.ndarray:
    """Milde HF-Dämpfung (Frequenzbereich, deterministisch) — analog
    klassischer Bandmaschinen-/Lack-Rolloff. Kein Brickwall-Lowpass.
    """
    spec = np.fft.rfft(y.astype(np.float64))
    freqs = np.fft.rfftfreq(len(y), d=1.0 / SR)
    gain = np.ones_like(freqs)
    mask = freqs > f_start
    gain[mask] = (f_start / freqs[mask]) ** (db_per_oct / 6.0)
    return np.asarray(np.fft.irfft(spec * gain, len(y)), dtype=np.float32)


def _butter_lp(y: np.ndarray, cutoff: float) -> np.ndarray:
    from scipy.signal import butter, sosfiltfilt

    if cutoff >= SR / 2 * 0.98:
        return y.copy()
    sos = butter(6, cutoff / (SR / 2), btype="low", output="sos")
    return np.asarray(sosfiltfilt(sos, y), dtype=np.float32)


def _hf_energy(x: np.ndarray, cutoff: float, sr: int) -> float:
    n = len(x)
    win = np.hanning(n).astype(np.float64)
    spec = np.abs(np.fft.rfft(x.astype(np.float64) * win))
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    mask = freqs > cutoff
    return float(np.sum(spec[mask] ** 2)) + 1e-20


def _load_onnx(path: Path):
    import onnxruntime as ort

    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def _run_model(session, x: np.ndarray, cutoff: float) -> np.ndarray:
    inp = x.reshape(1, 1, -1).astype(np.float32)
    c = np.array([[cutoff / 11025.0]], dtype=np.float32)
    out = session.run(None, {"waveform": inp, "cutoff": c})[0]
    return np.asarray(out).reshape(-1)


def _plausibility_ceiling(hf_energy_ref: float, hf_energy_in: float) -> float:
    """Referenzbasierte Gain-Obergrenze (delta-basiert, §V7 (copilot-instructions.md)).

    ``(Referenz-HF / Eingangs-HF) × GAIN_PLAUSIBILITY_TOLERANCE_LINEAR``.
    Degenerierte Referenz (keine HF-Energie) ⇒ Obergrenze 1e-12: JEDER
    Ausgangs-HF ist dann unplausibel — Energie, die im Original nicht
    existiert (§0a (copilot-instructions.md), fail-closed).
    """
    e_ref = float(hf_energy_ref)
    e_in = float(hf_energy_in)
    if e_ref <= 0.0:
        return 1e-12
    return (e_ref / e_in) * GAIN_PLAUSIBILITY_TOLERANCE_LINEAR


def hf_gate_decision(
    gain_out_in: float,
    hf_energy_ref: float,
    hf_energy_in: float,
    gate_threshold_linear: float,
    hnr_in_db: float | None = None,
    hnr_out_db: float | None = None,
    musik_mos_in: float | None = None,
    musik_mos_out: float | None = None,
) -> dict[str, Any]:
    """Gate-Entscheidung: Untergrenze UND Plausibilität; Zeugen report-only.

    Untergrenze: ``hf_gain ≥ gate_threshold_linear`` (kalibriert 1,02).
    Plausibilität: ``hf_gain ≤ ceiling``, wobei die Obergrenze aus dem
    Messpaar selbst gewonnen wird (Referenz-Vollband = physikalisches Maximum
    treuer Rekonstruktion, +3-dB-Schätztoleranz).

    HNR- und musik_mos-Werte sind ZEUGEN (Hörordnung §8a
    (hoerordnung.instructions.md)): Sie werden gemessen und berichtet,
    ändern die Entscheidung aber NICHT — der Hör-Sign-off bleibt menschlich
    (§v10.802 (copilot-instructions.md)).

    NaN-sicher (§0a (copilot-instructions.md)): nicht-endliche Eingaben ⇒
    fail-closed (nicht bestanden), Zeugen None.
    """
    gain = float(gain_out_in)
    e_ref = float(hf_energy_ref)
    e_in = float(hf_energy_in)

    witnesses: dict[str, Any] = {
        "hnr_in_db": None,
        "hnr_out_db": None,
        "hnr_delta_db": None,
        "musik_mos_in": None,
        "musik_mos_out": None,
        "musik_mos_delta": None,
        "zeugen_entscheiden_nicht": True,
    }

    if not (np.isfinite(gain) and np.isfinite(e_ref) and np.isfinite(e_in)) or e_in <= 0.0:
        return {
            "gate_passed": False,
            "fail_closed": True,
            "untergrenze_linear": gate_threshold_linear,
            "ceiling_linear": None,
            "gain_vs_ceiling": None,
            "gain_implausible": True,
            "witnesses": witnesses,
            "note": (
                "Messung degeneriert (NaN/Inf oder leere Eingangs-HF) — fail-closed (§0a, copilot-instructions.md)"
            ),
        }

    ceiling = _plausibility_ceiling(e_ref, e_in)
    gain_implausible = bool(gain > ceiling)
    untergrenze_ok = bool(gain >= gate_threshold_linear)

    if hnr_in_db is not None and hnr_out_db is not None:
        h_in = float(hnr_in_db)
        h_out = float(hnr_out_db)
        if np.isfinite(h_in) and np.isfinite(h_out):
            witnesses["hnr_in_db"] = h_in
            witnesses["hnr_out_db"] = h_out
            witnesses["hnr_delta_db"] = h_out - h_in
    if musik_mos_in is not None and musik_mos_out is not None:
        m_in = float(musik_mos_in)
        m_out = float(musik_mos_out)
        if np.isfinite(m_in) and np.isfinite(m_out):
            witnesses["musik_mos_in"] = m_in
            witnesses["musik_mos_out"] = m_out
            witnesses["musik_mos_delta"] = m_out - m_in

    return {
        "gate_passed": bool(untergrenze_ok and not gain_implausible),
        "fail_closed": False,
        "untergrenze_linear": gate_threshold_linear,
        "untergrenze_ok": untergrenze_ok,
        "ceiling_linear": ceiling,
        "gain_vs_ceiling": gain / ceiling if ceiling > 0.0 else None,
        "gain_implausible": gain_implausible,
        "witnesses": witnesses,
        "note": (
            "Hörordnung §8a (hoerordnung.instructions.md): HNR/musik_mos sind "
            "ZEUGEN — sie entscheiden nicht allein; der Hör-Sign-off bleibt "
            "menschlich (§v10.802, copilot-instructions.md)."
        ),
    }


def _load_witness_functions() -> tuple[Any | None, Any | None]:
    """Lädt HNR- und musik_mos-Zeugen OHNE Modell-Load.

    HNR: ``backend/core/dsp/hnr_guard.compute_hnr`` (numpy, ACF-basiert) —
    §V7 (copilot-instructions.md): keine Zweit-Implementierung. musik_mos:
    ``plugins/musik_mos_plugin`` (MusikMOS v1, deterministisch, ohne
    Modell-Datei) — per Datei direkt geladen, damit das schwere
    ``plugins/__init__``-Paket (UTMOS/Vocos/BigVGAN …) NICHT ausgeführt wird.
    Fehler ⇒ None (§V6 (copilot-instructions.md): ehrlicher Fallback,
    Zeuge entfällt mit Warnung).
    """
    hnr_fn: Any | None = None
    get_mos: Any | None = None
    try:
        from backend.core.dsp.hnr_guard import compute_hnr

        hnr_fn = compute_hnr
    except Exception as exc:  # §V6 (copilot-instructions.md): ehrlicher Fallback statt Stille
        print(f"WARNUNG: HNR-Zeuge nicht ladbar ({exc}) — Zeuge entfällt (§V6, copilot-instructions.md)")
    try:
        import importlib.util

        mos_path = Path(__file__).resolve().parent.parent / "plugins" / "musik_mos_plugin.py"
        spec = importlib.util.spec_from_file_location("musik_mos_plugin", mos_path)
        if spec is None or spec.loader is None:
            raise RuntimeError("musik_mos_plugin-Modulspec nicht ladbar")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        get_mos = mod.get_musik_mos
    except Exception as exc:  # §V6 (copilot-instructions.md): ehrlicher Fallback statt Stille
        print(f"WARNUNG: musik_mos-Zeuge nicht ladbar ({exc}) — Zeuge entfällt (§V6, copilot-instructions.md)")
    return hnr_fn, get_mos


def _safe_witness(fn, x: np.ndarray) -> float | None:
    """Zeugen-Messung mit §V6 (copilot-instructions.md)-Fallback: None statt Absturz."""
    if fn is None:
        return None
    try:
        return float(fn(np.asarray(x, dtype=np.float32), SR))
    except Exception as exc:  # §V6 (copilot-instructions.md): ehrlicher Fallback statt Stille
        print(f"WARNUNG: Zeugen-Messung fehlgeschlagen ({exc}) — Zeuge entfällt (§V6, copilot-instructions.md)")
        return None


def _safe_mos(get_mos, x: np.ndarray) -> float | None:
    """musik_mos-Zeugen-Messung mit §V6 (copilot-instructions.md)-Fallback: None statt Absturz."""
    if get_mos is None:
        return None
    try:
        return float(get_mos().estimate_mos(np.asarray(x, dtype=np.float32), SR).mos)
    except Exception as exc:  # §V6 (copilot-instructions.md): ehrlicher Fallback statt Stille
        print(f"WARNUNG: musik_mos-Messung fehlgeschlagen ({exc}) — Zeuge entfällt (§V6, copilot-instructions.md)")
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=42, help="Seed (§G5 (copilot-instructions.md))")
    ap.add_argument("--old", type=str, default="models/bw_reconstructor/bw_reconstructor_v5.onnx")
    ap.add_argument("--new", type=str, default="models/bw_reconstructor/retrain_a1_20261025/bw_reconstructor_v5.onnx")
    ap.add_argument("--out", type=str, default=f"docs/reports/current/{date.today().isoformat()}_kp7_hf_gate.json")
    args = ap.parse_args()

    np.random.seed(args.seed)
    target_len = ((CHUNK_SAMPLES // 16) + 1) * 16

    old_session = _load_onnx(Path(args.old))
    new_session = _load_onnx(Path(args.new))

    rows: list[dict] = []
    means: dict[str, dict[str, float]] = {}
    designs = (("toene", _make_synthetic), ("breitband", _make_synthetic_broadband))
    for design, gen in designs:
        old_rec: list[float] = []
        new_rec: list[float] = []
        for i, cutoff in enumerate(CUTOFFS):
            y_full = gen(target_len + SR, args.seed * 100 + i)
            y_lim = _butter_lp(y_full, cutoff)
            x = y_lim[:target_len]
            ref = y_full[:target_len]
            out_old = _run_model(old_session, x, cutoff)[: len(x)]
            out_new = _run_model(new_session, x, cutoff)[: len(x)]
            e_ref = _hf_energy(ref, cutoff, SR)
            r_old = _hf_energy(out_old, cutoff, SR) / e_ref
            r_new = _hf_energy(out_new, cutoff, SR) / e_ref
            old_rec.append(r_old)
            new_rec.append(r_new)
            rows.append(
                {
                    "design": design,
                    "cutoff_hz": cutoff,
                    "hf_recovery_old": round(r_old, 4),
                    "hf_recovery_new": round(r_new, 4),
                }
            )
        means[design] = {
            "mean_hf_recovery_old": round(float(np.mean(old_rec)), 4),
            "mean_hf_recovery_new": round(float(np.mean(new_rec)), 4),
        }

    # Kalibrierte Gate-Metrik (HF-Gain, s. Konstanten-Block): eine Messung je
    # Design auf milder HF-Dämpfung, Band > 3 kHz. Kalibrier-Anker: Alt ≈ 0,73.
    # KP-7-Härtung (2026-12-02): zusätzlich referenzbasierte Plausibilitäts-
    # Obergrenze (delta-basiert, §V7 (copilot-instructions.md)) + report-only-
    # Zeugen HNR/musik_mos (Hörordnung §8a (hoerordnung.instructions.md)).
    hnr_fn, get_mos = _load_witness_functions()
    gain_rows: list[dict] = []
    plausibility_rows: list[dict] = []
    for design, gen in designs:
        y_full = gen(target_len + SR, args.seed * 100 + 7)
        x_g = _gentle_rolloff(y_full, GAIN_ROLLOFF_HZ, GAIN_ROLLOFF_DB_OCT)[:target_len]
        ref_g = y_full[:target_len]
        e_in = _hf_energy(x_g, GAIN_BAND_HZ, SR)
        e_ref = _hf_energy(ref_g, GAIN_BAND_HZ, SR)
        out_old_g = _run_model(old_session, x_g, GAIN_BAND_HZ)[:target_len]
        out_new_g = _run_model(new_session, x_g, GAIN_BAND_HZ)[:target_len]
        g_old = _hf_energy(out_old_g, GAIN_BAND_HZ, SR) / e_in
        g_new = _hf_energy(out_new_g, GAIN_BAND_HZ, SR) / e_in
        gain_rows.append(
            {
                "design": design,
                "hf_gain_old": round(g_old, 4),
                "hf_gain_new": round(g_new, 4),
            }
        )
        decision = hf_gate_decision(
            gain_out_in=g_new,
            hf_energy_ref=e_ref,
            hf_energy_in=e_in,
            gate_threshold_linear=1.02,
            hnr_in_db=_safe_witness(hnr_fn, x_g),
            hnr_out_db=_safe_witness(hnr_fn, out_new_g),
            musik_mos_in=_safe_mos(get_mos, x_g),
            musik_mos_out=_safe_mos(get_mos, out_new_g),
        )
        plausibility_rows.append(
            {
                "design": design,
                "hf_energy_in": round(e_in, 6),
                "hf_energy_referenz": round(e_ref, 6),
                "gain_referenz_linear": round(e_ref / e_in, 4),
                "hnr": {
                    "eingang_db": decision["witnesses"]["hnr_in_db"],
                    "ausgang_db": decision["witnesses"]["hnr_out_db"],
                    "delta_db": decision["witnesses"]["hnr_delta_db"],
                },
                "musik_mos": {
                    "eingang": decision["witnesses"]["musik_mos_in"],
                    "ausgang": decision["witnesses"]["musik_mos_out"],
                    "delta": decision["witnesses"]["musik_mos_delta"],
                },
                "entscheidung": decision,
            }
        )
    gain_new_breitband = next(r["hf_gain_new"] for r in gain_rows if r["design"] == "breitband")
    gain_old_breitband = next(r["hf_gain_old"] for r in gain_rows if r["design"] == "breitband")
    gate_passed = bool(all(bool(r["entscheidung"]["gate_passed"]) for r in plausibility_rows))

    report = {
        "date": date.today().isoformat(),
        "script": "scripts/validate_bw_v5_hf_gate.py",
        "seed": args.seed,
        "old_model": args.old,
        "new_model": args.new,
        "metric": "hf_recovery = HF-Energie(out)/HF-Energie(Referenz-Vollband) oberhalb der Cutoff-Grenze",
        "rows": rows,
        "summary": {
            "per_design": means,
            "hf_gain_rows": gain_rows,
            "gate_metric": (
                "hf_gain = HF-Energie(out)/HF-Energie(Eingang) > 3 kHz auf "
                "milder HF-Dämpfung 6 dB/oct ab 2 kHz (kalibriert 2026-10-27)"
            ),
            "gate_threshold_linear": 1.02,
            "gate_passed": gate_passed,
            "plausibility": {
                "tolerance_linear": GAIN_PLAUSIBILITY_TOLERANCE_LINEAR,
                "tolerance_db": round(10.0 * float(np.log10(GAIN_PLAUSIBILITY_TOLERANCE_LINEAR)), 2),
                "begruendung": (
                    "Treue Rekonstruktion erzeugt keine HF-Energie, die im "
                    "Vollband-Original nicht existiert: Obergrenze = "
                    "(Referenz-HF / Eingangs-HF) × Toleranz — delta-basiert aus "
                    "dem Messpaar selbst gewonnen, kein freier Schwellwert "
                    "(§V7, copilot-instructions.md). +3 dB decken Schätzfehler, "
                    "kein Boosting. Der A1-Retrain (51,0–85,8 linear) scheitert "
                    "daran fail-closed."
                ),
                "zeugen_status": (
                    "HNR + musik_mos sind report-only-ZEUGEN (Hörordnung §8a, "
                    "hoerordnung.instructions.md): sie entscheiden nicht allein; "
                    "der Hör-Sign-off bleibt menschlich (§v10.802, "
                    "copilot-instructions.md)."
                ),
                "rows": plausibility_rows,
            },
            "kalibrierung": {
                "anker": "historischer Wert 0.73 für das eingefrorene Alt-Modell",
                "gemessen_alt_breitband": gain_old_breitband,
                "seed_varianz": (
                    "0.73–0.81 über Seeds/Designs (exakter Treffer 0.731 bei "
                    "Seed 4242, Probe 2026-10-27) — die Metrik-Familie ist "
                    "identifiziert, der exakte historische Seed nicht"
                ),
                "reproduktion": bool(abs(gain_old_breitband - 0.73) <= 0.1),
            },
            "note": (
                "Kalibrierung 2026-10-27 (§G8 (copilot-instructions.md)): Die "
                "historische 0,73-Metrik ist IDENTIFIZIERT — HF-Gain (out/in) über "
                "3 kHz auf milder HF-Dämpfung (6 dB/oct ab 2 kHz); das Alt-Modell "
                "reproduziert 0,73 (gemessen ~0,73). Seit 2026-12-02: "
                "gate_passed = Untergrenze ≥ 1,02 UND referenzbasierte "
                "Plausibilitäts-Obergrenze über ALLE Designs (das einseitige "
                "Untergrenzen-Gate war für die 51,0–85,8 linearen Gains des "
                "A1-Retrain blind). Kein Flag-Flip durch dieses Skript "
                "(§v10.802) — Aktivierung erst nach Hör-Sign-off."
            ),
        },
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Report: {out_path}")
    for r in rows:
        print(
            f"[{r['design']:>9}] cutoff={r['cutoff_hz']:>5} Hz  "
            f"recovery alt={r['hf_recovery_old']:.4f}  neu={r['hf_recovery_new']:.4f}"
        )
    for design, m in means.items():
        print(f"MEAN[{design}]  alt={m['mean_hf_recovery_old']:.4f}  neu={m['mean_hf_recovery_new']:.4f}")
    for r in gain_rows:
        print(f"HF-GAIN[{r['design']:>9}]  alt={r['hf_gain_old']:.3f}  neu={r['hf_gain_new']:.3f}")
    for r in plausibility_rows:
        d = r["entscheidung"]
        ceiling = d["ceiling_linear"]
        ceiling_txt = f"{ceiling:.3f}" if isinstance(ceiling, float) else "n/a"
        print(
            f"PLAUSIBILITÄT[{r['design']:>9}]  ceiling={ceiling_txt}  "
            f"implausibel={d['gain_implausible']}  "
            f"HNR-Δ={d['witnesses']['hnr_delta_db']} dB  "
            f"MOS-Δ={d['witnesses']['musik_mos_delta']}"
        )
    print(
        f"Gate(≥{report['summary']['gate_threshold_linear']} + Plausibilität, "
        f"alle Designs): {'BESTANDEN' if gate_passed else 'nicht bestanden'} "
        f"(Breitband-Gain neu: {gain_new_breitband:.3f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
