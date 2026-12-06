"""Dither-Messung (report-only) — §V5 / §III.8 (copilot-instructions.md), D-K3-134.

Misst die im Repo vorhandenen Dither-Kerne bei 16 bit gegen TPDF und gegen nacktes Runden:

* Gesamtfehler (Ausgang − Eingang nach Rundung): RMS in dBFS sowie A-bewertet und ATH-gewichtet
  (Terhardt-Näherung der Ruhehörschwelle), jeweils relativ zu „TPDF + Rundung“.
* Kleinsignal-Gain eines 0,3-LSB-Sinus (1,0 = linear, nacktes Runden = 0): ob der Dither Sub-LSB-Anteile
  (Ausklänge, Hallfahnen) linearisiert.

Die Schwellen des Norm-Vorschlags N4 (Gain ≥ 0,9; ATH-gewichtet ≤ TPDF) werden hier NICHT erzwungen —
das Skript belegt nur die Zahlen (Beleg-Bericht `docs/reports/current/2026-12-04_sota_pfad_inventur_runde2.md`).

Nutzung:
  python scripts/dither_abnahme_messung.py            # Tabelle
  python scripts/dither_abnahme_messung.py --json     # Maschinen-Ausgabe
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
BIT_DEPTH = 16
LSB = 2.0 / 2**BIT_DEPTH
SMALL_SIGNAL_LSB = 0.3
# §G5 (copilot-instructions.md): feste Seeds, lokale Generatoren
_SIGNAL_SEED = 3
_TPDF_SEED = 5
_KERNEL_SEED = 7

Kernel = Callable[[np.ndarray, int], np.ndarray]


def _tpdf(x: np.ndarray, sample_rate: int) -> np.ndarray:
    rng = np.random.default_rng(_TPDF_SEED)
    noise = (rng.random(len(x)) + rng.random(len(x)) - 1.0) * LSB
    return x + noise.astype(np.float32)


def _kernels() -> dict[str, Kernel]:
    kernels: dict[str, Kernel] = {"TPDF (Referenz)": _tpdf, "nur Rundung (kein Dither)": lambda x, sr: x}
    try:
        from backend.core.dsp.powr_dither import apply_powr_dither

        def _powr(x: np.ndarray, sample_rate: int) -> np.ndarray:
            return np.asarray(apply_powr_dither(x, sample_rate, bit_depth=BIT_DEPTH, seed=_KERNEL_SEED))

        kernels["AudioExporter: powr_dither.apply_powr_dither"] = _powr
    except Exception as exc:
        logger.warning("§V6 (copilot-instructions.md) powr_dither nicht importierbar (%s) — Kern nicht gemessen", exc)
    try:
        from backend.exporter import apply_dither

        def _fir(x: np.ndarray, sample_rate: int) -> np.ndarray:
            return np.asarray(apply_dither(x, bit_depth=BIT_DEPTH, seed=_KERNEL_SEED))

        kernels["exporter.py: apply_dither (FIR)"] = _fir
    except Exception as exc:
        logger.warning(
            "§V6 (copilot-instructions.md) backend.exporter nicht importierbar (%s) — Kern nicht gemessen", exc
        )
    return kernels


def _quantize(y: np.ndarray) -> np.ndarray:
    """16 bit wie libsndfile (×32767, gerundet), zurück auf ±1.0."""
    return np.rint(np.clip(y.astype(np.float64) * 32767.0, -32768.0, 32767.0)) / 32767.0


def _ath_db_spl(freq_hz: np.ndarray) -> np.ndarray:
    """Ruhehörschwelle nach Terhardt (Näherung, dB SPL)."""
    f = np.maximum(freq_hz, 20.0) / 1000.0
    return np.asarray(3.64 * f**-0.8 - 6.5 * np.exp(-0.6 * (f - 3.3) ** 2) + 1e-3 * f**4)


def _a_weight_db(freq_hz: np.ndarray) -> np.ndarray:
    f2 = freq_hz**2
    ra = (12194.0**2 * f2**2) / ((f2 + 20.6**2) * np.sqrt((f2 + 107.7**2) * (f2 + 737.9**2)) * (f2 + 12194.0**2))
    return np.asarray(20.0 * np.log10(np.maximum(ra, 1e-12)) + 2.0)


def _weighted_level_db(error: np.ndarray, sample_rate: int, kind: str) -> float:
    window = np.hanning(len(error))
    spec = np.abs(np.fft.rfft(error * window)) ** 2
    freqs = np.fft.rfftfreq(len(error), 1.0 / sample_rate)
    sel = (freqs >= 20.0) & (freqs <= 20000.0)
    weight_db = -_ath_db_spl(freqs[sel]) if kind == "ath" else _a_weight_db(freqs[sel])
    return float(10.0 * np.log10(np.sum(spec[sel] * 10.0 ** (weight_db / 10.0)) / np.sum(window**2)))


def _music_surrogate(n: int, sample_rate: int) -> np.ndarray:
    """Leises Musik-Surrogat (≈ −50 dBFS), damit der Quantisierungsfehler sichtbar wird."""
    t = np.arange(n) / sample_rate
    rng = np.random.default_rng(_SIGNAL_SEED)
    sig = (
        0.003 * np.sin(2 * np.pi * 220 * t)
        + 0.002 * np.sin(2 * np.pi * 1760 * t + 1.0)
        + 0.0015 * np.sin(2 * np.pi * 5000 * t + 2.0)
        + 2e-5 * rng.standard_normal(n)
    )
    return sig.astype(np.float32)


def _small_signal_gain(kernel: Kernel, sample_rate: int, seconds: float) -> float:
    n = np.arange(int(sample_rate * max(seconds, 1.0)))
    ref = np.sin(2 * np.pi * 1000.0 * n / sample_rate)
    sig = (SMALL_SIGNAL_LSB / 32767.0 * ref).astype(np.float32)
    out_lsb = _quantize(kernel(sig, sample_rate)) * 32767.0
    return float(np.dot(out_lsb - out_lsb.mean(), ref) / np.dot(ref, ref) / SMALL_SIGNAL_LSB)


def measure(seconds: float = 20.0, sample_rate: int = 48000) -> dict[str, Any]:
    """Misst alle verfügbaren Kerne; Rückgabe ist JSON-serialisierbar (trägt die Build-Identität, N8)."""
    x = _music_surrogate(int(seconds * sample_rate), sample_rate)
    kernels = _kernels()
    errors = {name: _quantize(k(x, sample_rate)) - x.astype(np.float64) for name, k in kernels.items()}
    ref_a = _weighted_level_db(errors["TPDF (Referenz)"], sample_rate, "a")
    ref_ath = _weighted_level_db(errors["TPDF (Referenz)"], sample_rate, "ath")
    rows: dict[str, dict[str, float | bool]] = {}
    for name, err in errors.items():
        rows[name] = {
            "error_rms_dbfs": float(20.0 * np.log10(max(float(err.std()), 1e-12))),
            "error_a_weighted_vs_tpdf_db": _weighted_level_db(err, sample_rate, "a") - ref_a,
            "error_ath_weighted_vs_tpdf_db": _weighted_level_db(err, sample_rate, "ath") - ref_ath,
            "small_signal_gain": _small_signal_gain(kernels[name], sample_rate, seconds),
            "deterministic": bool(np.array_equal(kernels[name](x, sample_rate), kernels[name](x, sample_rate))),
        }
    return {
        "bit_depth": BIT_DEPTH,
        "sample_rate": sample_rate,
        "seconds": seconds,
        "build": _build_identity(),
        "kernels": rows,
    }


def _build_identity() -> dict[str, str | bool]:
    try:
        from scripts.build_identity import build_identity
    except ImportError:  # Standalone-Aufruf (sys.path[0] = scripts/)
        from build_identity import build_identity
    return build_identity()


# Abnahmekriterien (N4, Norm-Vorschlag — Spec 04 „Dithering“): je Kern, report-only.
GAIN_MIN = 0.9  # (i) Kleinsignal-Gain eines 0,3-LSB-Sinus
ATH_MAX_DB = 0.5  # (ii) ATH-gewichtetes Gesamtrauschen höchstens TPDF + JND (0,5 dB, §III.15 (copilot-instructions.md))
REFERENCE_KERNELS = ("TPDF (Referenz)", "nur Rundung (kein Dither)")


def abnahme(result: dict[str, Any]) -> dict[str, dict[str, bool]]:
    """Wertet die Abnahmekriterien je Dither-Kern aus (Referenzen ausgenommen)."""
    verdicts: dict[str, dict[str, bool]] = {}
    for name, row in result["kernels"].items():
        if name in REFERENCE_KERNELS:
            continue
        verdicts[name] = {
            "kleinsignal_gain": bool(row["small_signal_gain"] >= GAIN_MIN),
            "ath_gewichtet": bool(row["error_ath_weighted_vs_tpdf_db"] <= ATH_MAX_DB),
            "deterministisch": bool(row["deterministic"]),
        }
    return verdicts


def _format_table(result: dict[str, Any]) -> str:
    head = f"{'Kern':<48} {'RMS dBFS':>9} {'A vs TPDF':>10} {'ATH vs TPDF':>12} {'Gain 0,3 LSB':>13}"
    lines = [head]
    for name, row in result["kernels"].items():
        lines.append(
            f"{name:<48} {row['error_rms_dbfs']:>9.1f} {row['error_a_weighted_vs_tpdf_db']:>+9.1f}  "
            f"{row['error_ath_weighted_vs_tpdf_db']:>+10.1f}  {row['small_signal_gain']:>12.2f}"
        )
    return "\n".join(lines)


def _format_abnahme(verdicts: dict[str, dict[str, bool]]) -> str:
    lines = [f"\nAbnahme (Gain ≥ {GAIN_MIN}, ATH ≤ TPDF + {ATH_MAX_DB} dB, deterministisch) — report-only:"]
    for name, checks in verdicts.items():
        marks = " ".join(f"{key}={'PASS' if ok else 'FAIL'}" for key, ok in checks.items())
        lines.append(f"  {name:<48} {marks}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Dither-Kerne gegen TPDF messen (report-only, D-K3-134)")
    parser.add_argument("--seconds", type=float, default=20.0, help="Länge des Messsignals in Sekunden")
    parser.add_argument("--json", action="store_true", help="Maschinen-Ausgabe")
    parser.add_argument("--abnahme", action="store_true", help="Abnahmekriterien je Kern auswerten (N4)")
    args = parser.parse_args(argv)
    sys.path.insert(0, str(ROOT))
    result = measure(seconds=args.seconds)
    if args.json:
        payload = {**result, "abnahme": abnahme(result)} if args.abnahme else result
        sys.stdout.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        return 0
    sys.stdout.write(_format_table(result) + "\n")
    if args.abnahme:
        sys.stdout.write(_format_abnahme(abnahme(result)) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
