"""Dither-Messung und Durchsetzungs-Gate — §V5 / §III.8 (copilot-instructions.md), D-K3-134/D-K3-171.

Misst die im Repo vorhandenen Dither-Kerne bei 16 bit (und optional 24 bit) gegen TPDF und gegen nacktes Runden:

* Gesamtfehler (Ausgang − Eingang nach Rundung): RMS in dBFS sowie A-bewertet und ATH-gewichtet
  (Terhardt-Näherung der Ruhehörschwelle), jeweils relativ zu „TPDF + Rundung“.
* Kleinsignal-Gain eines 0,3-LSB-Sinus (1,0 = linear, nacktes Runden = 0): ob der Dither Sub-LSB-Anteile
  (Ausklänge, Hallfahnen) linearisiert.

Mit ``--fail-on`` wird der Produktionskern des Exports (``powr_dither.apply_powr_dither``) erzwungen
(fail-closed, Exit 3): Kleinsignal-Gain ≥ 0,9 und ATH-gewichtetes Fehlerrauschen ≥ 6 dB unter TPDF
(gemessen −13 dB, 16 und 24 bit). Die übrigen Kerne sind Baselines und werden nur berichtet.

Nutzung:
  python scripts/dither_abnahme_messung.py                     # Tabelle (16 bit)
  python scripts/dither_abnahme_messung.py --bit-depth 24      # §III.8-Messung
  python scripts/dither_abnahme_messung.py --json              # Maschinen-Ausgabe
  python scripts/dither_abnahme_messung.py --fail-on           # Durchsetzungs-Gate (Exit 3 bei Verletzung)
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
DEFAULT_BIT_DEPTH = 16
SMALL_SIGNAL_LSB = 0.3
# §G5 (copilot-instructions.md): feste Seeds, lokale Generatoren
_SIGNAL_SEED = 3
_TPDF_SEED = 5
_KERNEL_SEED = 7

Kernel = Callable[[np.ndarray, int], np.ndarray]

PRODUCTION_KERNEL = "AudioExporter: powr_dither.apply_powr_dither"
GATE_MIN_SMALL_SIGNAL_GAIN = 0.9
GATE_MAX_ATH_VS_TPDF_DB = -6.0


def _lsb(bit_depth: int) -> float:
    return 2.0 / 2**bit_depth


def _tpdf_factory(bit_depth: int) -> Kernel:
    def _tpdf(x: np.ndarray, sample_rate: int) -> np.ndarray:
        rng = np.random.default_rng(_TPDF_SEED)
        noise = (rng.random(len(x)) + rng.random(len(x)) - 1.0) * _lsb(bit_depth)
        return x + noise.astype(np.float32)

    return _tpdf


def _kernels(bit_depth: int) -> dict[str, Kernel]:
    kernels: dict[str, Kernel] = {
        "TPDF (Referenz)": _tpdf_factory(bit_depth),
        "nur Rundung (kein Dither)": lambda x, sr: (
            np.rint(x.astype(np.float64) * 2 ** (bit_depth - 1)) / 2 ** (bit_depth - 1)
        ),
    }
    try:
        from backend.core.dsp.powr_dither import apply_powr_dither

        def _powr(x: np.ndarray, sample_rate: int) -> np.ndarray:
            return np.asarray(apply_powr_dither(x, sample_rate, bit_depth=bit_depth, seed=_KERNEL_SEED))

        kernels["AudioExporter: powr_dither.apply_powr_dither"] = _powr
    except Exception as exc:
        logger.warning("§V6 (copilot-instructions.md) powr_dither nicht importierbar (%s) — Kern nicht gemessen", exc)
    try:
        from backend.core.dsp.powr_dither import apply_powr_dither_feedback

        def _powr_fb(x: np.ndarray, sample_rate: int) -> np.ndarray:
            return np.asarray(apply_powr_dither_feedback(x, sample_rate, bit_depth=bit_depth, seed=_KERNEL_SEED))

        kernels["N4-Kern: powr_dither.apply_powr_dither_feedback (research)"] = _powr_fb
    except Exception as exc:
        logger.warning(
            "§V6 (copilot-instructions.md) powr_dither_feedback nicht importierbar (%s) — Kern nicht gemessen", exc
        )
    try:
        from backend.exporter import apply_dither

        def _fir(x: np.ndarray, sample_rate: int) -> np.ndarray:
            return np.asarray(apply_dither(x, bit_depth=bit_depth, seed=_KERNEL_SEED))

        kernels["exporter.py: apply_dither (FIR)"] = _fir
    except Exception as exc:
        logger.warning(
            "§V6 (copilot-instructions.md) backend.exporter nicht importierbar (%s) — Kern nicht gemessen", exc
        )
    return kernels


def _quantize(y: np.ndarray, bit_depth: int) -> np.ndarray:
    """Integer-Quantisierung wie libsndfile 1.2.2 (``floor(x · 2^(bit−1))``, auf den Wertebereich begrenzt), zurück auf ±1.0.

    Gemessen an ``soundfile.write`` (float → PCM): Werte auf dem Raster k/2^(bit−1) bleiben verlustfrei,
    alles dazwischen wird nach unten gekürzt — ein Kern ohne Raster-Quantisierung verliert dadurch zusätzlich
    ca. 0,5 LSB Gleichanteil (außerhalb des Messbands 20 Hz–20 kHz ohne Wirkung auf die Gewichtungen).
    """
    full = float(2 ** (bit_depth - 1))
    return np.floor(np.clip(y.astype(np.float64) * full, -full, full - 1.0)) / full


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


def _small_signal_gain(kernel: Kernel, sample_rate: int, seconds: float, bit_depth: int) -> float:
    full_scale = float(2 ** (bit_depth - 1))
    n = np.arange(int(sample_rate * max(seconds, 1.0)))
    ref = np.sin(2 * np.pi * 1000.0 * n / sample_rate)
    sig = (SMALL_SIGNAL_LSB / full_scale * ref).astype(np.float32)
    out_lsb = _quantize(kernel(sig, sample_rate), bit_depth) * full_scale
    return float(np.dot(out_lsb - out_lsb.mean(), ref) / np.dot(ref, ref) / SMALL_SIGNAL_LSB)


def measure(seconds: float = 20.0, sample_rate: int = 48000, bit_depth: int = DEFAULT_BIT_DEPTH) -> dict[str, Any]:
    """Misst alle verfügbaren Kerne; Rückgabe ist JSON-serialisierbar."""
    x = _music_surrogate(int(seconds * sample_rate), sample_rate)
    kernels = _kernels(bit_depth)
    errors = {name: _quantize(k(x, sample_rate), bit_depth) - x.astype(np.float64) for name, k in kernels.items()}
    ref_a = _weighted_level_db(errors["TPDF (Referenz)"], sample_rate, "a")
    ref_ath = _weighted_level_db(errors["TPDF (Referenz)"], sample_rate, "ath")
    rows: dict[str, dict[str, float]] = {}
    for name, err in errors.items():
        rows[name] = {
            "error_rms_dbfs": float(20.0 * np.log10(max(float(err.std()), 1e-12))),
            "error_a_weighted_vs_tpdf_db": _weighted_level_db(err, sample_rate, "a") - ref_a,
            "error_ath_weighted_vs_tpdf_db": _weighted_level_db(err, sample_rate, "ath") - ref_ath,
            "small_signal_gain": _small_signal_gain(kernels[name], sample_rate, seconds, bit_depth),
        }
    return {"bit_depth": bit_depth, "sample_rate": sample_rate, "seconds": seconds, "kernels": rows}


def _format_table(result: dict[str, Any]) -> str:
    head = f"{'Kern':<48} {'RMS dBFS':>9} {'A vs TPDF':>10} {'ATH vs TPDF':>12} {'Gain 0,3 LSB':>13}"
    lines = [head]
    for name, row in result["kernels"].items():
        lines.append(
            f"{name:<48} {row['error_rms_dbfs']:>9.1f} {row['error_a_weighted_vs_tpdf_db']:>+9.1f}  "
            f"{row['error_ath_weighted_vs_tpdf_db']:>+10.1f}  {row['small_signal_gain']:>12.2f}"
        )
    return "\n".join(lines)


def _enforce_gate(result: dict[str, Any]) -> int:
    """Erzwingt die Dither-Schwellen am Produktionskern; 0 = bestanden, 3 = verletzt/fehlend."""
    row = result["kernels"].get(PRODUCTION_KERNEL)
    if row is None:
        sys.stderr.write(f"DITHER-GATE NICHT BESTANDEN: Produktionskern fehlt ({PRODUCTION_KERNEL})\n")
        return 3
    violations = []
    if row["small_signal_gain"] < GATE_MIN_SMALL_SIGNAL_GAIN:
        violations.append(f"Kleinsignal-Gain {row['small_signal_gain']:.2f} < {GATE_MIN_SMALL_SIGNAL_GAIN}")
    if row["error_ath_weighted_vs_tpdf_db"] > GATE_MAX_ATH_VS_TPDF_DB:
        violations.append(
            f"ATH-gewichtet {row['error_ath_weighted_vs_tpdf_db']:+.1f} dB > {GATE_MAX_ATH_VS_TPDF_DB:+.1f} dB vs. TPDF"
        )
    if violations:
        sys.stderr.write("DITHER-GATE NICHT BESTANDEN: " + "; ".join(violations) + "\n")
        return 3
    sys.stderr.write("DITHER-GATE BESTANDEN\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Dither-Kerne gegen TPDF messen (D-K3-134/D-K3-171)")
    parser.add_argument("--seconds", type=float, default=20.0, help="Länge des Messsignals in Sekunden")
    parser.add_argument(
        "--bit-depth", type=int, default=DEFAULT_BIT_DEPTH, choices=(16, 24), help="Bit-Tiefe (16 oder 24)"
    )
    parser.add_argument("--json", action="store_true", help="Maschinen-Ausgabe")
    parser.add_argument(
        "--fail-on", action="store_true", help="Schwellen am Produktionskern erzwingen (Exit 3 bei Verletzung)"
    )
    args = parser.parse_args(argv)
    sys.path.insert(0, str(ROOT))
    result = measure(seconds=args.seconds, bit_depth=args.bit_depth)
    sys.stdout.write((json.dumps(result, indent=2, ensure_ascii=False) if args.json else _format_table(result)) + "\n")
    return _enforce_gate(result) if args.fail_on else 0


if __name__ == "__main__":
    raise SystemExit(main())
