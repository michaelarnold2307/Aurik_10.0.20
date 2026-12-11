#!/usr/bin/env python3
"""D-K3-167 / §0b-Schritt-1-Vorarbeit: Delta-Analyse der Schaden-Siege (Tier 0).

Frage: WO und WIE verändert die Pipeline die 16 schaden_vs_restauriert-Paare
der balancierten Preference-Sitzung (6a312f03eb48, 15 Schaden-Siege)? Die
Antwort ist die Ursachen-Karte für die Eingriffs-Senkung (R-1 Minimal-Eingriff).

Je Paar (schaden a, restauriert b):
- Best-Lag-Ausrichtung (Kreuzkorrelation, deterministisch, kein RNG)
- Änderungs-RMS (dB) + Änderungs-Crest (Artefakt-Transienten)
- Flächigkeit: Anteil der 100-ms-Frames, deren Änderungs-RMS > 10 % des
  Signal-RMS ist (flächige Bearbeitung vs. lokal begrenzte Reparatur)
- Frequenzprofil der Änderung (LF/Mitten/Präsenz/HF-Bandanteile)
- Envelope-Korrelation |Änderung| vs. |Schaden| (ändert die Kette dort, wo
  Signal ist, oder überall?)

Report-only, deterministisch (§G5 (copilot-instructions.md)), CPU-sparsam
(keine ML-Metriken — die folgen nach Sweep-Green).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
URTEILE = ROOT / "docs" / "reports" / "current" / "2026-12-10_pref_urteile_balanciert.jsonl"
AUSGANG = ROOT / "docs" / "reports" / "current" / "2026-12-11_schaden_siege_delta_analyse.json"

_FRAME = 4096
_HOP = 2048


def _lade(pfad: Path) -> tuple[np.ndarray, int]:
    import soundfile as sf

    y, sr = sf.read(str(pfad), always_2d=True)
    return np.ascontiguousarray(y.mean(axis=1).astype(np.float32)), int(sr)


def _best_lag(a: np.ndarray, b: np.ndarray, sr: int) -> int:
    """Best-Lag über die mittleren 4 s (deterministisch, decimiert)."""
    fenster = 4 * sr
    mitte_a = a[max(0, len(a) // 2 - fenster // 2) : len(a) // 2 + fenster // 2]
    mitte_b = b[max(0, len(b) // 2 - fenster // 2) : len(b) // 2 + fenster // 2]
    schritt = max(1, sr // 8000)
    xa, xb = mitte_a[::schritt], mitte_b[::schritt]
    n = min(len(xa), len(xb)) // 2
    xa, xb = xa[:n], xb[:n]
    corr = np.correlate(xb - xb.mean(), xa - xa.mean(), mode="full")
    lag_dec = int(np.argmax(corr)) - (len(xa) - 1)
    return int(lag_dec * schritt)


def _bandanteile(x: np.ndarray, sr: int) -> dict[str, float]:
    """Energie-Anteile der Änderung je Band (frames gemittelt)."""
    n = (len(x) - _FRAME) // _HOP + 1
    if n < 1:
        return {"lf": 0.0, "mitten": 0.0, "praesenz": 0.0, "hf": 0.0}
    freqs = np.fft.rfftfreq(_FRAME, d=1.0 / sr)
    maske_lf = freqs < 200
    maske_mitten = (freqs >= 200) & (freqs < 2000)
    maske_praesenz = (freqs >= 2000) & (freqs < 8000)
    maske_hf = freqs >= 8000
    energie = np.zeros(4)
    for i in range(0, n * _HOP, _HOP):
        spek = np.abs(np.fft.rfft(x[i : i + _FRAME] * np.hanning(_FRAME))) ** 2
        energie[0] += spek[maske_lf].sum()
        energie[1] += spek[maske_mitten].sum()
        energie[2] += spek[maske_praesenz].sum()
        energie[3] += spek[maske_hf].sum()
    gesamt = energie.sum()
    if gesamt <= 0:
        return {"lf": 0.0, "mitten": 0.0, "praesenz": 0.0, "hf": 0.0}
    return {
        "lf": round(float(energie[0] / gesamt), 4),
        "mitten": round(float(energie[1] / gesamt), 4),
        "praesenz": round(float(energie[2] / gesamt), 4),
        "hf": round(float(energie[3] / gesamt), 4),
    }


def _paar(pfad_a: Path, pfad_b: Path, choice: str) -> dict:
    a, sr_a = _lade(pfad_a)
    b, sr_b = _lade(pfad_b)
    sr = min(sr_a, sr_b)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    lag = _best_lag(a, b, sr)
    if lag >= 0:
        d = b[lag:] - a[: n - lag]
    else:
        d = b[: n + lag] - a[-lag:]
    ref = a[: len(d)]
    rms_sig = float(np.sqrt(np.mean(ref**2)))
    rms_d = float(np.sqrt(np.mean(d**2)))
    # Flächigkeit: 100-ms-Frames mit Änderungs-RMS > 10 % des Signal-RMS
    frame = sr // 10
    anteil = 0.0
    anz = len(d) // frame
    for i in range(anz):
        chunk = d[i * frame : (i + 1) * frame]
        if float(np.sqrt(np.mean(chunk**2))) > 0.1 * rms_sig:
            anteil += 1.0
    flaechigkeit = round(anteil / max(1, anz), 4)
    crest = float(np.max(np.abs(d)) / max(np.sqrt(np.mean(d**2)), 1e-12))

    # Envelope-Korrelation auf 100-ms-RMS-Verläufen
    def env(x: np.ndarray, f: int) -> np.ndarray:
        k = len(x) // f
        return np.asarray([np.sqrt(np.mean(x[i * f : (i + 1) * f] ** 2)) for i in range(k)])

    ea, ed = env(ref, frame), env(d, frame)
    k = min(len(ea), len(ed))
    if k > 2 and float(np.std(ed[:k])) > 1e-12 and float(np.std(ea[:k])) > 1e-12:
        korr = float(np.corrcoef(ea[:k], ed[:k])[0, 1])
    else:
        korr = 0.0
    return {
        "rezept": pfad_a.stem.split(" (")[-1].rstrip(")"),
        "titel": pfad_a.stem.rsplit(" (", 1)[0],
        "choice": choice,
        "sekunden": round(len(a) / sr, 1),
        "best_lag_samples": lag,
        "aenderung_rms_db": round(20.0 * np.log10(rms_d / max(rms_sig, 1e-12)), 2),
        "aenderung_crest": round(crest, 2),
        "flaechigkeit": flaechigkeit,
        "env_korrelation": round(korr, 4),
        "bandanteile": _bandanteile(d, sr),
    }


def main(argv: list[str] | None = None) -> int:
    del argv
    rows = [json.loads(l) for l in URTEILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    sv = [r for r in rows if r["b"].endswith("_restauriert.wav")]
    ergebnisse = [_paar(Path(r["a"]), Path(r["b"]), r["choice"]) for r in sv]
    AUSGANG.write_text(
        json.dumps(
            {"schema": "aurik.schadensiege_delta/1", "n": len(ergebnisse), "paare": ergebnisse},
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    print(f"FERTIG {len(ergebnisse)} Paare -> {AUSGANG.name}")
    for e in ergebnisse:
        print(
            f"  {e['rezept']:12s} {e['titel'][:22]:22s} {e['choice']} "
            f"ΔRMS {e['aenderung_rms_db']:7.2f} dB  crest {e['aenderung_crest']:6.1f} "
            f"flaechig {e['flaechigkeit']:.2f}  korr {e['env_korrelation']:.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
