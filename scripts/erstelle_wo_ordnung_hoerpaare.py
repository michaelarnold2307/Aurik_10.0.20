"""Repo-kanonischer Generator fuer die §5b.4-Wohlklang-Ordnungs-Hoerpaare.

Anlass (Befund 28./29.11.): ZWEI Einmal-Generatoren in /tmp zerstoerten die
Hoerproben — `np.asarray(x, np.float32)` KONVERTIERT vor der Skalen-Pruefung,
der int16-Check war tot, die /32768-Normierung lief nie und `np.clip` schnitt
Roh-int16-Werte (±32767) auf ±1: praktisch 100 % Saettigung
(477.000/480.000 Samples > 0,97 — die Hoer-Instanz hoerte Rechteckwellen).

Dieser Generator ist die kanonische, vertragsgetestete Stelle
(tests/unit/test_wo_ordnung_hoerpaare.py pinnt die Defektklasse):
dtype-Pruefung VOR der Konvertierung, fail-closed bei unbekanntem dtype,
Schreiben als float32 mit Verifikations-Schleife (kein Sample darf nach dem
Schreiben |x| > 1 tragen, sonst Exit 2 — kein stiller Clip, §V6 (copilot-instructions.md)
(copilot-instructions.md)).

Keine Pipeline-Laeufe: die Kandidaten-Dumps kommen aus
AURIK_DUMP_PRE_ROLLBACK=1 (siehe unified_restorer_v3.py); dieses Skript
schreibt nur die A/B-Paare (A = Schaden, B = Kandidat p25-gematcht,
Hörordnung §7 Pegelmatching) und haengt den Set-Eintrag ans TOP-Manifest.
Deterministisch (§G5 (GEBOTE.md)): keine Zufallsgroessen in der Erzeugung.

Aufruf:
  .venv_aurik/bin/python -B scripts/erstelle_wo_ordnung_hoerpaare.py \
    --set wo_ordnung_5b4_aktuell \
    --paar "Music Delta - Rock (dropout).wav|data/schadens_proben/Music Delta - Rock (dropout).wav|/tmp/wo_aktuell_1.wav" \
    --paar "Snowmine - Curfews (vinyl).wav|data/schadens_proben/Snowmine - Curfews (vinyl).wav|/tmp/wo_aktuell_2.wav"
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys

import numpy as np
from scipy.io import wavfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROBEN = os.path.join(ROOT, "study_stimuli", "hoerproben")
MANIFEST = os.path.join(PROBEN, "manifest.json")

_ERLAUBT = {
    np.dtype(np.int16): 32768.0,
    np.dtype(np.int32): 2147483648.0,
    np.dtype(np.float32): 1.0,
    np.dtype(np.float64): 1.0,
}


def lade_mono_pcm(pfad: str) -> tuple[np.ndarray, int]:
    """Dtype-sicherer Mono-Lader: Normierung VOR jeder Konvertierung.

    Die Fehlerklasse vom 28./29.11. (asarray-vor-Check) ist hier strukturell
    ausgeschlossen: der Roh-Dtype wird gelesen, skaliert, DANN konvertiert.
    Unbekannte Dtypes sind ein harter Fehler (fail-closed, kein stiller Clip).
    """
    _wav_res = wavfile.read(pfad)
    sr_raw = int(_wav_res[0])
    roh = _wav_res[1]
    if isinstance(roh, np.ndarray) and roh.dtype == np.dtype(np.int16):
        faktor = 32768.0
    elif isinstance(roh, np.ndarray) and roh.dtype == np.dtype(np.int32):
        faktor = 2147483648.0
    elif isinstance(roh, np.ndarray) and roh.dtype in (np.dtype(np.float32), np.dtype(np.float64)):
        faktor = 1.0
    else:
        raise ValueError(f"Unerwarteter WAV-Dtype {getattr(roh, 'dtype', None)} in {pfad} — fail-closed")
    x = np.asarray(roh, np.float64) / faktor
    mono = x.mean(axis=1) if x.ndim == 2 else x
    return mono.astype(np.float32), int(sr_raw)


def p25(x: np.ndarray) -> float:
    a = np.abs(np.asarray(x, np.float64))
    if a.size == 0:
        return 0.0
    aktiv = a[a > 0]
    return float(np.percentile(aktiv, 25)) if aktiv.size else 0.0


def schreibe_float32_pcm(pfad: str, sr: int, x: np.ndarray) -> None:
    """Schreibt float32-PCM und verifiziert danach |x| <= 1 (kein stiller Clip)."""
    aus = np.asarray(x, np.float32)
    if float(np.abs(aus).max()) > 1.0 + 1e-6:
        raise SystemExit(f"FAIL-CLOSED: {pfad} traege |x|>1 ({np.abs(aus).max():.3f}) — Normierungs-Defekt, Abbruch")
    wavfile.write(pfad, int(sr), aus)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--paar", action="append", required=True, help="Titel|Schaden.wav|Kandidat.wav (wiederholbar)")
    ap.add_argument("--out-dir", default=None, help="Default: study_stimuli/hoerproben/<set>")
    args = ap.parse_args(argv)

    out_dir = args.out_dir or os.path.join(PROBEN, args.set)
    os.makedirs(out_dir, exist_ok=True)

    proben: list[dict] = []
    for idx, spez in enumerate(args.paar, start=1):
        titel, schaden_pfad, kandidat_pfad = (t.strip() for t in spez.split("|"))
        mono, sr = lade_mono_pcm(schaden_pfad)
        kand, sr2 = lade_mono_pcm(kandidat_pfad)
        if sr != sr2:
            raise SystemExit(f"FAIL-CLOSED: Sampleraten {sr} != {sr2} ({titel})")
        n = min(len(mono), len(kand))
        mono, kand = mono[:n], kand[:n]

        # p25-Pegelmatching (Hoerordnung §7): BEIDE Seiten auf die leisere
        # p25-Lautheit bringen (A absenken ist headroom-frei; B anheben nur
        # bis 0.98/Peak). Gleichlautheit verhindert die Lautheits-Entscheidung,
        # ohne dass der Gain je Werte > 1 erzeugt (kein stiller Clip).
        p_a, p_b = p25(mono), p25(kand)
        peak_kand = float(np.abs(kand).max())
        ziel = min(p_a, p_b) if (p_a > 0 and p_b > 0) else 0.0
        gain_a = (ziel / p_a) if p_a > 0 else 1.0
        gain_b_soll = (ziel / p_b) if p_b > 0 else 1.0
        gain_b = min(gain_b_soll, (0.98 / peak_kand) if peak_kand > 0 else 1.0)
        mono_match = mono * gain_a
        kand_match = kand * gain_b
        begrenzt = gain_b < gain_b_soll - 1e-9

        a_path = os.path.join(out_dir, f"probe{idx:02d}_a.wav")
        b_path = os.path.join(out_dir, f"probe{idx:02d}_b.wav")
        schreibe_float32_pcm(a_path, sr, mono_match)
        schreibe_float32_pcm(b_path, sr, kand_match)
        proben.append(
            {
                "stamm": titel,
                "a": os.path.abspath(a_path),
                "b": os.path.abspath(b_path),
                "p25_ziel": round(float(ziel), 6),
                "p25_gain_a": round(float(gain_a), 4),
                "p25_gain_b_soll": round(float(gain_b_soll), 4),
                "p25_gain_b_angewendet": round(float(gain_b), 4),
                "headroom_begrenzt": bool(begrenzt),
            }
        )
        print(
            f"Paar {idx}: {titel} — {os.path.basename(a_path)}/{os.path.basename(b_path)} "
            f"(p25-Ziel {ziel:.4f}; Gain A {gain_a:.3f} / B {gain_b:.3f}"
            f"{' [B-HEADROOM-BEGRENZT]' if begrenzt else ''})"
        )

    m: dict = {}
    if os.path.isfile(MANIFEST):
        m = json.loads(open(MANIFEST, encoding="utf-8").read())
    m.setdefault("sets", {})[args.set] = {
        "entscheidung": (
            "Wohlklang-Ordnung §5b.4 Kalibrierung: Schaden (A) vs. AKTUELLER "
            "Voll-Dosis-Kandidat (B, p25-gematcht) — klingt B besser?"
        ),
        "proben": proben,
    }
    open(MANIFEST, "w", encoding="utf-8").write(json.dumps(m, indent=1, ensure_ascii=False))
    print(f"Manifest-Set {args.set} aktualisiert ({len(proben)} Paare)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
