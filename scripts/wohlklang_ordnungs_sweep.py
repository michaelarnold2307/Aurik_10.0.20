#!/usr/bin/env python
"""Wohlklang-Ordnungs-Konformitäts-Sweep — Verletzungs-/Rollback-Rate je Material.

Muster-Befund 2026-11-25 (`docs/reports/current/2026-11-25_muster_wohlklang_ordnung_rollback.md`):
die Pipeline verstößt auf bestimmten Materialien gegen die normative
Wohlklang-Ordnung (brillanz/waerme/transparenz auf Kosten der Stufe-1-Ziele)
und korrigiert dann per §P1-1-Enforcement — teils mit vollständigem Rollback
(blend_factor 0.0 = Eingang = Ausgang). Dieser Sweep misst die
Verletzungs-/Rollback-Rate auf dem SCHADENS-PROBEN-Korpus im
DEFAULT-Produktionspfad (keine Kandidaten-Flags) und sammelt die seit
2026-11-25 in `result.metadata` sichtbaren Ordnungs-Metadaten
(`wohlklang_ordnung`, `wohlklang_ordnung_enforcement`).

WICHTIG: NICHT parallel zur gepaarten DRT-12-Kampagne laufen lassen —
Systemlast würde die Kampagnen-Kinder über die Live-Notbremse stören.

Verwendung:
  AURIK_FORCE_CPU=1 AURIK_NO_RT_LIMIT=1 .venv_aurik/bin/python -B \
      scripts/wohlklang_ordnungs_sweep.py --paare 10 --seed 42
Beleg: docs/reports/current/<datum>_wohlklang_ordnungs_sweep.jsonl (Resume-fähig).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
os.environ.setdefault("AURIK_FORCE_CPU", "1")
os.environ.setdefault("AURIK_NO_RT_LIMIT", "1")

import numpy as np
from scipy.io import wavfile

logger = logging.getLogger(__name__)


def _rezept_aus_namen(name: str) -> str:
    stem = name
    if stem.lower().endswith(".wav"):
        stem = stem[: -len(".wav")]
    if "(" in stem and stem.rstrip().endswith(")"):
        return stem.rsplit("(", 1)[1].rstrip(")").strip()
    return "unbekannt"


def lade_wav_mono(pfad, fenster_s: float = 0.0) -> tuple[int, np.ndarray]:
    """Lädt eine WAV-Datei, normiert Integer-Samples auf ±1 und mischt Stereo auf Mono.

    Befund 2026-12-01 (§F-Kollaps): die frühere Inline-Logik konvertierte
    int16-Rohwerte VOR der Skalen-Prüfung nach float32 (``np.asarray(roh[1],
    np.float32)``) — der Folge-Check ``d.dtype != np.float32`` war danach
    immer False, die /32768-Normierung lief nie. Die Pipeline bekam ein
    ±32000-Signal, jede Probe galt als Clipping (Schwelle 0.99), der
    ReparaturDenker interpolierte das GESAMTE Signal zu Rampen
    (Dekorrelation rms 0.55, peak 1.0) → Voll-Rollbacks + Hör-Verzerrung.
    Gepinnt in tests/unit/test_wohlklang_ordnungs_sweep_loader.py.
    """
    roh = wavfile.read(str(pfad))
    sr = int(roh[0])
    _roh_d = roh[1]
    _roh_dtype = np.asarray(_roh_d).dtype
    if _roh_dtype == np.dtype(np.int16):
        d = np.asarray(_roh_d, np.float32) / 32768.0
    elif _roh_dtype == np.dtype(np.int32):
        d = np.asarray(_roh_d, np.float32) / 2147483648.0
    else:
        d = np.asarray(_roh_d, np.float32)
    if d.ndim == 2:
        d = d.mean(axis=1)
    if fenster_s > 0:
        start = int(len(d) // 2)
        d = d[start : start + int(fenster_s * sr)]
    return sr, d


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paare", type=int, default=10, help="Zahl der Titel (deterministische Auswahl)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--verzeichnis", default=str(_ROOT / "data" / "schadens_proben"))
    ap.add_argument("--ausgang", default=None, help="JSONL-Beleg (Default: docs/reports/current/<datum>_…jsonl)")
    ap.add_argument("--fenster", type=float, default=0.0, help=">0 = nur Fenster dieser Länge (schnelle Prüfung)")
    ap.add_argument("--rezepte", default="", help="Komma-Liste; leer = alle")
    args = ap.parse_args(argv)

    from datetime import date as _date

    if not args.ausgang:
        args.ausgang = str(
            _ROOT / "docs" / "reports" / "current" / f"{_date.today().isoformat()}_wohlklang_ordnungs_sweep.jsonl"
        )
    ausgang = Path(args.ausgang)

    wavs = sorted(Path(args.verzeichnis).glob("*.wav"))
    rezepte = {r.strip() for r in args.rezepte.split(",") if r.strip()}
    if rezepte:
        wavs = [w for w in wavs if _rezept_aus_namen(w.name) in rezepte]
    rng = np.random.default_rng(args.seed)
    idx = rng.choice(len(wavs), size=min(args.paare, len(wavs)), replace=False)
    auswahl = [wavs[int(i)] for i in sorted(idx)]
    print(f"SWEEP: {len(auswahl)} Titel ausgewählt (von {len(wavs)})", flush=True)

    fertig: set[str] = set()
    if ausgang.exists():
        for line in ausgang.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                fertig.add(json.loads(line)["stamm"])
            except Exception as exc:
                logger.debug("Sweep-Resume: unlesbare Zeile übersprungen: %s", exc)
    if fertig:
        print(f"SWEEP-RESUME: {len(fertig)} Titel bereits fertig", flush=True)

    from backend.api.bridge import get_aurik_denker_instance, normalize_user_mode, run_pre_analysis
    from backend.core.librosa_bootstrap import ensure_librosa_ready

    try:
        ensure_librosa_ready()
    except Exception:
        logger.debug("librosa/numba-Bootstrap nicht verfügbar — Ersatzpfade aktiv")

    denker = get_aurik_denker_instance()
    verletzungen = 0
    rollbacks = 0
    for n, pfad in enumerate(auswahl):
        stamm = pfad.name
        if stamm in fertig:
            continue
        try:
            sr, d = lade_wav_mono(pfad, fenster_s=args.fenster)
            pre = run_pre_analysis(
                audio_native=d, sr_native=sr, audio_48k=d, file_path=str(pfad), store_in_bridge_cache=True
            )
            result = denker.denke(
                d,
                sr=sr,
                mode=normalize_user_mode("balanced"),
                no_rt_limit=True,
                input_path=f"{pfad}#ordnungs_sweep",
                output_path="",
                pre_analysis_result=pre,
            )
            meta = dict(getattr(result, "metadata", None) or {})
            wo = dict(meta.get("wohlklang_ordnung") or {})
            woe = dict(meta.get("wohlklang_ordnung_enforcement") or {})
            woe_applied = bool(woe.get("applied", False))
            if woe_applied:
                # Wahrheitsgemäß (Hörordnung §5a.2): nach angewendetem
                # Enforcement zählt der GELIEFERTE Zustand — der Vor-Befund
                # bleibt forensisch im enforcement-Datensatz sichtbar.
                violiert = int(woe.get("residual_violations", 0) or 0) > 0
            else:
                violiert = str(wo.get("status", "")) == "VIOLATION"
            rollback = str(woe.get("action", "")) == "ROLLBACK" and float(woe.get("blend_factor", 1.0)) == 0.0
            zeile = {
                "stamm": stamm,
                "rezept": _rezept_aus_namen(stamm),
                "material": str(getattr(result, "material", "")),
                "goals_passed": int(getattr(result, "goals_passed", -1)),
                "rollback_triggered": bool(getattr(result, "rollback_triggered", False)),
                "wohlklang_ordnung": wo,
                "wohlklang_ordnung_enforcement": woe,
                "violiert": violiert,
                "voll_rollback": rollback,
            }
            with ausgang.open("a", encoding="utf-8") as f:
                f.write(json.dumps(zeile, ensure_ascii=False) + "\n")
            if violiert:
                verletzungen += 1
            if rollback:
                rollbacks += 1
            print(
                f"[{n + 1}/{len(auswahl)}] {stamm} — {getattr(result, 'material', '?')} | "
                f"VIOLATION={violiert} ROLLBACK={rollback} (kumulativ: {verletzungen} Verletzungen, {rollbacks} Rollbacks)",
                flush=True,
            )
        except Exception as exc:
            logger.warning("Sweep: Titel %s fehlgeschlagen (%s) — übersprungen", stamm, exc)
    print(
        f"SWEEP_DONE: {verletzungen} Verletzungen, {rollbacks} vollständige Rollbacks "
        f"auf {len(auswahl) - len(fertig)} gelaufenen Titeln",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
