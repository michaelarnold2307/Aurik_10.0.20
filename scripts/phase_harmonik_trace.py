#!/usr/bin/env python3
"""Per-Phasen-Harmonik-Trace — D-K3-141 Schritt 3 (research-only).

Zweck: Die Never-worse-Gate-Messung (2026-12-05) fand 2/45 Paare mit
h5/h1-Anstieg +0,561 (Music Delta Rock kompression + lautheit). Dieses
Werkzeug lokalisiert die PHASE, in der die ungerade Harmonik entsteht.

Mechanismus: Der research-only Hook `AURIK_STUFEN_DUMP=1` in
`unified_restorer_v3` schreibt je Phase `{seq}_{phase_id}.wav` (Ausgang)
und `{seq}_{phase_id}_in.wav` (Eingang) als 32-bit-Float-Mono nach
`/tmp/aurik_phase_dumps` (keine Produktions-Verhaltensänderung, nur mit
der Env-Var aktiv). Das Skript fährt den Produktionspfad
(Pre-Analysis → denker.denke über bridge, exakt wie
`scripts/erstelle_schadens_proben.py`) auf dem Schadens-Titel, sammelt die
neuen Dumps und misst je Phase die Harmonik-Ratios h3/h1, h5/h1
(`tube_harmonic_fingerprint`) und HNR (`hnr_guard.compute_hnr`).

CPU-only (`AURIK_FORCE_CPU=1` VOR den backend-Importen), deterministisch,
kein Flag-Flip, keine Produktionsänderung.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
DUMP_DIR = Path(tempfile.gettempdir()) / "aurik_phase_dumps"
OUT_JSON = REPO_ROOT / "docs" / "reports" / "current" / "2026-12-05_phase_harmonik_trace.json"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _setze_env() -> None:
    """CPU- und Dump-Vertrag VOR allen backend-Importen (ml_device_manager).

    `AURIK_WITNESS_DEBUG=1` schreibt im Denker-Pfad
    (`_execute_pipeline`, Reinhör-Witness-Block) je Phase
    `tmp_repro/witness_debug/{phase_id}_before/_after.wav` — die
    produktionsneutrale Per-Phasen-Instrumentierung (research-only).
    `AURIK_STUFEN_DUMP=1` bleibt als Fallback (UV3-_profiled_phase_call-Pfad).
    """
    os.environ.setdefault("AURIK_FORCE_CPU", "1")
    os.environ["AURIK_STUFEN_DUMP"] = "1"
    os.environ["AURIK_WITNESS_DEBUG"] = "1"


def _metriken_ganzdatei(pfad: Path, sr: int) -> dict:
    """h3/h1, h5/h1 und HNR einer Dump-Datei (Ganzdatei, mono float32)."""
    import soundfile as sf

    from backend.core.dsp.hnr_guard import compute_hnr
    from backend.core.dsp.tube_harmonic_fingerprint import detect_tube_harmonic_fingerprint

    y, sr_file = sf.read(str(pfad), always_2d=True)
    if y.size == 0:
        raise ValueError(f"Leere Dump-Datei: {pfad}")
    mono = np.mean(y, axis=1).astype(np.float32)
    prof = detect_tube_harmonic_fingerprint(mono, sr)
    return {
        "h3h1": round(float(prof.h3_ratio), 4),
        "h5h1": round(float(prof.h5_ratio), 4),
        "hnr_db": round(float(compute_hnr(mono, sr)), 3),
        "signatur": prof.signature_type,
        "conf": round(float(prof.confidence), 3),
        "voiced_frames": int(prof.voiced_frames_analyzed),
    }


def _witness_debug_dir(root: Path) -> Path:
    return root / "tmp_repro" / "witness_debug"


def _neue_dumps(vorher: set[str]) -> dict[str, Path]:
    neue: dict[str, Path] = {}
    if DUMP_DIR.is_dir():
        for p in sorted(DUMP_DIR.glob("*.wav")):
            if p.name not in vorher:
                neue[p.name] = p
    return neue


def _produktionslauf(pfad: Path, ausgang_audio: str | None = None) -> None:
    """Exakt der Produktionspfad aus erstelle_schadens_proben.py (bridge).

    ausgang_audio: optionales Ziel für das End-Audio (float32 WAV) — für
    Nach-Phasen-/Alt-Versions-Abgrenzung (D-K3-141 Schritt 3d).
    """
    try:
        from backend.core.librosa_bootstrap import ensure_librosa_ready

        ensure_librosa_ready()
    except Exception:
        logger.debug("librosa/numba-Bootstrap nicht verfügbar")
    import soundfile as sf

    from backend.api.bridge import get_aurik_denker_instance, normalize_user_mode, run_pre_analysis

    audio, sr = sf.read(str(pfad), always_2d=True)
    audio = np.ascontiguousarray(audio.T.astype(np.float32))  # (C, N) — Stereo-Invariante
    pre = run_pre_analysis(
        audio_native=audio,
        sr_native=sr,
        audio_48k=audio,
        file_path=str(pfad),
        store_in_bridge_cache=True,
    )
    denker = get_aurik_denker_instance()
    result = denker.denke(
        audio,
        sr=sr,
        mode=normalize_user_mode("balanced"),
        no_rt_limit=True,
        input_path=str(pfad),
        output_path="",
        pre_analysis_result=pre,
    )
    logger.info("Produktionslauf fertig: %d Samples", len(np.asarray(result.audio)))
    if ausgang_audio:
        out = np.asarray(result.audio, dtype=np.float32)
        if out.ndim == 2 and out.shape[0] <= 8:
            out = out.T  # (C, N) → (N, C) für soundfile
        sf.write(ausgang_audio, out, sr)
        logger.info("Ausgangs-Audio gespeichert: %s", ausgang_audio)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--datei", required=True, help="Schadens-WAV (z. B. data/schadens_proben/<titel>.wav)")
    ap.add_argument("--ausgang", default=str(OUT_JSON), help="Beleg-JSON")
    ap.add_argument(
        "--ausgang-audio", default=None, help="Optional: End-Audio des Laufs als float32 WAV speichern (Schritt 3d)"
    )
    args = ap.parse_args(argv)

    _setze_env()

    wdbg_dir = _witness_debug_dir(REPO_ROOT)
    _lauf_start = time.time()
    vorher_ppd: set[str] = set()
    if DUMP_DIR.is_dir():
        vorher_ppd = {p.name for p in DUMP_DIR.glob("*.wav")}

    _produktionslauf(Path(args.datei), ausgang_audio=args.ausgang_audio)

    sr = 48000
    zeilen: list[dict] = []

    # --- Primär: Witness-Debug-Before/After-Dumps (Denker-Pfad) ------------
    # Die Dump-Namen sind FEST (phase_XX_before/_after.wav) und werden je
    # Lauf überschrieben — ein Namens-Snapshot übersieht sie beim Folge-Lauf
    # (Befund 2026-12-05, 10-s-Lauf exit=2). Deshalb mtime-Filter: alles,
    # was NACH dem Laufstart geschrieben wurde, ist von diesem Lauf.
    if wdbg_dir.is_dir():
        after_files = sorted(p for p in wdbg_dir.glob("*_after.wav") if p.stat().st_mtime >= _lauf_start - 1.0)
        for p in after_files:
            phase = p.name[: -len("_after.wav")]
            before = wdbg_dir / f"{phase}_before.wav"
            try:
                m_out = _metriken_ganzdatei(p, sr)
            except (ValueError, RuntimeError) as exc:
                logger.warning("Dump %s nicht messbar: %s", p.name, exc)
                continue
            zeile = {
                "quelle": "witness_debug",
                "phase": phase,
                "h3h1": m_out["h3h1"],
                "h5h1": m_out["h5h1"],
                "hnr_db": m_out["hnr_db"],
                "signatur": m_out["signatur"],
                "voiced_frames": m_out["voiced_frames"],
            }
            if before.exists():
                try:
                    m_in = _metriken_ganzdatei(before, sr)
                    zeile["dh5h1"] = round(m_out["h5h1"] - m_in["h5h1"], 4)
                    zeile["dh3h1"] = round(m_out["h3h1"] - m_in["h3h1"], 4)
                    zeile["dhnr_db"] = round(m_out["hnr_db"] - m_in["hnr_db"], 3)
                except (ValueError, RuntimeError) as exc:
                    logger.warning("Before-Dump %s nicht messbar: %s", before.name, exc)
            zeilen.append(zeile)

    # --- Fallback: AURIK_STUFEN_DUMP-Sequenz (UV3-_profiled_phase_call) ----
    if not zeilen:
        neue = _neue_dumps(vorher_ppd)
        phasen: dict[int, dict] = {}
        for name, pfad in neue.items():
            if name.endswith("_in.wav"):
                continue
            try:
                seq = int(name.split("_", 1)[0])
            except ValueError:
                continue
            phasen.setdefault(seq, {})["phase"] = name[len(str(seq)) + 1 : -4]
            phasen[seq]["pfad"] = pfad
        for seq in sorted(phasen):
            eintrag = phasen[seq]
            if "pfad" not in eintrag:
                continue
            m_out = _metriken_ganzdatei(eintrag["pfad"], sr)
            zeile = {
                "quelle": "stufen_dump",
                "seq": seq,
                "phase": eintrag["phase"],
                "h3h1": m_out["h3h1"],
                "h5h1": m_out["h5h1"],
                "hnr_db": m_out["hnr_db"],
                "signatur": m_out["signatur"],
                "voiced_frames": m_out["voiced_frames"],
            }
            in_name = f"{seq:03d}_{eintrag['phase']}_in.wav"
            if in_name in neue:
                m_in = _metriken_ganzdatei(neue[in_name], sr)
                zeile["dh5h1"] = round(m_out["h5h1"] - m_in["h5h1"], 4)
                zeile["dh3h1"] = round(m_out["h3h1"] - m_in["h3h1"], 4)
                zeile["dhnr_db"] = round(m_out["hnr_db"] - m_in["hnr_db"], 3)
            zeilen.append(zeile)

    if not zeilen:
        logger.error("Keine neuen Harmonik-Spuren (%s oder %s)", wdbg_dir, DUMP_DIR)
        return 2

    eingang = _metriken_ganzdatei(Path(args.datei), sr)
    top_dh5 = sorted(zeilen, key=lambda z: z.get("dh5h1", 0.0), reverse=True)[:5]

    out = {
        "schema": "aurik.phase_harmonik_trace/1",
        "datum": "2026-12-05",
        "zweck": "D-K3-141 Schritt 3: Per-Phasen-Ursache der h5/h1-Erhöhung",
        "datei": Path(args.datei).name,
        "eingang": eingang,
        "phasen": zeilen,
        "top_dh5h1": top_dh5,
    }
    Path(args.ausgang).parent.mkdir(parents=True, exist_ok=True)
    with open(args.ausgang, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    logger.info("Beleg: %s (%d Phasen getraced)", args.ausgang, len(zeilen))
    return 0


if __name__ == "__main__":
    sys.exit(main())
