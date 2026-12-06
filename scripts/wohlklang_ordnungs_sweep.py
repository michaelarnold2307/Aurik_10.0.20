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
Neue Belege beginnen mit einem aurik.wohlklang-sweep/3-Manifest. Resume verlangt
identische Eingangs-Hashes, Auswahl, Version, Auswahl-Seed und Fenster.
Altbelege bleiben unverändert; für Neumessungen einen neuen Belegpfad wählen.
Es werden nur degradierte Eingänge, keine `_restauriert`-/`_original`-Paare,
gemessen; pro zugrunde liegendem Songtitel wird genau eine Variante ausgewählt,
und das Gate verlangt zehn unterschiedliche vollständige Titel.
Fenster-Messungen sind diagnostisch und bestehen nicht das Ganz-Titel-Gate.
Vorbereitung: erstelle_schadens_proben.py --sweep-korpus --nur-schaden
--sekunden 0 --songs 10 --verzeichnis data/musdb18hq/test --ausgang <Korpus>.
--vorpruefung prüft Quellen, Hashes, Länge und Kanäle, ohne die Pipeline zu starten.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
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

from scripts.wohlklang_system_gate import (
    AURIK_VERSION,
    CORPUS_SCHEMA,
    MIN_SWEEP_TITLES,
    SWEEP_SCHEMA,
    measured_order_state,
    read_sweep_evidence,
    recording_title,
    validate_source_evidence,
)

logger = logging.getLogger(__name__)


def _rezept_aus_namen(name: str) -> str:
    stem = name
    if stem.lower().endswith(".wav"):
        stem = stem[: -len(".wav")]
    if "(" in stem and stem.rstrip().endswith(")"):
        return stem.rsplit("(", 1)[1].rstrip(")").strip()
    return "unbekannt"


def _schadens_eingaenge(verzeichnis: Path, rezepte: set[str]) -> list[Path]:
    """Gibt nur degradierte Eingänge zurück, nie gespeicherte Restaurierungen."""
    wavs = sorted(
        pfad for pfad in verzeichnis.glob("*.wav") if not pfad.stem.lower().endswith(("_restauriert", "_original"))
    )
    if rezepte:
        wavs = [pfad for pfad in wavs if _rezept_aus_namen(pfad.name) in rezepte]
    return wavs


def lade_wav(pfad: Path, fenster_s: float = 0.0) -> tuple[int, np.ndarray]:
    """Lädt normierte WAV-Samples und erhält Stereo als channels-first.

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
        d = d.T
    if fenster_s > 0:
        frames = min(d.shape[-1], int(fenster_s * sr))
        start = (d.shape[-1] - frames) // 2
        d = d[..., start : start + frames]
    return sr, d


def _source_evidence(verzeichnis: Path, auswahl: list[Path], sources: dict[str, str]) -> tuple[str, dict]:
    import soundfile as sf

    from scripts.mushra_harness import sha256_file

    path = verzeichnis / "schadens_manifest.json"
    corpus = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(corpus, dict) or corpus.get("schema") != CORPUS_SCHEMA or corpus.get("sekunden") != 0:
        raise ValueError("Volltitel-Korpus mit Quellenbelegen fehlt; erst --sweep-korpus erzeugen")
    songs = corpus.get("songs")
    if not isinstance(songs, list) or any(not isinstance(entry, dict) for entry in songs):
        raise ValueError("Korpus enthält keine auswertbare Quellenliste")
    entries = {}
    for entry in songs:
        damaged = entry.get("schaden")
        if not isinstance(damaged, str) or Path(damaged).name in entries:
            raise ValueError("Korpus enthält ungültige oder doppelte Schadens-Dateien")
        entries[Path(damaged).name] = entry
    evidence = {p.name: entries[p.name] for p in auswahl if p.name in entries}
    validate_source_evidence(evidence, [p.name for p in auswahl], sources)
    for selected in auswahl:
        entry = evidence[selected.name]
        source = entry.get("quelle")
        if not isinstance(source, str) or not source:
            raise ValueError(f"Quellpfad fehlt: {selected.name}")
        source_path = Path(source)
        if sha256_file(source_path) != entry["source_sha256"]:
            raise ValueError(f"Quelle seit Korpuserzeugung verändert: {selected.name}")
        native = sf.info(str(source_path))
        damaged = sf.info(str(selected))
        if (
            native.frames != entry["source_frames"]
            or native.samplerate != entry["source_sample_rate"]
            or damaged.frames != entry["frames"]
            or damaged.samplerate != entry["sample_rate"]
            or damaged.channels != entry["channels"]
        ):
            raise ValueError(f"Reale Quelldauer oder Kanalzahl widerspricht dem Korpus: {selected.name}")
    return sha256_file(path), evidence


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paare", type=int, default=10, help="Zahl der Titel (deterministische Auswahl)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--verzeichnis", default=str(_ROOT / "data" / "schadens_proben"))
    ap.add_argument("--ausgang", default=None, help="JSONL-Beleg (Default: docs/reports/current/<datum>_…jsonl)")
    ap.add_argument("--fenster", type=float, default=0.0, help=">0 = nur Fenster dieser Länge (schnelle Prüfung)")
    ap.add_argument("--rezepte", default="", help="Komma-Liste; leer = alle")
    ap.add_argument("--vorpruefung", action="store_true", help="Nur Korpus prüfen; kein Restaurierungslauf/Messbeleg")
    ap.add_argument(
        "--max-titel", type=int, default=0, help="Maximale neue Messungen dieses Aufrufs; 0 = alle, Rest bleibt offen"
    )
    args = ap.parse_args(argv)
    if (
        args.paare < MIN_SWEEP_TITLES
        or args.seed < 0
        or args.max_titel < 0
        or not math.isfinite(args.fenster)
        or args.fenster < 0
    ):
        ap.error("Mindestens zehn Paare; Seed, Fenster und max-titel müssen endlich und nichtnegativ sein")

    from datetime import date as _date

    if not args.ausgang:
        args.ausgang = str(
            _ROOT / "docs" / "reports" / "current" / f"{_date.today().isoformat()}_wohlklang_ordnungs_sweep.jsonl"
        )
    ausgang = Path(args.ausgang)

    rezepte = {r.strip() for r in args.rezepte.split(",") if r.strip()}
    wavs = _schadens_eingaenge(Path(args.verzeichnis), rezepte)
    if not wavs:
        logger.error("Sweep: keine passenden WAV-Titel; kein Messnachweis erzeugt")
        return 1
    by_title: dict[str, list[Path]] = {}
    for path in wavs:
        by_title.setdefault(recording_title(path.name), []).append(path)
    if len(by_title) < args.paare:
        logger.error(
            "Sweep: %d unterschiedliche Songtitel verfügbar, %d angefordert; kein Messnachweis erzeugt",
            len(by_title),
            args.paare,
        )
        return 1
    rng = np.random.default_rng(args.seed)
    titel = sorted(by_title)
    titel_idx = rng.choice(len(titel), size=args.paare, replace=False)
    auswahl = []
    for index in sorted(titel_idx):
        varianten = sorted(by_title[titel[int(index)]])
        auswahl.append(varianten[int(rng.integers(len(varianten)))])
    print(f"SWEEP: {len(auswahl)} Titel ausgewählt (von {len(wavs)})", flush=True)

    rows: dict[str, dict] = {}
    try:
        from scripts.mushra_harness import sha256_file

        sources = {pfad.name: sha256_file(pfad) for pfad in auswahl}
        corpus_hash, evidence = _source_evidence(Path(args.verzeichnis), auswahl, sources)
        manifest = {
            "schema": SWEEP_SCHEMA,
            "titles": [p.name for p in auswahl],
            "recording_titles": [recording_title(p.name) for p in auswahl],
            "sources": sources,
            "corpus_sha256": corpus_hash,
            "source_evidence": evidence,
            "aurik_version": AURIK_VERSION,
            "requested_pairs": args.paare,
            "seed": args.seed,
            "window_seconds": args.fenster,
        }
        if args.vorpruefung:
            duration = sum(entry["frames"] / entry["sample_rate"] for entry in evidence.values())
            print(f"SWEEP_PREFLIGHT: {len(auswahl)} unabhängige Volltitel; {duration:.3f} s; keine Messung ausgeführt")
            return 0
        if ausgang.exists():
            previous_manifest, rows = read_sweep_evidence(ausgang)
            if previous_manifest != manifest:
                raise ValueError("Resume-Konfiguration oder Eingänge geändert; neuen Belegpfad verwenden")
        else:
            ausgang.parent.mkdir(parents=True, exist_ok=True)
            with ausgang.open("x", encoding="utf-8") as stream:
                stream.write(json.dumps(manifest, ensure_ascii=False) + "\n")
    except (OSError, UnicodeError, ValueError) as exc:
        logger.error("Sweep-Evidenz nicht fortsetzbar: %s", exc)
        return 1
    fertig = set(rows)
    if fertig:
        print(f"SWEEP-RESUME: {len(fertig)} Titel bereits fertig", flush=True)

    verletzungen = sum(row["violiert"] for row in rows.values())
    rollbacks = sum(row["voll_rollback"] for row in rows.values())
    if len(fertig) == len(auswahl):
        print(
            f"SWEEP_DONE: {len(fertig)} Titel bereits gemessen; {verletzungen} Verletzungen, {rollbacks} Voll-Rollbacks"
        )
        return int(bool(verletzungen or rollbacks))

    from backend.api.bridge import get_aurik_denker_instance, normalize_user_mode, run_pre_analysis
    from backend.core.librosa_bootstrap import ensure_librosa_ready

    try:
        ensure_librosa_ready()
    except (ImportError, RuntimeError) as exc:
        logger.warning("librosa/numba-Bootstrap nicht verfügbar — Ersatzpfade aktiv: %s", exc)

    denker = get_aurik_denker_instance()
    fehlgeschlagen = 0
    versucht = 0
    for n, pfad in enumerate(auswahl):
        stamm = pfad.name
        if stamm in fertig:
            continue
        if args.max_titel and versucht >= args.max_titel:
            break
        versucht += 1
        try:
            sr, d = lade_wav(pfad, fenster_s=args.fenster)
            pre = run_pre_analysis(audio_native=d, sr_native=sr, file_path=str(pfad), store_in_bridge_cache=True)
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
            wo = meta.get("wohlklang_ordnung")
            woe = meta.get("wohlklang_ordnung_enforcement")
            violiert, rollback = measured_order_state(wo, woe)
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
                "input_frames": d.shape[-1],
                "input_channels": 1 if d.ndim == 1 else d.shape[0],
            }
            with ausgang.open("a", encoding="utf-8") as f:
                f.write(json.dumps(zeile, ensure_ascii=False) + "\n")
            fertig.add(stamm)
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
            fehlgeschlagen += 1
            logger.exception("Sweep: Titel %s fehlgeschlagen (%s) — Messnachweis bleibt offen", stamm, exc)
    print(
        f"SWEEP_DONE: {verletzungen} Verletzungen, {rollbacks} vollständige Rollbacks "
        f"auf {len(fertig)}/{len(auswahl)} gemessenen Titeln; {fehlgeschlagen} fehlgeschlagen",
        flush=True,
    )
    return int(bool(fehlgeschlagen or verletzungen or rollbacks or len(fertig) != len(auswahl)))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
