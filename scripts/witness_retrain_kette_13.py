#!/usr/bin/env python3
"""§0b / D-K3-154: Serielle Witness-Re-Train-Kette (13 Klassen, Variante C).

Auflagen aus D-K3-154 (2026-12-09, GPU-Plan):
- C3: strikt seriell NACH Sweep-Ende; Start nur wenn `free -g` ≥ 12 GB und
  kein Wohlklang-Sweep läuft (fail-closed am Start UND vor jeder Klasse).
- C1: Kanon-Backups müssen existieren (`models/witness_kanon_backup_20261210/`,
  SHA256SUMS) — sonst Abbruch (der Kanonpfad ist in 20 Produktionsmodulen
  hartkodiert).
- Je Klasse: Baseline-Gate (I6) → Train (30 Epochen, cuda, q-Ziel 1.0,
  nw-min 0.95, mos-delta-min 0.0) → **§4-STOPP**: die Kette wartet auf das
  menschliche Kurzabnahme-Verdikt `models/witness_<klasse>/verdikt_par4.json`
  (`{"freigegeben": true|false}`) — ohne Verdikt wird die Klasse ÜBERSPRUNGEN
  mit klarer Anweisung → volles Re-Gate (--max-regionen 200 --mos) nur nach
  Freigabe → Register-Buchung bleibt MENSCHLICH (Hinweis wird gedruckt).
- §III.9 gilt nicht (natives Torch-Training, kein ONNX-EP-Wechsel).

Nutzung: `.venv_rocm72/bin/python -B scripts/witness_retrain_kette_13.py
[--nur <klasse>] [--ab <klasse>]`
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
KLASSEN: tuple[str, ...] = (
    "compression_artifacts",
    "tape_head_clog",
    "dynamic_compression_excess",
    "phase_rotation",
    "sibilance",
    "transport_bump",
    "wow",
    "tape_head_level_dip",
    "jitter_artifacts",
    "dropout_head_contact",
    "dropouts",
    "dropout_oxide",
    "tape_splice_artifact",
)
BACKUP_DIR = REPO_ROOT / "models" / "witness_kanon_backup_20261210"
ROCM_PY = REPO_ROOT / ".venv_rocm72" / "bin" / "python"


def _ram_ok() -> bool:
    try:
        out = subprocess.run(["free", "-g"], capture_output=True, text=True, check=True, timeout=30).stdout
        zeile = [z for z in out.splitlines() if z.startswith("Mem:")]
        verfuegbar = int(zeile[0].split()[6])
        return verfuegbar >= 12
    except Exception:
        return False


def _sweep_laeuft() -> bool:
    r = subprocess.run(["pgrep", "-f", "wohlklang_ordnungs_sweep"], capture_output=True, timeout=30)
    return r.returncode == 0


def _vorab_checks(klasse: str) -> bool:
    backup = BACKUP_DIR / f"{klasse}_witness.pt.bak"
    if not backup.is_file():
        print(f"FATAL C1: Kanon-Backup fehlt für {klasse} ({backup}) — Abbruch.")
        return False
    if _sweep_laeuft():
        print("FATAL C3: Wohlklang-Sweep läuft — Abbruch (strikt seriell NACH Sweep-Ende).")
        return False
    if not _ram_ok():
        print("FATAL C3: weniger als 12 GB RAM verfügbar — Abbruch.")
        return False
    return True


def _verdikt(klasse: str) -> dict | None:
    pfad = REPO_ROOT / "models" / f"witness_{klasse}" / "verdikt_par4.json"
    if not pfad.is_file():
        return None
    try:
        return json.loads(pfad.read_text(encoding="utf-8"))
    except Exception:
        return None


def _laeufe(klasse: str, schritt: list[str], zeitlimit_s: int) -> tuple[int, str]:
    try:
        r = subprocess.run(
            schritt,
            capture_output=True,
            text=True,
            timeout=zeitlimit_s,
            cwd=str(REPO_ROOT),
        )
        return r.returncode, (r.stdout + r.stderr)[-2000:]
    except subprocess.TimeoutExpired as exc:
        return 124, f"Timeout nach {zeitlimit_s}s: {exc}"
    except Exception as exc:
        return 125, f"Fehler: {exc}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--nur", type=str, default="", help="nur diese eine Klasse")
    ap.add_argument("--ab", type=str, default="", help="ab dieser Klasse fortsetzen")
    args = ap.parse_args(argv)

    klassen = list(KLASSEN)
    if args.ab:
        klassen = klassen[klassen.index(args.ab) :]
    if args.nur:
        klassen = [args.nur]

    if not ROCM_PY.is_file():
        print(f"FATAL: ROCm-Venv fehlt ({ROCM_PY}) — Abbruch.")
        return 2
    if not _ram_ok():
        print("FATAL C3: Start verweigert (RAM < 12 GB).")
        return 3

    for klasse in klassen:
        print(f"\n=== KLASSE {klasse} ===", flush=True)
        if not _vorab_checks(klasse):
            return 4

        verdikt = _verdikt(klasse)
        if verdikt is not None and not verdikt.get("freigegeben", False):
            print(f"§4-Verdikt liegt vor und ist NEGATIV — {klasse} übersprungen (Kanon bleibt).")
            continue

        # Schritt 1: Baseline-Gate des Bestands-Kopfs (I6)
        print(f"[{klasse}] Baseline-Gate (I6)…", flush=True)
        rc, log = _laeufe(
            klasse,
            [
                str(ROCM_PY),
                "-B",
                "scripts/verify_witness_kopf_gate.py",
                "--kanal",
                klasse,
                "--max-regionen",
                "60",
            ],
            3600,
        )
        if rc not in (0, 3):
            print(f"[{klasse}] Baseline-Gate rc={rc} — Log-Ende:\n{log[-800:]}")
            print(f"[{klasse}] ABBRUCH vor Training (Baseline-Gate nicht sauber).")
            return 5

        # Schritt 2: Training (30 Epochen, Variante C)
        print(f"[{klasse}] Training (30 Epochen, cuda, mos-delta-min 0.0)…", flush=True)
        rc, log = _laeufe(
            klasse,
            [
                str(ROCM_PY),
                "-B",
                "scripts/train_witness_kopf.py",
                "--kanal",
                klasse,
                "--epochen",
                "30",
                "--device",
                "cuda",
                "--q-ziel",
                "1.0",
                "--nw-min",
                "0.95",
                "--mos-delta-min",
                "0.0",
            ],
            6 * 3600,
        )
        if rc not in (0, 75):
            print(f"[{klasse}] Training rc={rc} — Log-Ende:\n{log[-800:]}")
            print(f"[{klasse}] ABBRUCH — Training fehlgeschlagen.")
            return 6

        # Schritt 3: §4-STOPP (menschliche Kurzabnahme)
        if _verdikt(klasse) is None:
            print(
                f"\n[§4-STOPP {klasse}] Training fertig. Bitte Kurzabnahme durchführen und\n"
                f"  Verdikt ablegen als models/witness_{klasse}/verdikt_par4.json\n"
                f"  ({{'freigegeben': true|false}}). Ohne Freigabe überspringt die Kette die Klasse.\n"
                f"  Danach Kette erneut starten: --ab {klasse} (oder --nur {klasse}).\n",
                flush=True,
            )
            continue

        # Schritt 4: volles Re-Gate
        print(f"[{klasse}] Volles Re-Gate (--max-regionen 200 --mos)…", flush=True)
        rc, log = _laeufe(
            klasse,
            [
                str(ROCM_PY),
                "-B",
                "scripts/verify_witness_kopf_gate.py",
                "--kanal",
                klasse,
                "--max-regionen",
                "200",
                "--mos",
            ],
            7200,
        )
        print(f"[{klasse}] Re-Gate rc={rc} — Log-Ende:\n{log[-800:]}")
        print(
            f"[{klasse}] ERINNERUNG: Register-Buchung NUR nach menschlichem §4-Verdikt "
            f"(scripts/flag_freigabe.py) — nicht autonom."
        )

    print("\n=== KETTE ENDE ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
