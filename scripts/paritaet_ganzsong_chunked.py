#!/usr/bin/env python3
"""Ganzsong-/Chunked-Paritätsmessung — D-K3-150, §G5 (copilot-instructions.md).

Belegt die Pfad-Parität der beiden UV3-Verarbeitungsmodi auf EINEM Titel:

* Pfad A (Chunked): Default-Dispatch `_should_use_chunked_path` (Audio > 120 s,
  `unified_restorer_v3.py` §v10.720) — der Produktionspfad für Volltitel.
* Pfad B (Ganzsong): `AURIK_WHOLE_SONG=1` (RAM-Preflight §v10.746 kann ihn bei
  knappem RAM ehrlich auf Chunked zurückstufen — der Beleg protokolliert dann
  den tatsächlich genommenen Pfad über `chunks_completed`).

Jeder Lauf läuft in einem EIGENEN Kindprozess (D-K3-112-Muster: keine
In-Prozess-Zustandsleckage). Verglichen werden auf identischen Zeitfenstern
und identischem F0 (Protokoll D-K3-150: „denselben Titel, dieselbe Phase,
denselben F0, dieselben Zeitfenster“):

* PCM-Differenz (Anzahl abweichender Samples, max. Absolut-Delta),
* Phasen-Teilnahme (`phases_executed` als Menge und Liste),
* h5/h1 und HNR (`hnr_guard.compute_hnr`) an den festen Fenstern,
  Harmonik-Fingerabdruck mit fixem `f0_estimate_hz` (kein F0-Drift-Artefakt).

Report-only: keine Schwellen erzwungen, kein Flag-Flip, keine
Produktionsänderung. Beleg-Schema `aurik.paritaet_ganzsong_chunked/1`.
Deterministisch (§G5 (copilot-instructions.md): Seeds nur wo nötig, fest).

Die eigentlichen Messläufe sind GPU-/CPU-schwer und laufen NACH dem
Wohlklang-Systemnachweis-Sweep (Parallel-Last-Verbot, Handover §3).

Nutzung:
  python scripts/paritaet_ganzsong_chunked.py --datei <volltitel.wav> \
      --fenster 60.0 180.0 --f0 173.3 --ausgang docs/reports/current/beleg.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

WINDOW_S = 10.0
SCHEMA = "aurik.paritaet_ganzsong_chunked/1"


def _sha256_pcm(audio: np.ndarray) -> str:
    """SHA-256 über die float32-Bytes (kanonische PCM-Identität)."""
    return hashlib.sha256(np.ascontiguousarray(audio, dtype=np.float32).tobytes()).hexdigest()


def lade_wav(pfad: Path) -> tuple[int, np.ndarray]:
    """Lädt WAV; Stereo bleibt channels-first (C, N) — Layout-Invariante."""
    import soundfile as sf

    y, sr = sf.read(str(pfad), always_2d=True)
    audio = np.ascontiguousarray(y.T.astype(np.float32))  # (C, N)
    return int(sr), audio


def _fenster_aus_mitte(n: int, sr: int, mitte_s: float, fenster_s: float) -> tuple[int, int]:
    """Sample-Fenster um eine Titelmitte-Position (deterministisch, geklemmt)."""
    mitte = int(mitte_s * sr)
    halb = int(fenster_s * sr / 2)
    start = max(0, mitte - halb)
    end = min(n, start + int(fenster_s * sr))
    return start, end


def messe_metriken(audio: np.ndarray, sr: int, fenster: tuple[int, int], f0_hz: float) -> dict[str, float]:
    """h5/h1 (fixes F0) + HNR auf einem Fenster; Mono-Mittel bei Stereo."""
    from backend.core.dsp.hnr_guard import compute_hnr
    from backend.core.dsp.tube_harmonic_fingerprint import detect_tube_harmonic_fingerprint

    mono = audio[0] if audio.ndim == 2 else audio
    if audio.ndim == 2 and audio.shape[0] > 1:
        mono = np.mean(audio, axis=0).astype(np.float32)
    seg = mono[fenster[0] : fenster[1]].astype(np.float32)
    hnr = float(compute_hnr(seg, sr))
    profil = detect_tube_harmonic_fingerprint(seg, sr, f0_estimate_hz=f0_hz)
    if isinstance(profil, dict):
        h5 = float(profil.get("h5_ratio", float("nan")))
        h3 = float(profil.get("h3_ratio", float("nan")))
    else:
        h5 = float(getattr(profil, "h5_ratio", float("nan")))
        h3 = float(getattr(profil, "h3_ratio", float("nan")))
    return {"hnr_db": hnr, "h5h1": h5, "h3h1": h3}


def _inner_lauf(pfad: Path, ausgang_dir: Path, modus: str) -> dict[str, Any]:
    """Ein Verarbeitungslauf im Kindprozess; schreibt Ergebnis-Audio + JSON."""
    env = dict(os.environ)
    env.pop("AURIK_WHOLE_SONG", None)
    if modus == "ganzsong":
        env["AURIK_WHOLE_SONG"] = "1"
    code = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "import numpy as np\n"
        "from scripts.paritaet_ganzsong_chunked import lade_wav, _sha256_pcm\n"
        "from backend.api.bridge import get_aurik_denker_instance, normalize_user_mode, run_pre_analysis\n"
        "pfad = Path(sys.argv[1])\n"
        "out_audio = Path(sys.argv[2])\n"
        "sr, audio = lade_wav(pfad)\n"
        "pre = run_pre_analysis(audio_native=audio, sr_native=sr, file_path=str(pfad), store_in_bridge_cache=True)\n"
        "denker = get_aurik_denker_instance()\n"
        "result = denker.denke(audio, sr=sr, mode=normalize_user_mode('balanced'), no_rt_limit=True,\n"
        "    input_path=f'{pfad}#paritaet', output_path='', pre_analysis_result=pre)\n"
        "meta = dict(getattr(result, 'metadata', None) or {})\n"
        "out = np.asarray(result.audio, dtype=np.float32)\n"
        "if out.ndim == 2:\n"
        "    out = np.ascontiguousarray(out)\n"
        "import soundfile as sf\n"
        "sf.write(str(out_audio), out.T if out.ndim == 2 else out, sr)\n"
        "payload = {\n"
        "    'phases_executed': list(meta.get('phases_executed', [])),\n"
        "    'chunks_completed': int(meta.get('chunks_completed', 0)),\n"
        "    'pcm_sha256': _sha256_pcm(out),\n"
        "    'frames': int(out.shape[-1]),\n"
        "    'rollback_triggered': bool(getattr(result, 'rollback_triggered', False)),\n"
        "}\n"
        "sys.stdout.write(json.dumps(payload, ensure_ascii=False))\n"
    )
    out_audio = ausgang_dir / f"{pfad.stem}_{modus}.wav"
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code, str(pfad), str(out_audio)],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=8 * 3600,
        check=False,
    )
    if proc.returncode != 0:
        return {
            "modus": modus,
            "fehler": f"Exit {proc.returncode}",
            "stderr": proc.stderr[-2000:],
            "stdout": proc.stdout[-2000:],
        }
    try:
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        payload = {"modus": modus, "fehler": "kein JSON-Payload", "stdout": proc.stdout[-2000:]}
    payload["modus"] = modus
    payload["audio_pfad"] = str(out_audio)
    return payload


def vergleiche(
    lauf_a: dict[str, Any], lauf_b: dict[str, Any], a_audio: np.ndarray, b_audio: np.ndarray
) -> dict[str, Any]:
    """PCM-/Phasen-Vergleich der beiden Läufe."""
    n = min(a_audio.shape[-1], b_audio.shape[-1])
    diff = np.abs(a_audio[..., :n].astype(np.float64) - b_audio[..., :n].astype(np.float64))
    gleiche_laenge = a_audio.shape[-1] == b_audio.shape[-1]
    set_a = set(lauf_a.get("phases_executed", []))
    set_b = set(lauf_b.get("phases_executed", []))
    return {
        "frames_gleich": bool(gleiche_laenge),
        "frames_a": int(a_audio.shape[-1]),
        "frames_b": int(b_audio.shape[-1]),
        "abweichende_samples": int(np.count_nonzero(diff > 1e-7)),
        "max_abs_delta": float(diff.max()) if diff.size else float("nan"),
        "mean_abs_delta": float(diff.mean()) if diff.size else float("nan"),
        "phasen_gleich": set_a == set_b,
        "nur_in_a": sorted(set_a - set_b),
        "nur_in_b": sorted(set_b - set_a),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--datei", required=True)
    ap.add_argument("--fenster", type=float, nargs="+", default=[60.0, 180.0])
    ap.add_argument("--f0", type=float, required=True, help="Fester F0-Anker in Hz (D-K3-150-Protokoll)")
    ap.add_argument("--ausgang", default=str(ROOT / "docs" / "reports" / "current" / "paritaet_ganzsong_chunked.json"))
    ap.add_argument("--fenster-breite", type=float, default=WINDOW_S)
    args = ap.parse_args(argv)

    pfad = Path(args.datei).resolve()
    if not pfad.is_file():
        print(f"FEHLER: Eingabe fehlt: {pfad}")
        return 2

    sr, audio = lade_wav(pfad)
    if audio.shape[-1] / max(sr, 1) <= 120.0:
        print(
            "FEHLER: Titel ist <= 120 s — der Chunked-Dispatch greift nur über 120 s "
            "(§v10.720 (copilot-instructions.md)); Paritätsvergleich braucht einen Volltitel."
        )
        return 2

    ausgang = Path(args.ausgang)
    ausgang.parent.mkdir(parents=True, exist_ok=True)
    audio_dir = ausgang.parent / "paritaet_audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    lauf_a = _inner_lauf(pfad, audio_dir, "chunked")
    lauf_b = _inner_lauf(pfad, audio_dir, "ganzsong")

    pfad_a = Path(lauf_a.get("audio_pfad", "")) if lauf_a.get("audio_pfad") else None
    pfad_b = Path(lauf_b.get("audio_pfad", "")) if lauf_b.get("audio_pfad") else None
    _, a_audio = lade_wav(pfad_a) if pfad_a and pfad_a.is_file() else (sr, np.zeros_like(audio))
    _, b_audio = lade_wav(pfad_b) if pfad_b and pfad_b.is_file() else (sr, np.zeros_like(audio))

    metriken: dict[str, Any] = {}
    for mitte in args.fenster:
        fenster = _fenster_aus_mitte(audio.shape[-1], sr, mitte, args.fenster_breite)
        metriken[f"fenster_{mitte:.1f}s"] = {
            "a": messe_metriken(a_audio, sr, fenster, args.f0),
            "b": messe_metriken(b_audio, sr, fenster, args.f0),
        }

    beleg = {
        "schema": SCHEMA,
        "zweck": "D-K3-150: Ganzsong-/Chunked-Parität auf einem Volltitel (§v10.720-Dispatch)",
        "eingabe": {"datei": str(pfad), "sr": sr, "frames": int(audio.shape[-1]), "pcm_sha256": _sha256_pcm(audio)},
        "f0_anker_hz": args.f0,
        "lauf_chunked": lauf_a,
        "lauf_ganzsong": lauf_b,
        "vergleich": vergleiche(lauf_a, lauf_b, a_audio, b_audio),
        "metriken": metriken,
        "hinweis": (
            "Report-only: keine Schwellen erzwungen. chunks_completed > 0 = Chunked-Pfad tatsächlich genommen; "
            "fehlend/0 = Ganzsong. RAM-Preflight (§v10.746) kann den Ganzsong-Lauf ehrlich zurückstufen."
        ),
    }
    with ausgang.open("w", encoding="utf-8") as f:
        json.dump(beleg, f, ensure_ascii=False, indent=1)
    print(f"Beleg: {ausgang}")
    print(
        f"chunked: phasen={len(lauf_a.get('phases_executed', []))} chunks={lauf_a.get('chunks_completed')} "
        f"| ganzsong: phasen={len(lauf_b.get('phases_executed', []))} chunks={lauf_b.get('chunks_completed')}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
