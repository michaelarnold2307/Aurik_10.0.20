#!/usr/bin/env python3
"""B3 adaptiver Stärke-Optimizer — findet den optimalen global_scalar pro Song.

Statt binaerem AN/AUS (B3-Stufenmessung) sucht dieser Optimierer per Binärsuche
den hoechsten global_scalar ∈ [0.50, 1.50], bei dem Never-Worsen erfuellt ist.
Ergebnis: pro Song und Kandidat eine empfohlene Stärke fuer die §4-Hoer-Validierung.

Aufruf:
    nice -n 15 python3 -B scripts/b3_adaptive_strength.py \
        --stage M4-Material --clips 3 --seed 42

Erfolgskriterium (D-K3-110/D-K3-111):
    Nie Never-Worsen verletzen. Maximale Wirkung bei konformer Stärke.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

log = logging.getLogger(__name__)

# Never-worsen-Toleranz (Audibility-Stufe) — eine Quelle: wohlklang_zeuge
from backend.core.dsp.wohlklang_zeuge import JND_TOLERANZ

# global_scalar-Bereich [RELEASE_MUST] Lücke-G-Fix v10.0.0
GS_MIN = 0.50
GS_MAX = 1.50
GS_START = 1.0

# Binärsuche: Genauigkeit 0.01, max 7 Iterationen (2^-7 ≈ 0.008)
GS_TOLERANCE = 0.01
MAX_ITERATIONS = 7

SCHALTER_MAPPING: dict[str, tuple[str, str]] = {
    "W-1": ("plugins.bigvgan_v2_plugin", "BIGVGAN_V2_HR_ACTIVATED"),
    "W-2": ("backend.core.music_model_flags", "use_scnet_music"),
    "W-3": ("backend.core.music_model_flags", "use_sgmse_musik"),
    "W-4": ("backend.core.music_model_flags", "use_mp_senet_musik"),
    "W-5": ("backend.core.music_model_flags", "use_df_musik"),
    "W-6": ("backend.core.music_model_flags", "use_miipher_dit"),
    "W-7": ("backend.core.music_model_flags", "use_harmonic_inpainting"),
    "A-1": ("backend.core.music_model_flags", "use_audibility_budget"),
    "M12-WF4": ("backend.core.music_model_flags", "use_wf4_warp_head"),
    "M12-TPV2": ("backend.core.music_model_flags", "use_tp_v2_phase"),
    "M4-Material": ("backend.core.music_model_flags", "use_material_crnn"),
    "M4-ERA": ("backend.core.music_model_flags", "use_era_crnn"),
    "M4-Defekt": ("backend.core.music_model_flags", "use_defect_crnn"),
    "M4-Loudness": ("backend.core.music_model_flags", "use_loudness_net"),
    "M5-vocos": ("backend.core.music_model_flags", "use_vocos_vocoder"),
    "W-2b": ("backend.core.music_model_flags", "use_scnet_enhanced"),
}


def _schalter_setzen(name: str, wert: object) -> None:
    """Setzt den Schalter fuer eine Stufe (Flag-Flip)."""
    modul_name, attr_name = SCHALTER_MAPPING[name]
    modul = __import__(modul_name, fromlist=[attr_name])
    setattr(modul, attr_name, wert)


def _global_scalar_setzen(wert: float) -> None:
    """Setzt den global_scalar fuer die naechste Restore-Messung.

    Monkey-Patch auf _compute_global_scalar in song_calibration_profile,
    damit die Binärsuche die Stärke gezielt variieren kann.
    Bereich [0.50, 1.50] wird erzwungen (Lücke-G-Fix v10.0.0).
    """
    clipped = float(np.clip(wert, GS_MIN, GS_MAX))
    import backend.core.song_calibration_profile as _scp

    def _override(restorability_score, input_snr_db, max_defect_severity):
        return clipped

    _scp._compute_global_scalar = _override


def _restore_fenster(audio: np.ndarray, sr: int) -> tuple[np.ndarray, dict, dict]:
    """Fuehrt eine Restore-Messung auf einem Fenster durch."""
    from backend.core.unified_restorer_v3 import UnifiedRestorerV3

    restorer = UnifiedRestorerV3()
    ergebnis = restorer.restore(audio, sample_rate=sr, mode="fast", ml_runtime_budget_s=2.0)
    a = np.asarray(ergebnis.audio, dtype=np.float32)
    if a.ndim == 2 and a.shape[0] <= 8 and a.shape[-1] > 8:
        a = a.T
    if a.ndim == 2:
        a = a.mean(axis=1)
    meta = dict(getattr(ergebnis, "metadata", {}) or {})
    return a, {}, meta


def _bewerte(audio: np.ndarray, sr: int) -> tuple[float, float]:
    """(musik_mos, defektlast) — beide Metriken sind richtungszertifiziert."""
    from plugins.musik_mos_plugin import get_musik_mos
    from scripts.quality_metric_direction_gate import _defektlast

    return float(get_musik_mos().estimate_mos(audio, sr).mos), _defektlast(audio, sr)


def _never_worsen_pruefen(
    mos_an: list[float],
    mos_aus: list[float],
    last_an: list[float],
    last_aus: list[float],
) -> tuple[bool, float, float]:
    """Prueft Never-Worsen: keine Metrik je Fenster signifikant schlechter.

    Returns:
        (never_worsen, delta_mos_mean, delta_last_mean)
    """
    deltas_mos = [a - b for a, b in zip(mos_an, mos_aus)]
    deltas_last = [a - b for a, b in zip(last_an, last_aus)]

    mean_dm = sum(deltas_mos) / len(deltas_mos) if deltas_mos else 0.0
    mean_dl = sum(deltas_last) / len(deltas_last) if deltas_last else 0.0

    # Never-Worsen: keine Metrik signifikant schlechter
    # MOS darf nicht sinken, Defektlast darf nicht steigen (ueber JND_TOLERANZ)
    nw = all(dm >= -JND_TOLERANZ for dm in deltas_mos) and all(dl <= JND_TOLERANZ for dl in deltas_last)

    return nw, mean_dm, mean_dl


def staerke_messen(
    name: str,
    fenster: list[tuple[str, np.ndarray, int]],
    gs: float,
    seed: int,
) -> dict:
    """Misst eine Stärkestufe blind: AN bei gegebenem global_scalar vs. AUS."""
    rng = random.Random(f"{seed}:{name}:{gs:.3f}")
    paare: list[dict] = []
    mos_an, mos_aus = [], []
    last_an, last_aus = [], []

    for i, (clip, audio, sr) in enumerate(fenster):
        # AUS-Messung (Referenz)
        _schalter_setzen(name, False)
        _global_scalar_setzen(1.0)  # Referenz bei Standard-Stärke
        aus_audio, _, _ = _restore_fenster(audio, sr)
        mos_a, last_a = _bewerte(aus_audio, sr)

        # AN-Messung bei gewaehlter Stärke
        _schalter_setzen(name, True)
        _global_scalar_setzen(gs)
        an_audio, _, meta_an = _restore_fenster(audio, sr)
        mos_b, last_b = _bewerte(an_audio, sr)

        mos_an.append(mos_b)
        mos_aus.append(mos_a)
        last_an.append(last_b)
        last_aus.append(last_a)

        paare.append(
            {
                "clip": clip,
                "mos_an": mos_b,
                "mos_aus": mos_a,
                "last_an": last_b,
                "last_aus": last_a,
            }
        )

    nw, mean_dm, mean_dl = _never_worsen_pruefen(mos_an, mos_aus, last_an, last_aus)

    return {
        "staerke": gs,
        "never_worsen": nw,
        "delta_mos_mean": mean_dm,
        "delta_last_mean": mean_dl,
        "paare": paare,
        "n_fenster": len(fenster),
    }


def binäre_suche(
    name: str,
    fenster: list[tuple[str, np.ndarray, int]],
    seed: int,
) -> dict:
    """Findet den hoechsten global_scalar, bei dem Never-Worsen erfuellt ist.

    Binärsuche ueber [GS_MIN, GS_MAX]. Start bei GS_START.
    """
    log.info("B3 adaptiver Optimierer: %s — Binärsuche über [%.2f, %.2f]", name, GS_MIN, GS_MAX)

    lo, hi = GS_MIN, GS_MAX
    best_gs = GS_MIN  # Konservativster Wert
    best_ergebnis = None
    history = []

    for iteration in range(MAX_ITERATIONS):
        gs = (lo + hi) / 2.0
        log.info("  Iteration %d: gs=%.3f (lo=%.3f hi=%.3f)", iteration + 1, gs, lo, hi)

        ergebnis = staerke_messen(name, fenster, gs, seed)
        history.append(ergebnis)

        if ergebnis["never_worsen"]:
            best_gs = gs
            best_ergebnis = ergebnis
            lo = gs  # Höher versuchen
            log.info(
                "    ✓ Never-Worsen erfüllt (ΔMOS=%.4f ΔDL=%.4f) → höher suchen",
                ergebnis["delta_mos_mean"],
                ergebnis["delta_last_mean"],
            )
        else:
            hi = gs  # Niedriger versuchen
            log.info(
                "    ✗ Never-Worsen verletzt (ΔMOS=%.4f ΔDL=%.4f) → niedriger suchen",
                ergebnis["delta_mos_mean"],
                ergebnis["delta_last_mean"],
            )

        if hi - lo < GS_TOLERANCE:
            log.info("  Konvergiert nach %d Iterationen (Toleranz %.3f)", iteration + 1, GS_TOLERANCE)
            break

    # Finale Messung beim besten Wert
    if best_ergebnis is None:
        best_gs = GS_MIN
        best_ergebnis = staerke_messen(name, fenster, GS_MIN, seed)

    return {
        "stage": name,
        "optimal_gs": best_gs,
        "never_worsen": best_ergebnis["never_worsen"],
        "delta_mos_mean": best_ergebnis["delta_mos_mean"],
        "delta_last_mean": best_ergebnis["delta_last_mean"],
        "n_fenster": best_ergebnis["n_fenster"],
        "history": history,
        "konvergiert": len(history) < MAX_ITERATIONS,
        "gs_min": GS_MIN,
        "gs_max": GS_MAX,
    }


def beschluss_schreiben(ergebnis: dict, out_dir: Path, seed: int) -> Path:
    """Schreibt den adaptiven Beschluss."""
    out_dir.mkdir(parents=True, exist_ok=True)
    name = ergebnis["stage"]
    ts = time.strftime("%Y%m%d_%H%M%S")
    path = out_dir / f"b3_adaptiv_{name}_{ts}.json"

    beschluss = {
        "schema": "aurik.adaptiver_staerke_beschluss/1",
        "stage": name,
        "optimal_gs": ergebnis["optimal_gs"],
        "never_worsen": ergebnis["never_worsen"],
        "delta_mos_mean": ergebnis["delta_mos_mean"],
        "delta_last_mean": ergebnis["delta_last_mean"],
        "n_fenster": ergebnis["n_fenster"],
        "konvergiert": ergebnis["konvergiert"],
        "seed": seed,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "gs_bereich": [ergebnis["gs_min"], ergebnis["gs_max"]],
        "empfehlung": (
            f"global_scalar={ergebnis['optimal_gs']:.3f} fuer {name} — "
            f"{'empfohlen' if ergebnis['never_worsen'] else 'NICHT empfohlen'} "
            f"(ΔMOS={ergebnis['delta_mos_mean']:+.4f}, ΔDL={ergebnis['delta_last_mean']:+.4f})"
        ),
    }

    path.write_text(json.dumps(beschluss, indent=2, ensure_ascii=False))
    log.info("Beschluss geschrieben: %s", path)
    return path


def _lade_fenster(clips: int, seed: int) -> list[tuple[str, np.ndarray, int]]:
    """Laedt Test-Fenster aus dem Beleg-Korpus (gleiche Quelle wie b3_stufenmessung)."""
    from scripts.release_candidate_pipeline import _existing_corpus, _load_clip

    fenster = []
    for eintrag in _existing_corpus()[:clips]:
        pfad = Path(eintrag["path"])
        for w_start in (0.0, 2.5, 5.0, 7.5):
            try:
                audio, sr = _load_clip(pfad, start_s=w_start, seconds=2.5)
            except ValueError:
                continue
            fenster.append((pfad.stem, np.asarray(audio, dtype=np.float32), int(sr)))
    return fenster


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="B3 adaptiver Stärke-Optimizer")
    parser.add_argument("--stage", required=True, help="Stufe (z.B. M4-Material)")
    parser.add_argument("--clips", type=int, default=3, help="Anzahl Test-Clips")
    parser.add_argument("--seed", type=int, default=42, help="Seed")
    parser.add_argument("--out", type=Path, default=Path("docs/reports/current"))
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")

    if args.stage not in SCHALTER_MAPPING:
        log.error("Unbekannte Stufe: %s (bekannt: %s)", args.stage, list(SCHALTER_MAPPING.keys()))
        return 2

    log.info("B3 adaptiver Stärke-Optimizer: stage=%s clips=%d seed=%d", args.stage, args.clips, args.seed)

    fenster = _lade_fenster(args.clips, args.seed)
    log.info("Fenster geladen: %d", len(fenster))

    ergebnis = binäre_suche(args.stage, fenster, args.seed)
    beschluss = beschluss_schreiben(ergebnis, args.out, args.seed)

    # Zusammenfassung
    print(f"\n{'=' * 60}")
    print(f"Adaptiver Stärke-Beschluss: {args.stage}")
    print(f"{'=' * 60}")
    print(f"Optimaler global_scalar: {ergebnis['optimal_gs']:.3f}")
    print(f"Never-Worsen: {'✓ erfüllt' if ergebnis['never_worsen'] else '✗ verletzt'}")
    print(f"ΔMOS: {ergebnis['delta_mos_mean']:+.4f}")
    print(f"ΔDefektlast: {ergebnis['delta_last_mean']:+.4f}")
    print(f"Konvergiert: {'ja' if ergebnis['konvergiert'] else 'nein'}")
    print(f"Beschluss: {beschluss}")

    return 0 if ergebnis["never_worsen"] else 1


if __name__ == "__main__":
    sys.exit(main())
