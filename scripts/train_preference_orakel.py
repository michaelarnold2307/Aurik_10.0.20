#!/usr/bin/env python3
"""Preference-Orakel (F15/D-K4-11) — Bradley-Terry auf MuQ-MuLan-Embeddings.

Zweck: D-K4-9 ist seit 2026-12-05 mit n=30 MUSHRA-Urteilen geschlossen
(`2026-11-28_ohr_urteile_mushra150.json`, 149 A/B-Paare, Blind-Design) —
damit ist die daten-blockierte Lücke D-K4-11 („musik-spezifisches
Preference-/Ranking-Orakel auf Hör-Labels“) entsperrt. Dieses Skript liefert
den ERSTBELEG: ein linearer Bradley-Terry-Kopf auf der Differenz der
MuQ-MuLan-Embeddings (1024-d, `plugins/muq_plugin.extract_embedding`) gegen
die MOS-Proxy-Baseline (`plugins/musik_mos_plugin`, zertifiziert
Spearman 0,95).

Gate (D-K4-11): Übereinstimmung mit den gehörten Präferenzen >= MOS-Proxy.
Rolle bleibt skalierbarer Vorfilter — die Hör-Instanz ist finale
GO/NO-GO-Autorität (Hörordnung: Metriken sind Zeugen).

Methodik:
  * Leave-Song-out-Kreuzvalidierung (GroupKFold über Titel) — kein
    Titel-Leak zwischen Train und Test.
  * L2-regularisierte logistische Regression (sklearn, L-BFGS,
    deterministisch) auf (emb_A − emb_B); Klasse 1 = Wahl A.
  * Baseline: argmax(musik_mos(A), musik_mos(B)).
  * Bericht: Accuracy je Fold, Mittelwert, Konfidenz via Binomial-Streuung
    der Folds (honest, kein Signifikanz-Overclaim).

CPU-only (`AURIK_FORCE_CPU=1` VOR den backend-Importen), deterministisch,
research-only — kein Flag-Flip, keine Produktionsänderung.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
URTEILE = REPO_ROOT / "docs" / "reports" / "current" / "2026-11-28_ohr_urteile_mushra150.json"
OUT_JSON = REPO_ROOT / "docs" / "reports" / "current" / "2026-12-05_preference_orakel_befund.json"
EMB_CACHE = Path("/tmp/aurik_pref_emb_cache.jsonl")

logger = logging.getLogger(__name__)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _setze_env() -> None:
    import os

    os.environ.setdefault("AURIK_FORCE_CPU", "1")
    # §2.26-5-s-Guard: CPU-ML-Inferenz braucht das explizite Opt-in —
    # research-only-Messung, kein Produktionspfad.
    os.environ.setdefault("AURIK_MUQ_CPU", "1")


def _sha256(pfad: Path) -> str:
    h = hashlib.sha256()
    with open(pfad, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _lade_emb_cache() -> dict[str, list[float]]:
    cache: dict[str, list[float]] = {}
    if EMB_CACHE.is_file():
        for line in EMB_CACHE.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            eintrag = json.loads(line)
            cache[eintrag["key"]] = eintrag["emb"]
    return cache


def _speichere_emb(key: str, emb: list[float]) -> None:
    with open(EMB_CACHE, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"key": key, "emb": emb}) + "\n")


def _embedding_fuer(pfad: Path) -> np.ndarray | None:
    """MuQ-MuLan-Embedding (1024-d) mit sha256-Keyed Cache in /tmp."""
    import soundfile as sf

    from plugins.muq_plugin import extract_embedding

    key = f"{pfad.name}:{_sha256(pfad)}"
    cache = _lade_emb_cache()
    if key in cache:
        return np.asarray(cache[key], dtype=np.float32)
    y, sr = sf.read(str(pfad), always_2d=True)
    audio = np.ascontiguousarray(y.T.astype(np.float32))  # (C, N) — Stereo-Invariante
    emb = extract_embedding(audio, sr)
    if emb is None:
        return None
    arr = np.asarray(emb, dtype=np.float32).reshape(-1)
    _speichere_emb(key, arr.tolist())
    return arr


def _mos_fuer(pfad: Path) -> float | None:
    import soundfile as sf

    from scripts.perzeptive_schranke import mos_volltitel_median

    y, sr = sf.read(str(pfad), always_2d=True)
    audio = np.ascontiguousarray(y.T.astype(np.float32))
    # D-K3-161-Auflage (chunked Median, 0,68-s-Fenster/Hop 0,34 s):
    # estimate_mos liest nur 32768 Samples — der titelweite Fenster-Median
    # ist die einzige Quelle, kein zweiter Messcode.
    return mos_volltitel_median(audio, sr)


def _titel_aus(pfad: str) -> str:
    name = Path(pfad).name
    # D-K4-11 Überführungen (2026-12-10): Segment-Dateien tragen die Muster
    # aime_t<track>__<fenster>.wav bzw. odaq_<trial>__<system>.wav — GroupKFold
    # gruppiert über TRACK/TRIAL (ex-ante-Holdout gegen Content-Leckage),
    # nicht über das Fenster.
    if name.startswith(("aime_t", "odaq_")) and "__" in name:
        return name.split("__", 1)[0]
    for variante in ("__bandlimit", "__rausch", "__saettigung"):
        if name.endswith(f"{variante}.wav"):
            return name[: -len(f"{variante}.wav")]
    return name


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--urteile", default=str(URTEILE))
    ap.add_argument("--ausgang", default=str(OUT_JSON))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--ohne-baseline", action="store_true", help="MOS-Proxy-Baseline überspringen (schneller)")
    ap.add_argument(
        "--baseline-max-paare",
        type=int,
        default=0,
        help="Baseline nur auf den ersten N Paaren messen (0 = alle; "
        "deterministisches Subset — die musik_mos-Baseline kostet ~15 chunked-"
        "estimate_mos-Aufrufe je Paar und würde auf 7.788 Paaren ~1 Tag CPU "
        "brauchen; N=1000 reicht für ±3 Pp Genauigkeit der Gate-Aussage)",
    )
    args = ap.parse_args(argv)

    _setze_env()

    rohdaten = json.loads(Path(args.urteile).read_text(encoding="utf-8"))
    paare: list[dict] = []
    for p in rohdaten["pairs"]:
        a, b = Path(p["a"]), Path(p["b"])
        if not a.is_file() or not b.is_file():
            logger.warning("Paar übersprungen (Datei fehlt): %s", a.name)
            continue
        paare.append({"a": a, "b": b, "wahl_a": p["choice"] == "A", "titel": _titel_aus(str(a))})

    if len(paare) < 20:
        logger.error("Zu wenige Paare (%d)", len(paare))
        return 2

    logger.info("Embeddings für %d Paare extrahieren …", len(paare))
    X: list[np.ndarray] = []
    y_wahl: list[int] = []
    fehl_emb = 0
    for p in paare:
        ea = _embedding_fuer(p["a"])
        eb = _embedding_fuer(p["b"])
        if ea is None or eb is None or ea.shape != eb.shape:
            fehl_emb += 1
            continue
        X.append(ea - eb)
        y_wahl.append(1 if p["wahl_a"] else 0)
    X_mat = np.stack(X).astype(np.float64)
    y_arr = np.asarray(y_wahl)
    logger.info("Embeddings fertig: %d Paare nutzbar (%d ohne Embedding)", len(X_mat), fehl_emb)

    # D-K4-11 Schritt 1 (2026-12-09): Anti-Entartungs-Guard (fail-closed).
    # Der Erstbeleg (88 % A) war ein richtungsfester Paarsatz — ein Satz, in
    # dem eine Seite > 70 % gewinnt, trägt kein Präferenz-Signal.
    if len(y_arr) >= 10:
        mehrheits_anteil = max(float(np.mean(y_arr)), 1.0 - float(np.mean(y_arr)))
        if mehrheits_anteil > 0.70:
            logger.error(
                "Paarsatz entartet: Mehrheits-Gewinner %.1f %% > 70 %% — "
                "Seiten-Randomisierung im Manifest + balancierte Rollen nötig "
                "(D-K4-11, scripts/erstelle_balancierte_pref_paare.py). Abbruch.",
                mehrheits_anteil * 100.0,
            )
            return 3

    # --- Baseline: MOS-Proxy (zertifiziert) --------------------------------
    baseline_acc: float | None = None
    baseline_n = 0
    baseline_pool = paare[: len(y_wahl)]
    if args.baseline_max_paare and len(baseline_pool) > args.baseline_max_paare:
        # Deterministisches Subset (Manifest-Reihenfolge — §G5 (GEBOTE.md), kein RNG):
        # die Baseline ist nur die Vergleichsschranke für das Gate, kein
        # Trainingsziel; ±3 Pp Genauigkeit bei N=1000 genügt.
        baseline_pool = baseline_pool[: args.baseline_max_paare]
    if not args.ohne_baseline:
        richtig = 0
        n = 0
        for p in baseline_pool:
            mos_a = _mos_fuer(p["a"])
            mos_b = _mos_fuer(p["b"])
            if mos_a is None or mos_b is None or mos_a == mos_b:
                continue
            n += 1
            if (mos_a > mos_b) == p["wahl_a"]:
                richtig += 1
        baseline_n = n
        baseline_acc = round(richtig / n, 4) if n else None
        logger.info("Baseline musik_mos: %d/%d = %.3f", richtig, n, baseline_acc or 0.0)

    # --- Bradley-Terry-Kopf (logistische Regression auf Differenz) ---------
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold

    titel = np.asarray([p["titel"] for p in paare[: len(y_wahl)]])
    gkf = GroupKFold(n_splits=args.folds)
    fold_accs: list[float] = []
    fold_briers: list[float] = []
    for fold, (tr, te) in enumerate(gkf.split(X_mat, y_arr, groups=titel)):
        modell = LogisticRegression(penalty="l2", C=1.0, solver="lbfgs", max_iter=2000, tol=1e-6, random_state=42)
        modell.fit(X_mat[tr], y_arr[tr])
        fold_accs.append(float(modell.score(X_mat[te], y_arr[te])))
        # D-K4-11-Design-Auflage (2026-12-09): Brier-Score je Fold —
        # Kalibrierungs-Maß statt reiner Accuracy (lbfgs-proba, kein Platt-Fit
        # nötig; Platt/Isotonic bleibt als spätere Option bei mangelhafter
        # Kalibrierung).
        y_prob = modell.predict_proba(X_mat[te])[:, 1]
        fold_briers.append(float(np.mean((y_prob - y_arr[te]) ** 2)))

    mean_acc = float(np.mean(fold_accs))
    se_acc = float(np.std(fold_accs, ddof=1) / math.sqrt(len(fold_accs))) if len(fold_accs) > 1 else 0.0
    brier_mean = float(np.mean(fold_briers))

    # Mehrheits-Baseline je Fold (trivialer „immer A“-Prädiktor) — ehrliche
    # Untergrenze: Ein A-verzerrter Datensatz macht Accuracy sonst wertlos
    # (Befund 2026-12-05: 149 Paare, 87,9 % A).
    maj_accs: list[float] = []
    maj_briers: list[float] = []
    for tr, te in gkf.split(X_mat, y_arr, groups=titel):
        mehrheit = int(np.mean(y_arr[tr]) >= 0.5)
        maj_accs.append(float(np.mean(y_arr[te] == mehrheit)))
        maj_briers.append(float(np.mean((np.full_like(y_arr[te], mehrheit, dtype=np.float64) - y_arr[te]) ** 2)))
    maj_mean = float(np.mean(maj_accs))
    maj_brier_mean = float(np.mean(maj_briers))

    out = {
        "schema": "aurik.preference_orakel/1",
        "datum": "2026-12-05",
        "zweck": "D-K4-11 (F15) Erstbeleg: Bradley-Terry auf MuQ-MuLan vs. MOS-Proxy",
        "daten": {
            "urteile": str(URTEILE),
            "paare": len(paare),
            "paare_mit_embedding": int(len(X_mat)),
            "paare_ohne_embedding": fehl_emb,
            "wahl_a_anteil": round(float(np.mean(y_arr)), 4),
        },
        "baseline_mos_proxy": {"n": baseline_n, "accuracy": baseline_acc, "max_paare": args.baseline_max_paare},
        "baseline_mehrheit_cv": {
            "folds": args.folds,
            "fold_accuracies": [round(a, 4) for a in maj_accs],
            "mean_accuracy": round(maj_mean, 4),
            "brier_mean": round(maj_brier_mean, 4),
        },
        "bradley_terry_cv": {
            "folds": args.folds,
            "fold_accuracies": [round(a, 4) for a in fold_accs],
            "mean_accuracy": round(mean_acc, 4),
            "se_accuracy": round(se_acc, 4),
            "brier_mean": round(brier_mean, 4),
        },
        "gate": {
            "kriterium": (
                "Uebereinstimmung mit gehoerten Praeferenzen >= MOS-Proxy "
                "UND > Mehrheits-Baseline + 0,05 UND Brier <= Mehrheits-Brier "
                "(D-K4-11, ehrliche Untergrenze inkl. Kalibrierungs-Maß)"
            ),
            "erfuellt": bool(
                baseline_acc is not None
                and mean_acc >= baseline_acc
                and mean_acc > maj_mean + 0.05
                and brier_mean <= maj_brier_mean
            ),
            "hinweis": (
                "Erstbeleg auf n≈149 Paaren; A-Verzerrung macht die "
                "Mehrheits-Baseline zur Pflicht-Hürde. Belastbarkeits-Schwelle "
                "und Rollout bleiben §4/Hör-Instanz — das Orakel ist "
                "Vorfilter, kein Entscheider (Hörordnung: Metriken sind Zeugen)."
            ),
        },
    }
    Path(args.ausgang).parent.mkdir(parents=True, exist_ok=True)
    with open(args.ausgang, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    logger.info(
        "Beleg: %s (BT mean_acc=%.3f, Proxy=%.3f, Mehrheit=%.3f)",
        args.ausgang,
        mean_acc,
        baseline_acc or 0.0,
        maj_mean,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
