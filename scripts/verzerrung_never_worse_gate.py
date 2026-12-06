#!/usr/bin/env python3
"""Verzerrungs-Never-worse-Gate — D-K3-141 Schritt 2 (report-only).

Hintergrund: Die THD-Analyse (2026-12-05, `scripts/thd_quellmaterial_analyse.py`)
hat gemessen, dass die K3-Kette die Verzerrungs-Metriken des Schadensmaterials
praktisch nicht verbessert (HNR −1,70 → −1,55 dB) und in Einzelfällen ungerade
Harmonik erhöht (h5/h1 0,295 → 0,856). Dieses Werkzeug macht die Zielgröße
„Verzerrungs-Reduktion“ maschinell prüfbar: Für jedes Schaden→Restauriert-Paar
aus `data/schadens_proben/` werden die Deltas der Verzerrungs-Metriken
(HNR, h5/h1, Crest) gemessen und Never-worse-Verletzungen gezählt.

Never-worse-Kriterien (delta-basiert, Guard-Kalibrierung: Hard-Fail nur bei
Regression gegenüber dem Input):
  * HNR-Worsen:   ΔHNR = HNR(rest) − HNR(schaden) < −3,0 dB
                  (Repo-Norm `hnr_guard._HNR_DELTA_THRESHOLD_DB = 3.0`).
  * h5/h1-Ausreißer: ungerade-Harmonik-Anstieg über Median+3×MAD der
    Paarverteilung (keine erfundene absolute JND).
  * Crest-Verlust wird report-only geführt (keine harte Schwelle).

Der einzige „harte“ Zähler ist der HNR-Worsen (Repo-Schwelle). Alles andere
ist Evidenz. Das Skript ist report-only: kein Flag-Flip, keine
Produktionsänderung, Exit 0 bei Erfolg (Messfehler: Exit 2).

Deterministisch (§G5 (copilot-instructions.md)): Mess-Code wird aus
`thd_quellmaterial_analyse` wiederverwendet (eine Mess-Quelle,
§G9 (copilot-instructions.md)).
"""

from __future__ import annotations

import importlib.util
import json
import logging
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCHADEN_DIR = REPO_ROOT / "data" / "schadens_proben"
OUT_JSON = REPO_ROOT / "docs/reports/current/2026-12-05_verzerrung_never_worse_gate.json"

# Repo-Norm: backend/core/dsp/hnr_guard.py::_HNR_DELTA_THRESHOLD_DB
HNR_WORSEN_DB = 3.0
# Ausreißer-Faktor (robust, Median ± 3×MAD) für Δh5/h1
MAD_OUTLIER = 3.0

logger = logging.getLogger(__name__)


def _lade_thd_modul():
    """Lädt `scripts/thd_quellmaterial_analyse.py` als Modul (eine Mess-Quelle)."""
    pfad = REPO_ROOT / "scripts" / "thd_quellmaterial_analyse.py"
    spec = importlib.util.spec_from_file_location("thd_quellmaterial_analyse", pfad)
    modul = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(REPO_ROOT))
    spec.loader.exec_module(modul)
    return modul


def bewerte_paar(m_schaden: dict, m_restauriert: dict) -> dict:
    """Delta-Bewertung eines Schaden→Restauriert-Paares.

    Reine Logik ohne Audio-I/O — unit-testbar ohne Daten.
    """
    dhnr = float(m_restauriert["hnr_db_median"] - m_schaden["hnr_db_median"])
    dh5 = float(m_restauriert["h5_ratio_median"] - m_schaden["h5_ratio_median"])
    dcrest = float(m_restauriert["crest_db"] - m_schaden["crest_db"])
    return {
        "hnr_schaden": m_schaden["hnr_db_median"],
        "hnr_restauriert": m_restauriert["hnr_db_median"],
        "delta_hnr_db": round(dhnr, 3),
        "delta_h5h1": round(dh5, 4),
        "delta_crest_db": round(dcrest, 3),
        "hnr_worsen": bool(dhnr < -HNR_WORSEN_DB),
        "hnr_verbessert": bool(dhnr > HNR_WORSEN_DB),
    }


def _mad_ausreisser(werte: list[float], faktor: float = MAD_OUTLIER) -> list[bool]:
    arr = np.asarray(werte, dtype=np.float64)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    if mad <= 1e-12:
        return [False] * len(werte)
    return [bool(w > med + faktor * mad) for w in werte]


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    restauriert = sorted(SCHADEN_DIR.glob("*_restauriert.wav"))
    if not restauriert:
        logger.error("Keine *_restauriert.wav in %s", SCHADEN_DIR)
        return 2

    thd = _lade_thd_modul()
    paare: list[dict] = []
    fehlende: list[str] = []

    for rp in restauriert:
        bp = SCHADEN_DIR / rp.name.replace("_restauriert.wav", ".wav")
        if not bp.exists():
            fehlende.append(rp.name)
            continue
        m_s = thd._analyse_file(bp)
        if m_s is None or not m_s.get("segment_starts"):
            fehlende.append(rp.name)
            continue
        # Paar-Messung: restauriert an DENSELBEN Segment-Positionen wie der
        # Schaden (Vergleichbarkeit, §G5 (copilot-instructions.md)).
        m_r = thd._analyse_file(rp, segment_starts=m_s["segment_starts"])
        if m_r is None:
            fehlende.append(rp.name)
            continue
        bew = bewerte_paar(m_s, m_r)
        bew["paar"] = rp.name.replace("_restauriert.wav", "")
        paare.append(bew)
        logger.info(
            "%s dHNR=%+.2f dH5=%+.3f dCrest=%+.2f",
            bew["paar"],
            bew["delta_hnr_db"],
            bew["delta_h5h1"],
            bew["delta_crest_db"],
        )

    if not paare:
        logger.error("Kein Paar auswertbar (Fehler: %s)", fehlende)
        return 2

    h5_outlier = _mad_ausreisser([p["delta_h5h1"] for p in paare])
    for p, outlier in zip(paare, h5_outlier):
        p["h5h1_ausreisser"] = bool(outlier)

    n_hnr_worsen = sum(1 for p in paare if p["hnr_worsen"])
    n_hnr_besser = sum(1 for p in paare if p["hnr_verbessert"])
    n_h5_outlier = sum(1 for p in paare if p["h5h1_ausreisser"])
    dhnr_median = float(np.median([p["delta_hnr_db"] for p in paare]))
    dh5_median = float(np.median([p["delta_h5h1"] for p in paare]))

    out = {
        "schema": "aurik.verzerrung_nw_gate/1",
        "datum": "2026-12-05",
        "zweck": "D-K3-141 Schritt 2: Never-worse-Boden auf Verzerrungs-Metriken (report-only)",
        "schwellen": {
            "hnr_worsen_db": HNR_WORSEN_DB,
            "quelle_hnr_schwelle": "backend/core/dsp/hnr_guard.py::_HNR_DELTA_THRESHOLD_DB",
            "h5h1_mad_faktor": MAD_OUTLIER,
            "hinweis": (
                "h5/h1-Ausreißer über Median+3xMAD der Paarverteilung — keine "
                "erfundene absolute JND; Crest-Verlust wird report-only geführt."
            ),
        },
        "zusammenfassung": {
            "paare": len(paare),
            "fehlende": fehlende,
            "hnr_worsen": n_hnr_worsen,
            "hnr_verbessert": n_hnr_besser,
            "h5h1_ausreisser": n_h5_outlier,
            "delta_hnr_db_median": round(dhnr_median, 3),
            "delta_h5h1_median": round(dh5_median, 4),
        },
        "paare": paare,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    logger.info(
        "Ausgabe: %s — Paare=%d, HNR-worsen=%d, HNR-verbessert=%d, h5h1-Ausreißer=%d",
        OUT_JSON,
        len(paare),
        n_hnr_worsen,
        n_hnr_besser,
        n_h5_outlier,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
