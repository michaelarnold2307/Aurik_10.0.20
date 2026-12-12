"""Energie-Erhalt-Invariante der Verhältnis-Korrekturen (Klasse A, Taxonomie 2026-12-08).

Eine Verhältnis-Korrektur (L/R-Balance, Side/Mid-Breite) verändert das
Ziel-Verhältnis, nicht die Gesamtenergie (Zielformel: Musik unangetastet,
Hörordnung Ebene 1/§5 — „Brillanz/Breite nie auf Kosten von Wärme").
Die Energie-Differenz wird als EIN gemeinsamer Makeup-Gain auf beide Kanäle
zurückgegeben (Verhältnis bleibt exakt erhalten); ein Peak-Guard begrenzt
den Gain, damit Peaks nicht clippen (§III.1 (copilot-instructions.md): kein Hard-Clamp).

Deterministisch (§G5 (copilot-instructions.md)), layout-unabhängig (Skalar-Gain,
§III Stereo-Layout-Invariante), NaN/Inf-sicher (§0a).
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)

MAX_MAKEUP_DB = 3.0  # Obergrenze des Energie-Abgleichs (Sicherheitsmarge, nie Lautheits-Umbau)
PEAK_CEILING = 0.999


def energie_erhalt_makeup(
    eingang: np.ndarray,
    ausgang: np.ndarray,
    *,
    max_gain_db: float = MAX_MAKEUP_DB,
    peak_ceiling: float = PEAK_CEILING,
) -> tuple[np.ndarray, float]:
    """Gibt ``ausgang`` mit gemeinsamem Makeup-Gain zurück, der die Energie von ``eingang`` wiederherstellt.

    Returns:
        (abgeglichenes Audio, angewandter Gain in dB). Gain 0 dB bei degenerierter Energie.
    """
    e_in = float(np.sum(np.square(np.asarray(eingang, dtype=np.float64))))
    e_out = float(np.sum(np.square(np.asarray(ausgang, dtype=np.float64))))
    if not (np.isfinite(e_in) and np.isfinite(e_out)) or e_in <= 1e-20 or e_out <= 1e-20:
        return ausgang, 0.0

    limit = 10.0 ** (abs(float(max_gain_db)) / 20.0)
    gain = float(np.clip(np.sqrt(e_in / e_out), 1.0 / limit, limit))

    if gain > 1.0:
        peak = float(np.max(np.abs(ausgang)))
        if peak > 0.0:
            gain = min(gain, max(1.0, float(peak_ceiling) / peak))  # Peak-Guard

    if abs(gain - 1.0) < 1e-9:
        return ausgang, 0.0
    gain_db = 20.0 * float(np.log10(gain))
    return (ausgang * gain).astype(ausgang.dtype, copy=False), gain_db
