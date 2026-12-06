"""Pins für die report-only Dither-Messung (D-K3-134): das Werkzeug misst die Referenzen korrekt.

Die Messung belegt die Zahlen im SOTA-Defizit-Register (Kleinsignal-Gain und Rauschleistung der beiden
„POW-r Type 3“-Kerne). Dieser Test sichert nur das Werkzeug — nicht die (noch offene) Dither-Abnahme.
"""

from __future__ import annotations

from scripts import dither_abnahme_messung as dam


def test_measurement_tool_reproduces_the_reference_properties() -> None:
    rows = dam.measure(seconds=4.0)["kernels"]
    tpdf = rows["TPDF (Referenz)"]
    naive = rows["nur Rundung (kein Dither)"]

    assert tpdf["error_a_weighted_vs_tpdf_db"] == 0.0  # definitionsgemäß die Referenz
    assert abs(tpdf["small_signal_gain"] - 1.0) < 0.15, "TPDF linearisiert den 0,3-LSB-Sinus"
    assert abs(naive["small_signal_gain"]) < 0.05, "nacktes Runden verliert den Sub-LSB-Anteil vollständig"
    assert naive["error_rms_dbfs"] < tpdf["error_rms_dbfs"], "Dither addiert Rauschen gegenüber reinem Runden"
    assert "AudioExporter: powr_dither.apply_powr_dither" in rows, "der Primär-Kern des Exports wird mitgemessen"


def test_measurement_tool_24bit_section_iii8() -> None:
    """24-bit-Messung der §III.8-Zusage (D-K3-134(b)): TPDF-Gain 1,0, N4-Kern auf TPDF-Niveau.

    Die Schwellen werden NICHT erzwungen — der Test sichert die gemessene
    Physik des Werkzeugs, nicht die (menschliche) Swap-Abnahme.
    """
    rows = dam.measure(seconds=4.0, bit_depth=24)["kernels"]
    tpdf = rows["TPDF (Referenz)"]
    assert abs(tpdf["small_signal_gain"] - 1.0) < 0.15, "TPDF linearisiert den 0,3-LSB-Sinus auch bei 24 bit"
    assert tpdf["error_rms_dbfs"] < -140.0, "24-bit-TPDF liegt im erwarteten tiefen Rauschteppich"
    n4 = rows["N4-Kern: powr_dither.apply_powr_dither_feedback (research)"]
    assert abs(n4["small_signal_gain"] - 1.0) < 0.15, "N4-Kern linearisiert bei 24 bit"
    assert n4["error_ath_weighted_vs_tpdf_db"] <= 0.0, "N4-Kern ATH-gewichtet nicht schlechter als TPDF"
