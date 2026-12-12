"""Vertragstests D-K3-134b/D-K3-171 — fail-closed-Durchsetzungs-Gate (--fail-on).

Pinnt: Erzwingung der Dither-Schwellen (Kleinsignal-Gain >= 0,9; ATH-gewichtet >= 6 dB unter TPDF)
am Produktionskern des Exports (TPDF + Error-Feedback-Noise-Shaping), Exit 3 bei Verletzung oder
fehlendem Kern; 16 und 24 bit werden gleich erzwungen.
"""

from __future__ import annotations

import scripts.dither_abnahme_messung as dam


def _row(gain: float = 1.0, ath_db: float = -13.1) -> dict:
    return {
        "error_rms_dbfs": -88.9,
        "error_a_weighted_vs_tpdf_db": 2.0,
        "error_ath_weighted_vs_tpdf_db": ath_db,
        "small_signal_gain": gain,
    }


def _result(prod: dict | None, bit_depth: int = 16) -> dict:
    kern = {}
    if prod is not None:
        kern[dam.PRODUCTION_KERNEL] = prod
    kern["TPDF (Referenz)"] = _row(ath_db=0.0)
    return {"bit_depth": bit_depth, "sample_rate": 48000, "seconds": 1.0, "kernels": kern}


def test_fail_on_besteht_bei_gutem_kern(monkeypatch, capsys) -> None:
    monkeypatch.setattr(dam, "measure", lambda **kw: _result(_row()))
    assert dam.main(["--fail-on", "--json"]) == 0
    assert "DITHER-GATE BESTANDEN" in capsys.readouterr().err


def test_fail_on_verletzt_gain(monkeypatch, capsys) -> None:
    monkeypatch.setattr(dam, "measure", lambda **kw: _result(_row(gain=0.57)))
    assert dam.main(["--fail-on"]) == 3
    assert "DITHER-GATE NICHT BESTANDEN" in capsys.readouterr().err


def test_fail_on_verletzt_ath(monkeypatch, capsys) -> None:
    monkeypatch.setattr(dam, "measure", lambda **kw: _result(_row(ath_db=-2.0)))
    assert dam.main(["--fail-on"]) == 3


def test_fail_on_24bit_wird_erzwungen(monkeypatch, capsys) -> None:
    monkeypatch.setattr(dam, "measure", lambda **kw: _result(_row(ath_db=-1.0), bit_depth=24))
    assert dam.main(["--fail-on", "--bit-depth", "24"]) == 3


def test_fail_on_kern_fehlt(monkeypatch, capsys) -> None:
    monkeypatch.setattr(dam, "measure", lambda **kw: _result(None))
    assert dam.main(["--fail-on"]) == 3
    assert "Produktionskern fehlt" in capsys.readouterr().err


def test_fail_on_echter_produktionskern_besteht_16_und_24_bit() -> None:
    for bit_depth in (16, 24):
        assert dam.main(["--fail-on", "--seconds", "4", "--bit-depth", str(bit_depth)]) == 0
