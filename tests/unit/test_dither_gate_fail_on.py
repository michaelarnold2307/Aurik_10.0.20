"""Vertragstests D-K3-134b — fail-closed-Durchsetzungs-Gate (--fail-on).

Pinnt: N4-Schwellen-Erzwingung (Gain >= 0,9; A-/ATH-gewichtet <= TPDF) am
N4-Kern, Exit 3 bei Verletzung/fehlendem Kern, Exit 2 bei 24-bit
(§III.8-Zusage als NICHT erfüllt gebucht — kein Durchsetzungs-Gate).
"""

from __future__ import annotations

import scripts.dither_abnahme_messung as dam


def _n4_row(gain: float = 1.0, a_db: float = -0.2, ath_db: float = -1.1) -> dict:
    return {
        "error_rms_dbfs": -95.1,
        "error_a_weighted_vs_tpdf_db": a_db,
        "error_ath_weighted_vs_tpdf_db": ath_db,
        "small_signal_gain": gain,
    }


def _result(n4: dict | None) -> dict:
    kern = {}
    if n4 is not None:
        kern["N4-Kern: powr_dither.apply_powr_dither_feedback (research)"] = n4
    kern["TPDF (Referenz)"] = _n4_row()
    return {"bit_depth": 16, "sample_rate": 48000, "seconds": 1.0, "kernels": kern}


def test_fail_on_besteht_bei_gutem_kern(monkeypatch, capsys) -> None:
    monkeypatch.setattr(dam, "measure", lambda **kw: _result(_n4_row()))
    rc = dam.main(["--fail-on", "--json"])
    assert rc == 0
    assert "N4-GATE BESTANDEN" in capsys.readouterr().err


def test_fail_on_verletzt_gain(monkeypatch, capsys) -> None:
    monkeypatch.setattr(dam, "measure", lambda **kw: _result(_n4_row(gain=0.57)))
    rc = dam.main(["--fail-on"])
    assert rc == 3
    assert "N4-GATE NICHT BESTANDEN" in capsys.readouterr().err


def test_fail_on_verletzt_ath(monkeypatch, capsys) -> None:
    monkeypatch.setattr(dam, "measure", lambda **kw: _result(_n4_row(ath_db=0.4)))
    rc = dam.main(["--fail-on"])
    assert rc == 3


def test_fail_on_24bit_kein_gate(monkeypatch, capsys) -> None:
    rc = dam.main(["--fail-on", "--bit-depth", "24"])
    assert rc == 2
    assert "kein Durchsetzungs-Gate" in capsys.readouterr().err


def test_fail_on_kern_fehlt(monkeypatch, capsys) -> None:
    monkeypatch.setattr(dam, "measure", lambda **kw: _result(None))
    rc = dam.main(["--fail-on"])
    assert rc == 3
    assert "N4-Kern fehlt" in capsys.readouterr().err
