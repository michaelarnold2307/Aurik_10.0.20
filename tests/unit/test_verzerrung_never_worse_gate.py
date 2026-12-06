"""Pins für das report-only Verzerrungs-Never-worse-Gate (D-K3-141 Schritt 2).

Sichert die Delta-Logik des Werkzeugs (`bewerte_paar`, `_mad_ausreisser`) —
nicht die (noch offene) K3-Verzerrungs-Reduktion. Repo-Norm der
HNR-Schwelle: `backend/core/dsp/hnr_guard.py::_HNR_DELTA_THRESHOLD_DB = 3.0`.
"""

from __future__ import annotations

from scripts import verzerrung_never_worse_gate as vnw


def _metriken(hnr: float = 0.0, h5: float = 0.3, crest: float = 14.0) -> dict:
    return {
        "hnr_db_median": hnr,
        "h5_ratio_median": h5,
        "crest_db": crest,
    }


def test_identisches_paar_ist_kein_never_worse() -> None:
    bew = vnw.bewerte_paar(_metriken(), _metriken())
    assert bew["delta_hnr_db"] == 0.0
    assert bew["delta_h5h1"] == 0.0
    assert bew["delta_crest_db"] == 0.0
    assert bew["hnr_worsen"] is False
    assert bew["hnr_verbessert"] is False


def test_hnr_abfall_ueber_schwelle_ist_worsen() -> None:
    bew = vnw.bewerte_paar(_metriken(hnr=0.0), _metriken(hnr=-4.0))
    assert bew["hnr_worsen"] is True
    assert bew["hnr_verbessert"] is False
    assert bew["delta_hnr_db"] == -4.0


def test_hnr_anstieg_ueber_schwelle_ist_verbessert() -> None:
    bew = vnw.bewerte_paar(_metriken(hnr=-2.0), _metriken(hnr=2.0))
    assert bew["hnr_worsen"] is False
    assert bew["hnr_verbessert"] is True


def test_hnr_delta_unter_schwelle_ist_neutral() -> None:
    bew = vnw.bewerte_paar(_metriken(hnr=-2.0), _metriken(hnr=-4.0))
    assert bew["hnr_worsen"] is False  # −2,0 dB < 3,0 dB Schwelle
    assert bew["hnr_verbessert"] is False


def test_h5h1_delta_wird_reportiert() -> None:
    bew = vnw.bewerte_paar(_metriken(h5=0.3), _metriken(h5=0.5))
    assert abs(bew["delta_h5h1"] - 0.2) < 1e-9


def test_mad_ausreisser_flaggt_nur_den_ausreisser() -> None:
    flags = vnw._mad_ausreisser([0.01, -0.02, 0.03, 0.0, 0.6])
    assert flags == [False, False, False, False, True]


def test_mad_ohne_streuung_flaggt_nichts() -> None:
    assert vnw._mad_ausreisser([0.1, 0.1, 0.1]) == [False, False, False]
