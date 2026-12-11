"""§0b / D-K3-154: Witness-Trainer Variante C — Auswahl-Logik + Flag-Definitionen.

Pins: `_mos_delta_auswahl` (mos-Delta gegen Schaden-Basis, Q-Fenster,
fail-closed), argparse-Flags existieren (der latente args.nw_min-Crash ist
behoben), Default bleibt bit-identisch (§G5 (GEBOTE.md): ohne Flags läuft der alte
Auswahlpfad).
"""

from __future__ import annotations

import pytest


def _k(score: float, mos: float | None, q: float | None, nw: float | None = None, ep: int = 1) -> dict:
    return {"score": score, "mos": mos, "q": q, "nw": nw, "ep": ep, "state": {"x": ep}}


def test_mos_delta_auswahl_waehlt_groesstes_delta_im_q_fenster() -> None:
    from scripts.train_witness_kopf import _mos_delta_auswahl

    pool = [
        _k(1.0, 3.6, 1.0, ep=1),  # delta 0,1 — knapp unter Schwelle
        _k(0.9, 3.8, 0.9, ep=2),  # delta 0,3 — Gewinner (im Fenster)
        _k(0.8, 4.5, 2.5, ep=3),  # delta 1,0 — aber Q außerhalb Fenster ⇒ raus
    ]
    gewaehlt = _mos_delta_auswahl(pool, mos_basis=3.5, mos_delta_min=0.2)
    assert gewaehlt is not None and gewaehlt["ep"] == 2


def test_mos_delta_auswahl_fail_closed_ohne_passende_epoche() -> None:
    from scripts.train_witness_kopf import _mos_delta_auswahl

    pool = [_k(1.0, 3.6, 1.0), _k(0.9, 3.7, 1.1)]
    assert _mos_delta_auswahl(pool, mos_basis=3.5, mos_delta_min=0.5) is None
    assert _mos_delta_auswahl(pool, mos_basis=None, mos_delta_min=0.0) is None
    assert _mos_delta_auswahl([], mos_basis=3.5, mos_delta_min=0.0) is None


def test_trainer_flags_definiert_kein_attributeerror() -> None:
    """Der latente `args.nw_min`-Crash ist behoben: die Flags existieren."""
    import subprocess
    import sys

    r = subprocess.run(
        [sys.executable, "-B", "scripts/train_witness_kopf.py", "--help"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0
    for flag in ("--nw-min", "--q-ziel", "--mos-delta-min"):
        assert flag in r.stdout


def test_default_bit_identisch_auswahlpfad() -> None:
    """§G5 (GEBOTE.md): ohne Flags (alle None) läuft der bestehende Zwei-Metrik-Pfad."""
    import inspect

    import scripts.train_witness_kopf as tr

    assert tr._mos_delta_auswahl([_k(1.0, 4.0, 1.0)], 3.0, 0.0) is not None  # Funktion lebt
    # Der Default-Pfad in trainiere (q_ziel None/mos_delta_min None) ruft
    # _zwei_metrik_auswahl — Quelltext-Pin gegen stillen Pfadwechsel.
    src = inspect.getsource(tr.trainiere)
    assert "_zwei_metrik_auswahl(pool, nw_min=None)" in src
    assert "mos_delta_min is not None" in src
