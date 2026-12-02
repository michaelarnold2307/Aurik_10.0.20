"""Vertragstest: WO-Delta-Basis misst BEIDE Seiten mit derselben Konfiguration.

Befund 29.11. (Bericht §7c): `_wo_pipeline_deltas` verglich Eingangs-Scores
(reference=None) mit Ausgangs-Scores aus `_musical_goal_scores` (reference =
Schaden-Eingang bzw. carrier_checkpoint) — authentizitaet/timbre sinken dann
per Konstruktion, sobald die Verarbeitung vom Schaden wegbewegt (= repariert).
Der Enforcer verwirft auf dieser Phantom-Basis körper-tragende Stufen und
kollabiert den Ausgang (rms 0,17 -> 0,065). Der Pin erzwingt: die
WO-Delta-Basis nutzt eine reference=None-Messung des AUSGANGS (Fallback auf
die Referenz-Messung nur bei Messfehler), nie direkt die Referenz-Scores.

Quelltext-Pin (Muster wie test_modern_window_geometry_guard.py): schützt die
Invariante an der tatsächlichen Verdrahtungsstelle.
"""

from __future__ import annotations

import io
import re
import unittest
from pathlib import Path

_RESTORER = Path(__file__).resolve().parents[2] / "backend" / "core" / "unified_restorer_v3.py"


def _quelle() -> list[str]:
    return open(_RESTORER, encoding="utf-8").read().splitlines()


class TestWoDeltaBasisGleichmessung(unittest.TestCase):
    def test_wo_delta_nutzt_ref_null_messung_des_ausgangs(self) -> None:
        zeilen = _quelle()
        text = "\n".join(zeilen)
        # Die Delta-Zuweisung darf NICHT direkt auf die Referenz-Messung zeigen.
        m = re.search(r"_wo_pipeline_deltas = _wo_score_deltas\(_input_scores_for_wo,\s*_musical_goal_scores\)", text)
        self.assertIsNone(
            m, "Phantom-Delta-Verdrahtung wiederhergestellt: Delta nutzt _musical_goal_scores (reference-basiert)"
        )

        # Die Delta-Zuweisung MUSS die ref=None-Ausgangs-Messung verwenden.
        m2 = re.search(r"_wo_pipeline_deltas = _wo_score_deltas\(_input_scores_for_wo,\s*_wo_delta_output\)", text)
        self.assertIsNotNone(m2, "WO-Delta nutzt nicht _wo_delta_output")

    def test_ref_null_ausgangsmessung_vorhanden_und_fallback_benannt(self) -> None:
        zeilen = _quelle()
        text = "\n".join(zeilen)
        # reference=None-Messung des Ausgangs existiert
        idx = text.find("_wo_output_scores_refnull = _mg_checker.measure_all(")
        self.assertGreater(idx, 0)
        # ... mit reference=None im selben Aufruf (innerhalb der folgenden 12 Zeilen)
        aufruf = text[idx : idx + 700]
        self.assertIn("reference=None", aufruf)
        # Fallback ist NUR der Referenz-Stand (Messfehler-Pfad), dokumentiert als _wo_delta_output
        self.assertIn("_wo_delta_output = (", text)
        self.assertIn("_musical_goal_scores", text[idx + 700 : idx + 1600])

    def test_d3_schichten_vergleichen_eigenen_beitrag_statt_ursprung(self) -> None:
        """Schicht-2-Pin (30.11.): die D3-Grenz-/Phasen-Prüfungen vergleichen
        post − pre (Eigen-Beitrag der Stufe), nicht kumulativ gegen den
        Pipeline-URSPRUNG (Schadens-Anker)."""
        text = "\n".join(_quelle())
        # Boundary-Check (out-of-loop): post − pre, beide reference=None
        self.assertIn("_bc_pre_scores = _bc_checker.measure_all(pre_audio, sample_rate, reference=None)", text)
        self.assertIn(
            "_g: float(_bc_scores.get(_g, 0.0)) - float(_bc_pre_scores.get(_g, 0.0))",
            text,
        )
        self.assertNotIn("_bc_ursprung.get(_g, 0.0)", text)
        # Proxy-Phasenschutz: Eigen-Delta aus pre/post-Snapshots
        self.assertIn("_delta_eigen_ps = {", text)
        self.assertNotIn("_d3_ursprung_snap.get(_g, 0.0)", text)
        # Voll-Metrik-Phasenschutz: post − pre (eigene Messung der Pre-Seite)
        self.assertIn("_pre_scores_full = (", text)
        self.assertIn("_delta_eigen_full = {", text)
        # Excellence-Grenze: post − pre_excellence (gleiche Basis, kein Ursprung)
        self.assertIn(
            "float(_ex_post_full.get(_g, 0.0)) - float(_pre_excellence_mg_scores.get(_g, 0.0))",
            text,
        )
        self.assertNotIn("_ex_ursprung_full.get(_g, 0.0)", text)


if __name__ == "__main__":
    unittest.main()
