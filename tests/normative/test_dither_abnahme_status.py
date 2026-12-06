"""Normativ-Pin (N4, D-K3-134): der dokumentierte Abnahme-Status des Produktions-Dither-Kerns.

Die Kriterien (Kleinsignal-Gain ≥ 0,9, ATH-gewichtet ≤ TPDF + 0,5 dB, deterministisch) sind ein Norm-Vorschlag und
report-only. Dieser Test hält den GEMESSENEN Ist-Zustand des Kerns fest, der in Produktion exportiert
(`powr_dither.apply_powr_dither` via `AudioExporter`): er verfehlt die Linearisierung (Gain ≈ 0,57) — gebucht als
offen (D-K3-134). Ändert sich der Zustand — in jede Richtung —, schlägt der Test an: wer den Kern korrigiert,
schließt die Register-Zeile und leert KNOWN_OPEN im selben Commit; wer ihn verschlechtert, sieht es sofort.

Gepinnt wird NUR der Produktions-Kern. Weitere gemessene Kerne (z. B. der research-only Fehlerrückkopplungs-Kern
`apply_powr_dither_feedback`, kein Produktions-Swap ohne §4-Verfahren) dürfen die Messtabelle erweitern, ohne dieses Gate
zu brechen; für sie gilt nur die Determinismus-Pflicht (§G5 (copilot-instructions.md)).
"""

from __future__ import annotations

import pytest

from scripts import dither_abnahme_messung as dam

pytestmark = pytest.mark.normative

_PRIMARY = "AudioExporter: powr_dither.apply_powr_dither"
# Offene Kriterien des Produktions-Kerns (Stand 2026-12-05, Messung 20 s: Gain 0,57; hier 4 s, gleiche Größenordnung)
KNOWN_OPEN: frozenset[str] = frozenset({"kleinsignal_gain"})


@pytest.fixture(scope="module")
def verdicts() -> dict[str, dict[str, bool]]:
    return dam.abnahme(dam.measure(seconds=4.0))


def test_the_primary_export_kernel_is_measured(verdicts: dict[str, dict[str, bool]]) -> None:
    assert _PRIMARY in verdicts


def test_failed_criteria_of_the_primary_kernel_match_the_documented_open_state(
    verdicts: dict[str, dict[str, bool]],
) -> None:
    failed = frozenset(key for key, ok in verdicts[_PRIMARY].items() if not ok)
    assert failed == KNOWN_OPEN, (
        "Dither-Abnahme-Status des Produktions-Kerns geändert — D-K3-134 im SOTA-Defizit-Register fortschreiben und "
        f"KNOWN_OPEN anpassen: {sorted(failed)}"
    )


def test_every_measured_kernel_is_deterministic(verdicts: dict[str, dict[str, bool]]) -> None:
    assert all(checks["deterministisch"] for checks in verdicts.values())


def test_the_measurement_carries_a_build_identity() -> None:
    result = dam.measure(seconds=2.0)
    assert set(result["build"]) == {"version", "commit", "dirty"}
