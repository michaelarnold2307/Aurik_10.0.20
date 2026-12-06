"""Normativ-Gate Ratchets (N6/N10/N11/N12, §G9 (copilot-instructions.md)): bekannte Schulden dürfen nur sinken.

Gemessen wird deterministisch aus dem Quelltext (`scripts/ratchet_baselines.py`); die Baseline liegt in
`tests/normative/ratchet_baselines.json`. Ein Zuwachs gegenüber der Baseline bricht den Test — wer Schulden
abbaut, setzt die Baseline mit `python scripts/ratchet_baselines.py --write` im selben Commit herab.

* live_ram      — Live-RAM-/Swap-Lesestellen (§G5 (copilot-instructions.md) Last-Unabhängigkeit)
* unseeded_rng  — ungeseedete Generatoren im Verarbeitungspfad (§G5 (copilot-instructions.md))
* type_ignore   — `# type: ignore` ohne Begründung bzw. `[misc]` (N10)
* v6_pegel      — Fallback-Meldungen nur auf debug/info (§V6 (copilot-instructions.md))
* vacuous_tests — Tests ohne erkennbare Prüfung, `assert True` (N12)
* bridge        — doppelte und verwaiste öffentliche Bridge-Funktionen (§G9 (copilot-instructions.md))
"""

from __future__ import annotations

import pytest

from scripts import ratchet_baselines as rb

pytestmark = [pytest.mark.normative, pytest.mark.timeout(300)]

_HINT = (
    "Ratchet verletzt — der Bestand darf nicht wachsen. Neue Fälle vermeiden (z. B. `# type: ignore[code]  # Grund`, "
    "Fallback-Meldung auf `warning`, Test mit Assertion, Seed statt Entropie). Nach einem Abbau die Baseline im "
    "selben Commit senken: python scripts/ratchet_baselines.py --write\n"
)


@pytest.fixture(scope="module")
def regressions() -> list[str]:
    baseline = rb.load_baseline()
    assert baseline.get("schema") == rb.SCHEMA, "Baseline fehlt oder hat ein unbekanntes Schema"
    return rb.compare(rb.measure_all(), baseline)[0]


@pytest.mark.parametrize("name", ["live_ram", "unseeded_rng", "type_ignore", "v6_pegel", "vacuous_tests", "bridge"])
def test_ratchet_has_no_regression(name: str, regressions: list[str]) -> None:
    mine = [line for line in regressions if line.startswith(name)]
    assert not mine, _HINT + "\n".join(mine[:40])


def test_unseeded_generators_are_gone_from_the_baseline() -> None:
    """N6: die fünf bekannten ungeseedeten Stellen sind behoben — die Baseline führt keine mehr."""
    assert rb.load_baseline().get("unseeded_rng") == {}
