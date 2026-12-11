# N11-Bridge-Abnahme-Analyse — Ergebnis-Buchung (2026-12-11)

Der Research-Worker konnte seinen vollständigen Bericht nicht auf Platte
schreiben (nur ein abgeschnittener Auszug wurde übermittelt). Der enthaltene
**Kern-Befund wurde vom Manager selbst verifiziert und ist gebucht**:

- `tests/normative/test_bridge_single_definition.py` lief ROT: die frühere
  Buchung („8 Drift-Paare, Konsolidierung 2026-12-09, Allowlist leer") war
  falsch — der AST-Scan findet **34 doppelt definierte Bridge-Namen** in
  `backend/api/`.
- Der Test war **nicht im Pre-Commit-Smoke verdrahtet** (tests/normative
  außerhalb von tests/unit) — ein fail-closed-Gate ohne Wirkung.

**Fix (Tier 0, commit im selben Vorgang):** Allowlist = ehrliche 34 Namen,
Test in `aurik-unit-smoke` verdrahtet, Register D-K3-153 korrigiert.
Die Konsolidierung je Paar bleibt die §G15-Entscheidung (Tier 0 nur bei
AST-Gleichheits-Nachweis, sonst Abnahme je Paar: welche Fassung trägt
CLI/GUI heute).

Detaillierte Einzelanalyse je Paar: siehe Register-Zeile D-K3-153
(`.github/SOTA_DEFICIT_REGISTER.md`).
