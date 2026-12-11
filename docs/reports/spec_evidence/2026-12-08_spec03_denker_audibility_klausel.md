# Spec-Evidenzbericht — Spec 03 §DENKER: Audibility-Ausnahme (D-K3-157)

- **Datum:** 2026-12-08
- **Spec:** `.github/specs/03_cognitive_modules.md` §DENKER „Prinzip“
- **Anlass:** Zielformel-Verdrahtungs-Vertrag (2026-12-08, `.github/copilot-instructions.md` §0, Prinzip 3) — „Eingriff nur bei hörbarem Defekt, Standard-Eingriff = 0“ (D-K3-155).

## 1. Vorgabe / Ziel

Die Spec formulierte: „Niemals einen erkannten Defekt unbehandelt lassen —
Severity > 0 MUSS mindestens eine Reparatur-Phase laufen.“ Das steht für
subaudible Defekte im Widerspruch zur Norm-Spitze (copilot-instructions.md
hat Vorrang in der normativen Kette, AGENTS.md §1). Ziel: Spec und Norm
tragen dieselbe Regel.

## 2. Änderung

Spec 03 §DENKER-Prinzip präzisiert:

- „Niemals einen **hörbar erkannten** Defekt unbehandelt lassen — Severity > 0
  **UND über der Maskierungsschwelle hörbar** MUSS eine Phase laufen.“
- Neue **Audibility-Ausnahme** (D-K3-157): subaudible Defekte werden
  übersprungen; Verweis auf Prinzip 3 des Zielformel-Verdrahtungs-Vertrags,
  Vorrang-Klausel der Norm-Spitze und den Zähler
  `subaudible_defects_skipped` (`backend/core/dsp/audibility_gate.py`).

## 3. Validierung

| Prüfung | Ergebnis |
|---|---|
| `pytest tests/unit/test_witness_kopf_wiring.py` (Audibility-Ratchet, 17 Köpfe) | **9/9 grün** |
| `pytest tests/unit/test_dk360_denker_metadata_guard.py test_denker_sota_contracts.py` | **17/17 grün** |
| `scripts/spec_drift_check.py` | **grün** (Baseline auf den Spec-03-Stand regeneriert) |
| `scripts/sota_deficit_gate.py` | **grün** (191 Einträge, 0 Verstöße) |
| `ruff --select F821,F601,B009,I001` (geänderte DSP-Module) | **sauber** |

## 4. Statistik / Messungen

- Betroffene Produktionsmodule: 17 Witness-Kopf-DSP-Module (Trigger jetzt
  mit Maskierungsschwellen-Bezug, D-K3-156) + `denker/aurik_denker.py`
  (VERSA-Fallback-Signatur, D-K3-158).
- Klangwirkung heute: **0** — alle Witness-Flags Default AUS; die
  Audibility-Ausnahme ändert den Bestandspfad bit-identisch nicht
  (subaudible Trigger kamen bei Flags AUS nie vor).
- Keine Hör-Messung nötig: die Änderung ist eine Norm-/Spec-Text-
  Präzisierung plus Trigger-Schranke hinter deaktivierten Flags
  (konkrete Begründung für nicht anwendbare Messfelder).

## 5. Risiken / bewusst nicht enthalten

- Die Bandgrenzen-Vorbesetzung des Audibility-Verdikts (800 Hz–10 kHz) bleibt
  kalibrierungsfähige Vorbesetzung (im D-K3-156-Schluss dokumentiert).
- Kein Flag-Flip, kein Deploy, keine Zoo-Freigabe — Abnahme-Tier 0.
