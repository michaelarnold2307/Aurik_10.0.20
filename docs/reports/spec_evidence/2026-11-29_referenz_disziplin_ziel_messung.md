# Spec-Evidenzbericht: Referenz-Disziplin der Ziel-Messung (2026-11-29)

## 1. Anlass und Beleg

**Phantom-Delta-Befund** (`docs/reports/current/2026-11-28_dosis_solver_wohlklang_ordnung.md`
§7c/§7d): die Wohlklang-Ordnungs-Delta-Basis maß den Eingang
`measure_all(reference=None)`, den Ausgang aber
`measure_all(reference=Schaden-Eingang bzw. carrier_checkpoint)`.
`AuthentizitaetMetric` berechnet mit Referenz eine Chroma-Korrelation
GEGEN den degradierten Eingang — jede Verarbeitung, die vom Schaden
wegbewegt (= repariert), senkt authentizitaet/timbre **per Konstruktion**.
Der Enforcer verwirft auf dieser Phantom-Basis körper-tragende Stufen
(Truepeak-Limiter, EQ, Harmonic-Restoration, Final-EQ, den kompletten
ExcellenceOptimizer-Ausgang) und kollabiert den Ausgang (rms 0,172→0,065,
p25 0,051→0,0055). Hör-Beweis: mit korrigierten, verifizierten Stimuli
gewinnt der SCHADEN 2/2 über den aktuellen Voll-Dosis-Kandidaten; das
historische 8/8-Urteil vom 28.11. galt dem Stapel VOR diesem Regress.

**Literatur-Grundlage** (User-Frage 29.11.):
`docs/reports/current/2026-11-29_literatur_referenz_anker_und_metriken.md`
— Torcoli/Kastner/Herre TASLP 2021 (arXiv:2110.11438), NORESQA
(arXiv:2109.08125), NOMAD (arXiv:2309.16284), Záviška et al. JSTSP 2021
(arXiv:2007.07663), ViSQOL v3 (arXiv:2004.09584), RemixIT
(arXiv:2202.08862).

**Auftrag des Auftraggebers (2026-11-29):** Spec-Anpassung „ja, solange die
Erfüllung der Ziele gewahrt bleibt“ — die Änderung korrigiert ausschließlich
die Mess-BASIS; Ebenen, Schwellen und Prioritätsfolge bleiben unverändert.

## 2. Normative Änderungen

| Datei | Änderung |
| --- | --- |
| `.github/instructions/hoerordnung.instructions.md` | **§1 ergänzt: Referenz-Disziplin der Ziel-Messung** — Ordnungs-/Qualitäts-Delta-Messungen messen Eingang und Ausgang mit identischer Mess-Konfiguration; der degradierte Eingang ist als Qualitäts-Referenz unzulässig (saubere Referenz oder referenzfrei `reference=None`); Ebenen/Schwellen/Prioritätsfolge unverändert. |
| `.github/copilot-instructions.md` | **§III neu: `## [RELEASE_MUST] Referenz-Disziplin der Ziel-Messung (WO-Delta-Basis)`** — dieselbe Regel als Release-Pflicht mit explizitem Pin-Pfad `tests/unit/test_wo_delta_basis_gleichmessung.py`. |
| `reports/spec_drift_baseline.json` | Neu gebaselined (bewusste Änderung, kein Drift). |

## 3. Maschinelle Erfolgskriterien

1. `tests/unit/test_wo_delta_basis_gleichmessung.py` (2 Quelltext-Pins):
   die WO-Delta-Zuweisung nutzt die reference=None-Ausgangsmessung — die
   direkte Verdrahtung auf die Referenz-Scores ist verboten.
2. `scripts/release_must_coverage_check.py` → 4/4 (neuer Header gedeckt).
3. `scripts/spec_drift_check.py` → exit 0.
4. Zähl-/Ordnungs-Semantik unverändert: strikte `threshold=None`-Verträge,
   Ebene-1-Schutz und Never-worsen-Boden bleiben unangetastet (betroffene
   Suiten grün: 81/81 inkl. `test_wohlklang_reweight`,
   `test_wohlklang_ordnung_gate`, `test_excellence_optimizer_ordnung`,
   `test_strength_calibration_hub`, `test_wo_ordnung_hoerpaare`).

## 4. Verifikation (Status zum Berichtszeitpunkt)

- `audit/spec_integration_scanner.py --fail-on error` → errors=0.
- `scripts/compliance_check.py` → bestanden (keine Verstöße).
- `scripts/id_registry_check.py` → keine Fehler (nur Bestands-Warnungen/Hinweise).
- `scripts/release_must_coverage_check.py` → 4/4.
- `scripts/spec_drift_check.py` → No spec drift detected.
- Ende-zu-Ende-Smoke läuft (`/tmp/wo_smoke_phantom_fix.log`): prüft, ob der
  Kollaps verschwindet (rms → ≈ 0,17).

## 5. Statistik/Begründung nicht anwendbar

Klang-/Paritäts-Statistik folgt nach dem Ende-zu-Ende-Smoke und der
Neu-Hörprobe (§4); dieser Bericht verankert die Mess-Invariante und ihre
maschinellen Pins.
