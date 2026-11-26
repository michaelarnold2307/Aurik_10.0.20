# Befund: CAP-Pfad der Wohlklang-Durchsetzung ist für Richtungs-Verletzungen mathematisch unmöglich — 10/10 Voll-Rollbacks erklärt

**Datum:** 2026-11-26 · **Evidenz:** `docs/reports/current/2026-11-26_wohlklang_ordnungs_sweep.jsonl` (10/10 Titel, alle `voll_rollback: true`, alle `blend_factor 0.0`) · Code: `backend/core/wohlklang_ordnung_gate.py`, `backend/core/unified_restorer_v3.py:17563–17654`

## Befund (Wurzel, nicht Symptom)

1. **Daten:** Auf 10/10 Voll-Titeln verletzt der Kandidat die Wohlklang-Ordnung
   (Richtung: `brillanz`/`separation_fidelity`/`transparenz` — Tier 3–4 —
   gewinnen auf Kosten der Stufe-1-Ziele `authentizitaet`, `natuerlichkeit`,
   `timbre_authentizitaet`) oder der Never-worsen-Arbiter verwirft ihn.
   In **jedem** Fall endet die Durchsetzung bei `ROLLBACK, blend_factor=0.0`
   = Ausgabe ist die Eingabe; die gesamte Restaurierung wird verworfen.
2. **Code:** Der Produktionspfad übergibt dem `WohlklangOrdnungEnforcer`
   eine echte Blend-Probe (`_wo_blend_probe`, Shapes waren ok — sonst wäre
   `applied: false`). Der CAP-Pfad probiert `(0.5, 0.25, 0.125, 0.0625)`.
3. **Warum CAP nie greift (mathematisch):** Die Probe misst die Goal-Deltas
   der Mischung `alpha·restauriert + (1−alpha)·original`. Uniformes Blenden
   skaliert alle Deltas näherungsweise linear — das **Vorzeichen-Muster**
   (brillanz +, authentizitaet −) bleibt bei jedem alpha > 0 erhalten.
   Richtungs-Verletzungen kann uniformes Blenden daher bei keiner Stufe
   beheben; jede Stufe verletzt weiter ⇒ Fallthrough zu Voll-Rollback ist
   **deterministisch**, kein Einzelfall.

## Konsequenz für den Fix (Hörordnung §5a, §G14 (copilot-instructions.md))

Die konstruktive Ordnungs-Konformität kann **nicht** im Enforcer (post-hoc,
uniform) hergestellt werden — sie muss **upstream** entstehen: Der
ExcellenceOptimizer darf keine Kandidaten erzeugen, die niederrangige Goals
auf Kosten der Stufe-1-Ziele verbessern. Das ist genau die zentrale
Stärke-Rekalibrierung nach §G188 (GEBOTE.md, Kategorie XXV) / §V7
(copilot-instructions.md): Stärke pro Defektklasse so kalibrieren, dass der
Kandidat die Ordnung **von vornherein** respektiert (lexikografisches
Ziel-Constraint im Optimizer statt Blend-Nachbesserung).

## Vorgehen (unverändert, bestätigt)

1. Modul-Audit Modus A (läuft, Log `/tmp/audit_2611.log`) → per-Phasen-Ziel-Deltas.
2. Modus-B-Ablation der Befund-Phasen → Verursacher der brillanz/separation-Pushes.
3. Zentrale Stärke-Rekalibrierung (§V7-zentral, §G188) mit Vertragstests.
4. Re-Sweep: Zähler → 0 (dann öffnet sich auch das `aurik-wohlklang-system-gate`).

**Leitplanke:** Pipeline-Code bleibt bis zum Audit-Ende unverändert, sonst
wäre die laufende Messung ungültig.
