# Design: Lexikografische Stärke-Rekalibrierung (zentral, §G188/§V7) — Weg zu Zähler → 0

**Datum:** 2026-11-26 · **Status:** Design, wartet auf Modul-Audit-Daten (läuft: `/tmp/audit_2611b.log`)
**Bezüge:** §G14/§G15 (copilot-instructions.md), §G188–§G190 (GEBOTE.md, Kat. XXV/XXVI), §V7 (copilot-instructions.md), Hörordnung §5/§5a, Zielformel (copilot-instructions.md)

## 1. Ausgangslage (gemessen, nicht vermutet)

- **Sweep (26.11.):** 10/10 Voll-Titeln rollen komplett zurück (blend_factor 0.0,
  Ausgabe = Eingabe); 5/10 verletzen die Wohlklang-Ordnung. Muster überall
  identisch: **brillanz/separation_fidelity/transparenz/tonal_center (Tier 3–4)
  gewinnen auf Kosten von authentizitaet/natuerlichkeit/timbre_authentizitaet
  (Stufe 1)**. Beleg: `docs/reports/current/2026-11-26_wohlklang_ordnungs_sweep.jsonl`.
- **CAP-Befund (26.11.):** Der Enforcer-CAP-Pfad kann Richtungs-Verletzungen
  mathematisch nie beheben (uniformes Blenden erhält das Vorzeichen-Muster bei
  jedem alpha). Voll-Rollback ist damit deterministisch, sobald ein Kandidat
  verletzt. Bericht: `docs/reports/current/2026-11-26_befund_cap_pfad_unmoeglich_vollrollback.md`.
- **Inerter Witness-Satz (25.11.):** 12/18 Paare Δ ≈ 0.000 — der 17-Kanal-Satz
  ist nicht der Hebel.
- **Substrat:** Determinismus- und Cache-Fixes verifiziert (B1≡B2 über alle
  Kampagnen-Paare) — Messungen sind reproduzierbar.

## 2. Normative Vorgaben (bindend)

1. **Hörordnung §5:** Lexikografische Ordnung — Eingriff, der ein Goal
   niedrigerer Stufe senkt, ist verboten, auch wenn er ein Goal höherer Stufe
   verbessert („nie gegen Ebene 1“).
2. **§G188 (GEBOTE.md):** Stärke autonom aus der gemessenen Defekttiefe des
   Einzelfalls; Unsicherheit skaliert die Stärke als Evidenzqualität. **Feste
   konservative Stärke-Kappen je Medium/Inhalt sind VERBOTEN** (§V7-Workaround-Verbot).
3. **§V7 (copilot-instructions.md):** Stärke-Entscheidungen zentral (eine
   Stelle), keine phasen-individuellen Schwellwerte.
4. **§G14:** Maximum des Wohlklangs aus ALLEN Modulen; §G5 Determinismus;
   Never-worsen-Boden; Zielformel-Prioritätsfolge unumkehrbar.

## 3. Ist-Stand-Infrastruktur (verifiziert im Code)

| Baustein | Ort | Bedeutung |
|---|---|---|
| Kanonische Tier-Tabelle | `backend/core/goal_priority_protocol.py::GoalPriorityProtocol.HEARING_TIER_MAP` + `verify_map_consistency()` (Anker: natuerlichkeit=1, waerme=2, transparenz=3, brillanz=4; jede PRIORITY_MAP-Goal braucht explizite Tier-Zuordnung) | **Vorhanden und bereits sync-getestet** — die Dominanz-Achse existiert |
| Gate | `backend/core/wohlklang_ordnung_gate.py::WohlklangOrdnungGate` (nutzt `hearing_tier()`) | Verletzungs-Erkennung vorhanden |
| Enforcer | `WohlklangOrdnungEnforcer.enforce()` — CAP (uniform, nutzlos bei Richtungs-Verletzungen) / ROLLBACK | Ersetzen durch konstruktiven Pfad (§4c) |
| Excellence-Quelle | `backend/core/excellence_optimizer.py::ExcellenceOptimizer` — DSP-Maßnahmen (harmonic_boost, modulation, micro_dynamics, OLA) mit **fixen MATERIAL_PROFILES-Konstanten** (`harm_boost_db`, `modulation_strength`, `target_cv_min`, …) | **Das sind die verbotenen festen Kappen** (§G188) — Haupt-Kalibrierungspunkt |
| Evidenz-Stärke-Pfad | `backend/core/gp_parameter_optimizer.py::get_optimizer().propose(material, n_init)` (from_memory ⇒ ≥1 frühere Beobachtung) | **Existierender** evidenzbasierter Mechanismus — heute ohne Ordnungs-Constraint |
| Per-Phasen-Messung | `result.metadata.phase_deltas` `{phase_id: {"delta": {goal: float}}}` + `scripts/wohlklang_modul_audit.py` (Schema-Fix committet `ac254cd1`) | Datenquelle für D1/D2 |
| Effektivitäts-Cache | `backend/core/phase_effectiveness_cache.py::record_phase_deltas` (Instanz-Scope, §V8) | Deterministischer Träger für Rekalibrierung |

## 4. Design (drei Änderungen, eine Reihenfolge)

### D1 — Lexikografisches Ziel-Constraint im ExcellenceOptimizer (Kern)

Der Optimizer bekommt eine **Feasibility-Projektion gegen `HEARING_TIER_MAP`**:
Vor Anwendung jeder Excellence-Maßnahme (harmonic boost, modulation, …) werden
die erwarteten Goal-Deltas (via `measure_all`-Delta-Messung, deterministisch
§G5) gegen die Dominanz-Regel geprüft. Verletzt eine Maßnahme die Ordnung
(verbessert Tier n ≥ 2 auf Kosten von Tier < n), wird ihre Stärke **zentral**
reduziert (ein gemeinsamer Reduktions-Punkt, §V7), bis der Kandidat
ordnungskonform ist oder die Maßnahme entfällt. Kein neues RNG, keine
phasen-individuellen Schwellen; die Tier-Tabelle bleibt die EINE Quelle
(§G9-Layout-EINE-Quelle-Muster).

### D2 — Zentrale Stärke-Kalibrierung ersetzt die festen Kappen

- `MATERIAL_PROFILES`-Konstanten werden **Init-/Fallback**, nicht die Stärke-Entscheidung.
- Primärpfad: GP-Proposal **unter lexikografischem Constraint** — der
  bestehende `gp_parameter_optimizer` erhält einen Feasibility-Filter
  (Vorschlag wird nur angenommen, wenn die gemessene Delta-Richtung die
  Ordnung respektiert); Unsicherheit der Messung skaliert die Stärke als
  Posterior-Zuverlässigkeit (§G188 — keine festen Prozente).
- Alle Stärke-Entscheidungen laufen über **eine** zentrale Stelle
  (Kalibrierungs-Hub), die D1 und D2 gemeinsam nutzt (§V7).

### D3 — Konstruktive Enforcement-Reparatur

Der CAP-Pfad wird ersetzt: Bei VIOLATION **einmalige ordnungskonforme
Neu-Optimierung** mit reduzierter Stärke (D1-Mechanik) statt uniformem
Blenden. ROLLBACK bleibt ausschließlich letzte Notfall-Stufe (z. B. wenn
keine ordnungskonforme Stärke > 0 existiert). Hörordnung §5a: konstruktive
Ordnungs-Konformität statt Verwerfen der gesamten Restaurierung.

## 5. Umsetzungsschritte (nach Audit-Ende — Pipeline bleibt bis dahin unverändert)

1. Modul-Audit (läuft) → Verursacher-Phasen der brillanz/separation-Pushes benennen.
2. Modus-B-Ablation der Befund-Phasen (bestätigt Kausalität).
3. D1 implementieren + Vertragstests (T1–T5 unten).
4. D2 implementieren (Kalibrierungs-Hub, GP-Constraint) + Vertragstests (T6–T8).
5. D3 implementieren (konstruktive Neu-Optimierung) + Vertragstests (T9–T11).
6. Re-Sweep (10 Titel): **Verletzungs-/Rollback-Zähler → 0** (öffnet das Gate).
7. Re-Kampagne (DRT-16-Beleg) + §4-Hörpakete (Hörsitzung entscheidet zuletzt).

## 6. Vertragstests (Mindestliste, Muster der bestehenden Suiten)

- **T1** Tier-Tabelle unverändert kanonisch (`verify_map_consistency` clean).
- **T2** D1: Maßnahme, die Stufe-1 senkt, wird auf Stärke 0 reduziert (synthetischer Delta-Vektor).
- **T3** D1: Maßnahme, die nur Tier-4 verbessert ohne Tier-1..3-Kosten, bleibt unverändert.
- **T4** D1 deterministisch: gleicher Input + gleiche Messung ⇒ identische Stärke (§G5).
- **T5** D1 never-worsen: kein Goal fällt unter seine Basis durch die Projektion.
- **T6** D2: GP-Vorschlag, der die Ordnung verletzt, wird verworfen/gefiltert.
- **T7** D2: Unsicherheit skaliert Stärke monoton (Posterior-Zuverlässigkeit), keine festen Prozent-Kappen (§G188).
- **T8** D2: MATERIAL_PROFILES wirken nur noch als Init/Fallback (Test: mit belastbarer Messung dominiert die Evidenz).
- **T9** D3: Richtungs-Verletzung ⇒ konstruktive Neu-Optimierung mit Stärke > 0 (kein Voll-Rollback), wenn machbar.
- **T10** D3: Restverletzungen nach D3 = 0 (Gate-verifiziert, wie bestehendes Muster).
- **T11** D3: Fallback-ROLLBACK nur, wenn keine ordnungskonforme Stärke > 0 existiert.

## 7. Abnahme-Kriterien (maschinell + Hör-Instanz)

- Re-Sweep: Verletzungs- und Rollback-Zähler = 0 bei nie schlechterem
  Goal-Niveau (Never-worsen).
- Zielformel: Rest-Defekte ≤ Maskierungsschwelle − 6 dB (messbar),
  Musik/Gesang unangetastet.
- §4-Verfahren: Hör-Sitzung entscheidet über den Wohlklang-Zuwachs
  (Hörordnung Ebene 3) — Metriken sind Zeugen.
- Gate-Öffnung: `aurik-wohlklang-system-gate` passiert erst bei Zähler → 0
  (kein SKIP mehr nötig).
