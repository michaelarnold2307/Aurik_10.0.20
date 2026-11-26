# Ablations-Befund: partielle Kausal-Bestätigung + Attribution-Gap

**Datum:** 2026-11-26 · **Paarvergleich:** Baseline `2026-11-26_wohlklang_modul_audit.jsonl` vs `/tmp/ablation_p67_ergebnis.jsonl`
**Titel:** `Snowmine - Curfews (kassette)_restauriert.wav` (gewählt: stärkster p67-Effekt, p67_brill=+1.0000, Baseline VIOLATION)
**Ablation:** `AURIK_PHASE_AUSLASSEN=phase_67_crackle_texture_removal`, gleicher Harness + Seed 42

## 1. Ergebnis des Paarvergleichs

| | Baseline (mit p67) | Ablation (ohne p67) |
|---|---|---|
| Verletzungen | 10 | **8** |
| Rollback | ja | ja |
| p67 brillanz | +1.0000 | abwesend (Ablation mechanisch wirksam) |
| violated_goals | listening_fatigue, natuerlichkeit, separation_fidelity, transparenz, waerme | natuerlichkeit, separation_fidelity, timbre_authentizitaet, transparenz, waerme |
| instrumentierte Einträge | 41 | **26** |

**Bewertung (ehrlich):**
- **Teil-Bestätigung:** p67 ist ein echter Verursacher (10 → 8 Verletzungen, listening_fatigue-Muster weg).
- **ABER:** Die Verletzung verschwindet NICHT — und die Rest-Verletzungen (brillanz/listening_fatigue → Stufe-1/2/3) werden von **keiner instrumentierten Phase** getragen (Phasen-Summe brillanz ≈ +0.00002). Der verursachende Push kommt aus einem **nicht in `phase_deltas` abgebildeten Pfad**.

## 2. Das Attribution-Gap (Kern-Befund)

**Starker, aber noch nicht final bewiesener Verdacht: der ExcellenceOptimizer.**
Begründungskette:
1. `phase_deltas` instrumentiert nur die **Phasen-Schleife** (`_phase_deltas`,
   `unified_restorer_v3.py`) — der ExcellenceOptimizer (`excellence_optimizer.py`)
   läuft **außerhalb** dieser Schleife und ist dort nicht sichtbar.
2. Seine Maßnahme `harmonic_boost` ist der brillanz-Push-Mechanismus (D1-Code-
   Analyse) — genau die noch unerklärte Rest-Verletzung.
3. Die D1-Ist-Lücke zeigte bereits: brillanz/separation/transparenz werden vom
   Schritt-Guard der Optimizer-internen Schrittkette nicht getrackt.
4. Nach p67-Ablation bleibt das brillanz-Muster erhalten, obwohl keine Phase es
   erklärt ⇒ Quelle außerhalb der Phasen = Optimizer (oder Mess-Pfad).

## 3. Zweiter Befund: Ablation verändert die Pipeline-Mitläufer

Die Ablation ließ **15 weitere Einträge entfallen** (phase_glue_stage,
phase_ambience_polish, coalition:tape_transport/vocal_production, phase_23/41/
48/49/50/53/56/59/61/63). Die Phasen-Teilnahme ist zustandsabhängig
(`_resolved_defects_accumulator`, dokumentiert im Handover) — **eine
Einzel-Phasen-Ablation ist daher kein reiner „Beitrag-Wegfall"**, sondern ein
neu geplanter Pipeline-Lauf. Für D3 (Per-Kontributor-Reparatur) bedeutet das:
die Beitrags-Rekonstruktion darf sich NICHT nur auf `phase_deltas` verlassen,
sondern braucht Audio-Beiträge/Snapshots (D3-Plan §4b warnt bereits davor).

## 4. Konsequenz für die Reihenfolge (Plan-Anpassung, §G15 begründet)

Der D3-Plan §7 sah D3 vor D1. Der Befund **invertiert die Reihenfolge**:

1. **D1 ZUERST** (lexikografisches Constraint + Maßnahmen-Tracking im
   Optimizer): adressiert den un-instrumentierten Verursacher an der Quelle
   **und schließt gleichzeitig das Attribution-Gap** — die Maßnahmen-Deltas
   werden dann in den Metadaten sichtbar („excellence:harmonic_boost" o. ä.).
2. **DANACH D3** (konstruktive Reparatur der Phasen-Beiträge wie p67).
3. **Re-Sweep** → Zähler → 0.

Begründung: Würde man zuerst D3 bauen, reparierte es die Phasen-Beiträge (p67),
nicht aber den Optimizer-Push ⇒ Re-Sweep bliebe bei Verletzungen ⇒ Gate zu.
D1 zuerst behebt den verbleibenden Verursacher und macht die Messung vollständig.

## 5. Offene Punkte (nicht weggediskutiert)

- Der Optimizer-Verdacht ist **stark indirekt** — er wird durch D1s
  Instrumentierung direkt bestätigt oder falsifiziert (Maßnahmen-Deltas
  sichtbar ⇒ Zuordnung eindeutig).
- Falls D1-Instrumentierung einen ANDEREN Verursacher zeigt (z. B.
  Feedback-Chain/MAS-Iterationen), gilt derselbe Mechanismus: kumulativer
  Ordnungs-Check + Beitrag-Tracking.
