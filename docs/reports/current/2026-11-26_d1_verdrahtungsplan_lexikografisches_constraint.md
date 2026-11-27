# D1-Verdrahtungsplan: Lexikografisches Constraint im ExcellenceOptimizer

**Datum:** 2026-11-26 · **Status:** Verdrahtungsplan, umsetzbar nach Modul-Audit-Ende
**Voraussetzungen:** Rekalibrierungs-Design D1 (`2026-11-26_rekalibrierung_design_lexikografische_staerke.md`), Hub `backend/core/strength_calibration_hub.py` (committet `2b288f63`), D3-Plan (`2026-11-26_d3_Implementierungsplan_konstruktive_reparatur.md`)

## 1. Ist-Lücke (exakt verifiziert, `backend/core/excellence_optimizer.py`)

Der Optimizer hat bereits einen Schritt-Guard — aber er fängt die Sweep-Verletzungen **nicht**, aus drei dokumentierten Gründen:

| Vorhanden (`_t61_guarded_transition`, Zeile ~1050) | Lücke |
|---|---|
| `_core_regressions_between(before, after)` (Zeile 378) prüft Schritt → Schritt | **Schritt-relativ statt Eingang-relativ**: kumulative Effekte über mehrere Maßnahmen + Pipeline-Phasen sind unsichtbar |
| `_CORE_GOALS` (Zeile 356) = 7 Ziele: artikulation, authentizitaet, natuerlichkeit, spatial_depth, timbre_authentizitaet, tonal_center, transient_energie | **brillanz, separation_fidelity, transparenz, waerme werden nicht getrackt** — genau die Sweep-Verletzungs-Quellen |
| `_CORE_DROP_THRESHOLD = 0.05` (Zeile 368, §v10.702 R4) | **Toleranz lässt kleine Drops pro Schritt durch** — sie kumulieren sich; und die **lexikografische Dominanz** (Tier n Gewinn auf Kosten Tier < n) wird nie geprüft |

**Folge (gemessen):** brillanz-Pushes (nicht getrackt) + kleine authentizitaet-Drops pro Schritt (< 0.05) ⇒ kumulativ Verletzung am Pipeline-Ende ⇒ Enforcer-Rollback (10/10).

## 2. Ziel der Verdrahtung

Nach JEDER Maßnahme (1 Spectral Continuity, 2 Micro-Dynamic Re-injection,
3 Harmonic Reinforcement, 4 OLA Edge Crossfade; Zeilen 1081/1108/1145/1171) wird
der **kumulative Delta-Vektor gegen den Ursprung** (Zustand vor Maßnahme 1) über
das kanonische Gate geprüft. Verletzt eine Maßnahme die lexikografische Ordnung
oder zieht sie den kumulativen Zustand in die Verletzung, wird ihre **Stärke
zentral reduziert** (§V7 (copilot-instructions.md), §G188 (GEBOTE.md)) oder die
Maßnahme entfällt — nicht erst am Pipeline-Ende zurückgeblendet.

## 3. Verdrahtungspunkte (exakt)

### 3a. Neue Hilfsfunktion (neben `_core_regressions_between`, Zeile ~378)

```python
def _ordnung_verletzt_kumulativ(
    ziel_deltas: dict[str, float],
) -> bool:
    """Lexikografische Ordnung des KUMULATIVEN Delta-Vektors (gegen Ursprung).

    Nutzt ausschließlich das kanonische Gate (Layout-EINE-Quelle §G9
    (copilot-instructions.md)) — keine zweite Tier-Tabelle, keine neuen
    Schwellwerte (§V7 (copilot-instructions.md)).
    """
    from backend.core.strength_calibration_hub import ordnungs_faehige_staerke

    return ordnungs_faehige_staerke(ziel_deltas) == 0.0
```

### 3b. Kumulativer Delta-Referenzpunkt (in `optimize()`, vor Maßnahme 1)

- Vor Schritt 1: `_goals_ursprung = _goals_step` (bereits vorhanden, Zeile ~1076).
- Nach JEDER Maßnahme (innerhalb des bestehenden `_t61_guarded_transition`-Blocks,
  der `_goals_step` aktualisiert): kumulativer Delta-Vektor
  `_delta_kum = _goals_step − _goals_ursprung` (per `compute_goal_deltas` aus
  `wohlklang_ordnung_gate` — dieselbe Funktion wie im Enforcer).

### 3c. Stärke-Reduktion an den Maßnahmen-Parametern (§G188)

Die Maßnahmenstärken sind bereits Instanz-Attribute (Zeilen 962–966:
`self._flux_smoothing_max`, `self._target_cv_min`, `self._modulation_strength`,
`self._harm_boost_db`, `self._ola_ms`):

- Bei Ordnungs-Verletzung NACH einer Maßnahme: die **Verursacher-Entscheidung**
  über `kalibriere({massnahme: _delta_kum})` aus dem Hub — Stärke 0.0 ⇒
  Schritt verwerfen (wie `_t61_guarded_transition` es tut), Stärke < 1.0 ⇒
  Maßnahmen-Parameter mit dem Hub-Faktor skalieren **und Schritt einmalig neu
  anwenden** (deterministisch, ein Re-Anwendungs-Versuch, §G5
  (copilot-instructions.md)).
- GP-Proposal (Zeilen 1010–1015) läuft künftig **durch** den Hub
  (Feasibility-Filter — D2), damit widersprüchliche GP-Vorschläge gar nicht
  erst die Schrittkette erreichen.

### 3d. Was NICHT angefasst wird

- `_CORE_GOALS`/`_CORE_DROP_THRESHOLD` bleiben (T6-1(A)-Vertrag, §v10.702 R4) —
  D1 ist eine **ergänzende** Ordnungs-Prüfung, kein Ersatz des Kernziel-Guards.
- Keine phasen-individuellen Schwellwerte (§V7 (copilot-instructions.md)); die
  Tier-Tabelle bleibt die EINE Quelle (`HEARING_TIER_MAP`, `goal_priority_protocol.py`).
- Die vier Maßnahmen-Funktionen (`_enhance_spectral_continuity`,
  `_inject_micro_dynamics`, `_reinforce_harmonics`, `_ola_crossfade_edges`)
  behalten ihre Signatur — die Stärke-Skalierung läuft über die vorhandenen
  Parameter/Attribute, nicht über neue Funktions-Flags.

## 4. Zusammenwirken mit D3 (Reihenfolge)

D1 (Optimizer, upstream) verhindert Verletzungen an der Quelle. D3 (Enforcer,
downstream) fängt Rest-Verletzungen konstruktiv ab. Beide nutzen denselben Hub
und dasselbe kanonische Gate — es gibt EINE Ordnungs-Logik im System (§G9
(copilot-instructions.md)).

## 5. Vertragstests (T1–T5 des Rekalibrierungs-Designs + 2 Integrationstests)

| Test | Assertion |
|---|---|
| T2 | Maßnahme, die kumulativ Stufe 1 senkt ⇒ Stärke 0 / Schritt verworfen |
| T3 | Maßnahme, die nur Tier-4 ohne Kosten verbessert ⇒ bleibt unverändert |
| T4 | Determinismus: gleiche Eingabe ⇒ gleiche Stärke-Entscheidung (§G5 (copilot-instructions.md)) |
| T5 | Never-worsen: nach der Schrittkette liegt kein Goal unter seiner Ursprungs-Basis |
| T14 (NEU, revidiert 27.11. nach Re-Sweep-Befund) | Kumulativ-Check: zwei je einzeln zulässige Schritte, die zusammen verletzen ⇒ der zweite Schritt bleibt UNVERÄNDERT (erbt nur die Verletzung; Kassieren unschuldiger Schritte deckte neue Verletzungen auf, Zähler 5→8) — kumulative Reparatur via D3-T14-Greedy im Enforcer |
| T15 (NEU) | `_core_regressions_between`-Verhalten unverändert (T6-1(A)-Regression) |

Test-Datei: `tests/unit/test_excellence_optimizer_ordnung.py` (neu).

## 6. Umsetzungsschritte (nach Audit-Ende, Reihenfolge)

1. Audit-Auswertung + Modus-B-Ablation (benennt die Verursacher-Maßnahmen/-Phasen).
2. D3 (Enforcer, konstruktiver Pfad) + T9–T13 — sofortiger Nutzen.
3. D1 (Optimizer, dieses Dokument) + T2–T5, T14–T15 — Verletzungs-Prävention.
4. D2 (GP-Feasibility-Filter im Hub) + T6–T8.
5. Re-Sweep: Zähler → 0 → `aurik-wohlklang-system-gate` öffnet sich ohne SKIP.
6. Re-Kampagne (DRT-16) + §4-Hörpakete/Hörsitzung (Hörordnung Ebene 3).
