# D3-Implementierungsplan: Konstruktive Ordnungs-Reparatur statt Voll-Rollback

**Datum:** 2026-11-26 · **Status:** Implementierungsplan, umsetzbar nach Modul-Audit-Ende
**Voraussetzung:** `docs/reports/current/2026-11-26_rekalibrierung_design_lexikografische_staerke.md` (D3-Entwurf)
**Begründung:** `docs/reports/current/2026-11-26_befund_cap_pfad_unmoeglich_vollrollback.md` (CAP-Befund)
**Vertragstests:** T9–T11 des Rekalibrierungs-Designs

## 1. Ziel

Bei Ordnungs-Verletzung (VIOLATION) nicht mehr pauschal verwerfen
(ROLLBACK, blend_factor 0.0 = Ausgabe = Eingabe), sondern **konstruktiv
neu gewichten**: den verursachenden Beitrag drosseln, die übrigen behalten.
ROLLBACK bleibt ausschließlich letzte Notfall-Stufe (Hörordnung §5a
konstruktive Ordnungs-Konformität).

## 2. Warum Konstruktiv möglich ist, obwohl CAP unmöglich ist (Kern-Mathematik)

- **Ganzer Kandidat vs. Eingang blenden** (CAP, `blend_with_reference`):
  `alpha·K + (1−alpha)·E` skaliert den gesamten Delta-Vektor `K−E` mit
  alpha — das **Vorzeichen-Muster** (z. B. brillanz +, authentizitaet −)
  bleibt bei jedem alpha > 0 ⇒ Verletzung nie behebbar (bewiesen 26.11.,
  deshalb 10/10 Voll-Rollbacks).
- **Einzelnen Beitrag drosseln** (D3): Ist der Kandidat die Summe von
  Beiträgen (Phasen/Excellence-Maßnahmen) `K = E + Σᵢ bᵢ`, so skaliert
  `bⱼ → s·bⱼ` nur den Beitrag j. Die übrigen Beiträge bleiben ⇒ der
  Gesamt-Delta-Vektor **ändert sein Vorzeichen-Muster**. Ein Verletzungs-
  verursachender brillanz-Push (bⱼ) kann so entfernt werden, während
  nützliche Reparatur-Beiträge erhalten bleiben. Genau das ist der
  konstruktive Hebel.

## 3. Datenbasis (bereits vorhanden, Schema verifiziert)

| Daten | Ort | Nutzen |
|---|---|---|
| Per-Phasen-Goal-Deltas | `result.metadata.phase_deltas` = `{phase_id: {"delta": {goal: float}}}` (§v10.14 P3; Harness-Fix `ac254cd1`) | Identifiziert pro Phase, wer brillanz/separation auf Kosten Stufe-1 pusht |
| Per-Phasen-Audio-Snapshot | `unified_restorer_v3.py::_phase_pre_snapshot` (Zeile ~1955/20136) | Ermöglicht Beitrag-Rekonstruktion ohne vollen Re-Run |
| Zentrale Stärke-Logik | `backend/core/strength_calibration_hub.py::kalibriere` (committet `2b288f63`) | Ordnungs-Fähigkeit × Evidenz je Beitrag — EINE Stelle (§V7 (copilot-instructions.md)) |
| Verletzungs-Erkennung | `WohlklangOrdnungGate.evaluate` (kanonisch, Layout-EINE-Quelle §G9 (copilot-instructions.md)) | Akzeptanz-Prüfung des neu gewichteten Kandidaten |

## 4. Änderungsschnittstellen (exakt)

### 4a. `backend/core/wohlklang_ordnung_gate.py` — Enforcer bekommt konstruktiven Pfad

`WohlklangOrdnungEnforcer.enforce()` (Zeile ~360): neuer Parameter

```python
def enforce(
    self,
    goal_deltas: dict[str, float] | None,
    *,
    threshold: float | None = None,
    blend_probe: Callable[[float], dict[str, float] | None] | None = None,
    beitraege: dict[str, np.ndarray] | None = None,        # NEU (D3)
    beitrag_deltas: dict[str, dict[str, float]] | None = None,  # NEU (D3)
) -> OrdnungEnforcementResult:
```

Algorithmus bei VIOLATION (Reihenfolge fix, deterministisch §G5
(copilot-instructions.md)):

1. **Konstruktiver Pfad** (nur wenn `beitraege` + `beitrag_deltas` vollständig):
   - Pro Beitrag j: `sⱼ = kalibriere({j: beitrag_deltas[j]})` — Ordnungs-
     Fähigkeit (0.0 = Beitrag verletzt allein ⇒ entfernen, 1.0 = unschädig).
   - Kandidat' = Eingang + Σⱼ sⱼ·bⱼ (oder äquivalent: Beiträge mit sⱼ=0.0
     weglassen).
   - Delta' messen (Blend-Probe-Mechanik wiederverwenden, alpha=1 auf
     gewichtetem Kandidaten) ⇒ Gate-Verdikt + Never-worsen prüfen.
   - **Akzeptanz (streng, wie bestehende Prädisposition):**
     (a) Gate-Verdikt PASS/NOT_APPLICABLE, (b) kein Goal unter seiner Basis,
     (c) `residual_violations == 0`.
   - Bei Akzeptanz: `action="REWEIGHT"`, `blend_factor=1.0`,
     `enforced_deltas=Delta'`, Events mit deutscher Begründung (§G8
     (copilot-instructions.md)) — inkl. welcher Beitrag gedrosselt wurde.
2. **Scheitert 1** (kein zulässiger Satz sⱼ oder Daten unvollständig):
   bestehender CAP-Pfad (bleibt als Zwischenstufe erhalten).
3. **Scheitert 2:** ROLLBACK (unverändert, letzte Notfall-Stufe).

`OrdnungEnforcementResult` bekommt `action="REWEIGHT"` als neuen Wert
(dokumentiert im Dataclass-Docstring) + `gedrosselte_beitraege: dict[str, float]`
für Forensik/Metadaten.

### 4b. `backend/core/unified_restorer_v3.py` — Aufruf-Stelle (Zeile ~17638)

Die Aufruf-Stelle reicht die Beiträge durch:

- `beitraege`: aus dem Phasen-Lauf gesammelte Audio-Beiträge (Snapshot-
  Differenzen `out − in` je Phase aus `_phase_pre_snapshot` bzw. der
  Phase-Result-Kette; Shapes wie `restored_audio`).
- `beitrag_deltas`: aus `result.metadata.phase_deltas` (flaches
  `{phase_id: {goal: float}}`, Schema-Fix `ac254cd1` — direkt nutzbar).
- Fallback: sind Beiträge/Snapshots nicht verfügbar (z. B. Sonderpfade),
  wird `beitraege=None` übergeben ⇒ alter Pfad (CAP→ROLLBACK), unverändert.

### 4c. `backend/core/strength_calibration_hub.py` — unverändert

Der Hub bleibt die EINE Stelle; D3 nutzt `kalibriere()` direkt. Keine neuen
Schwellwerte, keine phasen-individuellen Kappen (§V7 (copilot-instructions.md),
§G188 (GEBOTE.md)).

## 5. Nicht-Ziele (explizit, Schutz der Verträge)

- **KEIN** `AURIK_PHASE_AUSLASSEN` im Produktionspfad (research-only-Vertrag,
  6 Vertragstests). Die Drosselung läuft über die zentrale Stärke-Logik.
- **KEINE** phasen-individuellen Schwellwerte (§V7 (copilot-instructions.md) Workaround-Verbot).
- **KEINE** Änderung der Tier-Tabelle (`HEARING_TIER_MAP` — Layout-EINE-Quelle §G9 (copilot-instructions.md)).
- **KEINE** neuen RNG/Zeitabhängigkeiten (§G5 (copilot-instructions.md)).
- Blend-Probe-Mechanik (measure_all je Stufe) bleibt für CAP erhalten.

## 6. Vertragstests T9–T11 (+ 2 Zusatztests)

| Test | Assertion |
|---|---|
| T9a | Richtungs-Verletzung mit identifiziertem Verursacher ⇒ `REWEIGHT` (Stärke > 0 für unschädliche Beiträge), KEIN Voll-Rollback |
| T9b | Verletzender Beitrag (allein schon verletzend) ⇒ auf 0.0 gedrosselt, übrige Beiträge erhalten |
| T10 | Nach REWEIGHT: `residual_violations == 0` und Gate-Verdikt PASS (wie bestehendes Muster) |
| T11 | Ohne Beitrags-Daten (Scheitern des konstruktiven Pfads) ⇒ ROLLBACK als Fallback (unverändert) |
| T12 | Determinismus: gleiche Beiträge + gleiche Deltas ⇒ identische Drosselungs-Entscheidung (§G5 (copilot-instructions.md)) |
| T13 | Never-worsen: nach REWEIGHT liegt kein Goal unter seiner Basis |

Test-Datei: `tests/unit/test_wohlklang_reweight.py` (neu, Muster der
bestehenden Enforcer-Suites; rein funktional mit synthetischen Delta-/
Beitrags-Vektoren — keine Modelle).

## 7. Reihenfolge der Umsetzung (nach Audit-Ende)

1. Audit-Auswertung: Verursacher-Phasen der brillanz/separation-Pushes benennen.
2. Modus-B-Ablation: Kausalität bestätigen (welche Phase muss gedrosselt werden).
3. D3 implementieren (4a + 4b) + T9–T13 — **zuerst**, weil er sofort aus
   „10/10 Rollbacks“ echten Nutzen macht, unabhängig von der genaupen
   Verursacher-Identität.
4. D1 verdrahten (Hub → ExcellenceOptimizer, Maßnahmen-Ebene) + T1–T8
   Integrationstests — verhindert Verletzungen an der Quelle.
5. Re-Sweep (10 Titel): Verletzungs-/Rollback-Zähler → 0, Never-worsen,
   Zielformel-Rest ≤ Maskierungsschwelle − 6 dB.
6. §4-Hörpakete + Hörsitzung (Hörordnung Ebene 3 entscheidet zuletzt).

## 8. Abnahme-Kriterien (maschinell + Hör-Instanz)

- Re-Sweep: `REWEIGHT`-Rate hoch, ROLLBACK-Rate ≈ 0, Zähler → 0.
- Nie schlechteres Goal-Niveau (Never-worsen) bei REWEIGHT.
- Gate-Öffnung: `aurik-wohlklang-system-gate` passiert ohne SKIP.
- Hör-Sitzung: Wohlklang-Zuwachs bestätigt (Metriken sind Zeugen, §3
  hoerordnung.instructions.md).
