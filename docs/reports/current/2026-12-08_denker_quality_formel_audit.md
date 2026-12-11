# Denker-Qualitäts-Formel-Audit — D-K3-158 (b)

**Auftrag (D-K3-158):** quality_estimate-Gewichte gegen die Diskrepanz-Regel
prüfen (Energie-Proxy nur Schranke, nie Optimierungs-/Entscheidungsziel).

## 1. Befund — die Formel

Normative Formel (Spec 01 `01_musical_goals.md` Zeilen 98–100, `[RELEASE_MUST]`;
Spec 02 `02_pipeline_architecture.md` Zeilen 97–99/126; Umsetzung
`denker/aurik_denker.py` Zeilen 2972–2988):

```
quality_estimate = 0.40 * (1 - defect_severity) + 0.60 * (mos - 1) / 4
```

- **VERSA-Pfad (perzeptiver Zeuge):** `_mos_norm = (versa_mos - 1)/4`
  (kalibrierte Substitution, Pearson 0,74 vs. PQS-Gammatone — dokumentiert im Code).
- **Excellence-Fallback:** `excellence_score` als MOS-Proxy.
- **Neutral-Fallback:** 0,55 (≈ MOS 3,2) — und seit D-K3-158(a) hart
  signiert via `versa_fallback=True` + §V6-Warnung.

## 2. Entscheidungs-Verbraucher (vollständig gemessen)

| Verbraucher | Verwendung | Leitsatz-1-Bewertung |
|---|---|---|
| `backend/exporter.py:359` (`go_nogo_export_gate`, `GO_CAUTION`) | `quality_estimate < 0,55` → Export-Vorsicht „nicht hörkalibrierter Proxy“ | **Schranke, kein Optimierungsziel** — der Schwere-Term macht die Vorsicht konservativer (mehr Rest-Schaden ⇒ eher CAUTION), exakt die erlaubte Richtung |
| `denker/aurik_denker.py` (Zeilen 3053, 3091) | RT-/QE-**Penalties** senken die Schätzung | Strafe, keine Maximierung |
| Studioqualität-Entscheidung (Stufe 10, Sweep-Log: „VERSA MOS=4.997 … ✓ Studioqualität“) | läuft auf dem **perzeptiven Zeugen direkt**, nicht auf der Misch-Formel | konform |
| Ergebnis-Meta/UI (`quality_estimate`-Feld, HPI-Fallback) | Bericht | konform |

**Kein Pfad optimiert Richtung quality_estimate** — nirgends wird die
Schätzung maximiert oder als Ziel-Feedback verwendet (Feedback-Kette nutzt
musik_mos/defektlast separat). Der Schwere-Term ist damit ein
**Rest-Defekt-Kappe-Ingredient in einem Berichtswert**, kein
Wohlklang-Prädiktor in einer Entscheidung.

## 3. Urteil

- **Kein Code-Fix erforderlich.** Die Formel ist Spec-mandatiert
  ([RELEASE_MUST]-Pin) und wird exakt umgesetzt; der perzeptive Zeuge
  (VERSA) trägt das 0,60-Gewicht der Qualitätsaussage und alle
  Klang-Entscheidungen; der Energie-Term wirkt nur als konservative
  Schranke (CAUTION-Richtung).
- **Nicht-blockierende Empfehlung:** langfristig könnten Spec 01/02 den
  Schwere-Term als benannte „Rest-Defekt-Kappe“ von der Wohlklang-Schätzung
  trennen (zwei Felder) — reine Transparenz-Verbesserung, kein Konflikt.

## 4. Validierung

| Prüfung | Ergebnis |
|---|---|
| Verbraucher-Inventar (grep `quality_estimate` über `denker/`, `backend/`) | vollständig, kein Maximierungs-Pfad |
| `pytest tests/unit/test_dk360_denker_metadata_guard.py tests/unit/test_denker_sota_contracts.py` | **17/17 grün** (D-K3-158(a)-Änderungen) |
| Normativer Formel-Pin (`tests/normative/test_aurik_denker.py`, §8.1-Spec-Formel) | unverändert grün — Code folgt Spec |
