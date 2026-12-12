# Blind-A/B-(2AFC-)Runde n=150 — Hör-Instanz-Kalibrierung (persönlicher Ohr-Prior)

> **Terminologie (2026-12-12, D-K3-173 (c)):** Die Urteile sind Blind-A/B-Paarvergleiche (2AFC) ohne
> Hidden Reference und Anker — formal **kein MUSHRA** (ITU-R BS.1534-3). Der Dateiname bleibt aus
> Verweisgründen; das Ergebnis ist ein 2AFC-Befund eines Hörers, keine MUSHRA-Zwischenabnahme.


**Datum:** 2026-11-28 · **Hör-Instanz:** blindes A/B (Seiten per Seed 42 verlost,
10-s-Mittel-Ausschnitte, MUSDB18-HQ-Test-Mixes als Originale, Defekt-Varianten
rausch/bandlimit/saettigung) · **n = 150 Urteile** (2AFC-Urteilszahl; die n≥30-Konvention des MUSHRA-Panels betrifft Hörer, nicht Urteile eines Hörers)

**Belege:** `docs/reports/current/2026-11-28_ohr_urteile_mushra150.json`
(Urteile, `aurik.ohr_urteile/1`), `models/ohr/ohr_prior.json`
(`aurik.ohr_prior/2`, Seed 42, log_loss 0,6885, n_labels 149, 16/16 Tests grün).

## Ergebnisse (A = Original, B = Defekt-Variante)

| Variante | Original (A) | Defekt (B) | Gleich | Lesart |
|---|---|---|---|---|
| bandlimit | 50 | 0 | 0 | Bandlimit-Defekt klar hörbar schlechter |
| rausch | 49 | 0 | 1 | Rausch-Defekt klar hörbar schlechter |
| saettigung | 32 | 18 | 0 | **knapp** — 36 % bevorzugen die gesättigte Variante |

## Hör-Befund der Instanz (wörtlich festgehalten)

> „Bei der Sättigung ist festzuhalten, dass bei allen Songs ein Mittelwert
> zwischen A und B sehr gut klingen würde. Es war immer eine sehr knappe
> Entscheidung bei der Sättigung zwischen A und B."

**Einordnung (§5b.4 (hoerordnung.instructions.md)):** Das ist der erste
**menschliche Beleg für ein Teildosis-Optimum** — weder Volldosis (B) noch
Null-Dosis (A) ist für Sättigung optimal, sondern ein Zwischenwert. Genau die
Semantik der Dosis-Sucher (kontinuierliche `DOSIS_STUFEN`, Befund 28.11.,
`docs/reports/current/2026-11-28_dosis_solver_wohlklang_ordnung.md`) und der
§5b.4-Kalibrierungsauftrag („Dosierungs-Kurve ist Konvention; Kalibrierung
gegen Hör-Befunde über den Ordnungs-Sweep und das §4-Verfahren"). Der Befund
geht als Kalibrierungs-Anker in die Schwellen-/Dosis-Kalibrierung ein.

## Gelernte Prior-Gewichte (Bradley-Terry über 7 Metriken)

musik_mos **+0,43** · defektlast **+0,36** · loudness_phon +0,14 · sii +0,10 ·
roughness_asper +0,06 · fluctuation_vacil ≈ 0 · sharpness_acum −0,11.

Die beiden zertifizierten Metriken (Spearman 0,95) dominieren den persönlichen
Prior — konsistent mit dem Richtungs-Fix D-K3-89.

## Konsequenzen

- **D-K4-4 (F8) / D-K4-11 (F15) / MUSHRA-Proxy:** Die n≥30-Voraussetzung ist
  erfüllt — die Präferenz-Orakel-Trainings (F8/F15) sind jetzt planbar
  (GPU-Fenster), der Proxy-Kalibrierungs-Weg ist geöffnet.
- Kein Flag-Flip, keine Klang-Änderung — der Prior ist Zeuge (§7
  (hoerordnung.instructions.md)), kein Richter.
