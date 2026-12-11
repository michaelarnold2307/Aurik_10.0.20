# Delta-Analyse der Schaden-Siege — Ursachen-Karte für die Eingriffs-Senkung

**Datum:** 2026-12-11 · **D-K3-167 / §0b-Schritt-1-Vorarbeit (Tier 0)**
**Werkzeug:** `scripts/analysiere_schaden_siege_deltas.py` (deterministisch,
Best-Lag-Kreuzkorrelation, 100-ms-Frames; Beleg
`2026-12-11_schaden_siege_delta_analyse.json`).

## 1. Kernbefund — drei unabhängige Signale für „zu viel, zu global, mit Artefakten"

| Messgröße | Befund | Deutung |
| --- | --- | --- |
| **Änderungs-RMS** | −12,4 … −18,1 dB | die Änderung liegt nur 12–18 dB UNTER dem Musiksignal — die Pipeline schreibt den Titel substantiell um |
| **Flächigkeit** | 0,49 … **1,00** | 50–100 % aller 100-ms-Frames tragen Änderungs-Energie > 10 % des Signal-RMS — Bearbeitung fast überall, NICHT defekt-lokal (raum 1,00; hum 0,99) |
| **Änderungs-Crest** | 13,9 … **19,5** (Music Delta) | impulsive Änderungs-Spitzen — die Kette FÜGT Artefakt-Transienten ein (vinyl 5,3 / Snowmine 3,9 als Ausnahme) |
| **Envelope-Korrelation** | ≈ 0,0 … 0,3 | die Änderung folgt NICHT dem Signalverlauf — es wird unabhängig vom Inhalt bearbeitet (raum 0,00) |

## 2. Woran die Modus-B-Messung blind ist

D-K3-110 (Modus B) erklärt 31 Phasen für „neutral" (avg_maxabs < 0,001 auf
19 Goal-Dimensionen) — trotzdem liegt die Gesamt-Änderung hier bei −13 bis
−18 dB. **Schluss:** die 19 Goal-Dimensionen sehen beliebige
Wellenform-Änderungen nicht; „Phase neutral" heißt nicht „Phase lässt das
Audio unangetastet". Das Preference-Ohr misst genau diese blinde Fläche —
deshalb sind Präferenz-Paare die nötige Zusatz-Schranke (§0b R-7:
Metrik-Kalibrierung, nie das Ohr).

## 3. Die eine Restaurierungs-Entscheidung als Kontrast

pitch_drift (Alexander Ross, B gewinnt) ist ebenfalls flächig (0,81) mit
ΔRMS −15,4 dB — aber Pitch-Korrektur ist global per Definition und wird hier
vom Ohr angenommen. Die Unterscheidung liegt nicht in der Flächigkeit,
sondern in der **Hörbarkeit des eingeführten Kollateralschadens** (Crest 5,5
statt 16–19).

## 4. Konsequenz für die Tier-1-Welle (nach Sweep-Green)

1. **Clean-Region-Freeze zuerst:** außerhalb getriggerter Defektregionen muss
   die Ausgabe bits/perzeptiv identisch zum Eingang sein — macht Schaden-Siege
   strukturell unmöglich.
2. **Globale Phasen rezept-selektiv abschalten** (EQ-/Dereverb-/Loudness-/
   SBR-Kette) — die 31 „neutralen" Phasen sind die ersten Kandidaten; Messung
   mit DIESEM Delta-Werkzeug (ΔRMS ↓, Flächigkeit ↓, Crest ↓) + Präferenz-Paar.
3. **Präferenz-Nachtest je Rezept** (kammfilter + mp3_128 zuerst) gegen
   Wiener-Baseline (R-5) + §4-Hör-Abnahme.
