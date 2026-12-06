# THD-/Verzerrungs-Analyse Quellmaterial — D-K3-141 Schritt 1

**Datum:** 2026-12-05
**Schema:** `aurik.thd_analyse/1` (Beleg: `2026-12-05_thd_quellmaterial_analyse.json`)
**Skript:** `scripts/thd_quellmaterial_analyse.py` (deterministisch, §G5 (copilot-instructions.md))

## Ausgangslage

Hörer-Feedback 2026-12-05 (Hör-Sitzung D-K3-113): Quellmaterial stark
übersteuert/verzerrt, Wohlklang weit entfernt. Die digitale
Clipping-Hypothese war bereits widerlegt (204 Dateien, 0 Clipping-Samples,
normale Pegel — `2026-12-05_clipping_analyse.json`). Offene Frage: Wo sitzt
die Verzerrung, und reduziert die K3-Kette sie?

## Methode

Je Datei 3×30-s-Segmente an den Quantilen 25/50/75 % der **aktiven**
100-ms-RMS-Frames (≥ −40 dBFS). Fixe Positionsbruchteile treffen bei
null-gepaddeten Dateien ins Leere — Befund während dieser Analyse: Die
Clean-Referenz hat bei 50 %/75 % 30 s digitale Stille (deshalb
aktivitätsbasierte Segmentwahl, im Skript dokumentiert).

Metriken (Wiederverwendung statt Neubau):
- HNR (dB): `backend/core/dsp/hnr_guard.compute_hnr` (ACF-basiert, Boersma vereinfacht)
- Harmonik-Profil H2–H5 relativ zu H1 + Signatur-Klassifikation:
  `backend/core/dsp/tube_harmonic_fingerprint.detect_tube_harmonic_fingerprint`
  („clip“ = ungerade Harmonische dominant = Verzerrung)
- True-Peak 4×-Oversampling (Crest-Faktor), Kurtosis, Skewness,
  Spektral-Flatness, HF-Anteil > 15 kHz, Zero-Crossing-Rate, Flat-Top-Läufe.

Vergleichsgruppen: Clean-Referenz (`data/cantus_pairs/train/Alexander Ross -
Goodbye Bolero__clean.wav`), 45 Schadens-Proben, 45 restaurierte Versionen
(`data/schadens_proben/`).

## Ergebnisse (Gruppen-Mediane)

| Gruppe | n | HNR [dB] | h3/h1 | h5/h1 | Kurtosis | Crest [dB] | Clip-Signatur |
|---|---|---|---|---|---|---|---|
| Clean-Referenz | 1 | **6,88** | 0,986 | 0,233 | 2,88 | 20,22 | 0 % |
| Schaden | 45 | **−1,70** | 0,917 | 0,342 | 0,29 | 13,76 | 0 % |
| Restauriert | 45 | **−1,55** | 1,000 | 0,419 | 0,27 | 13,59 | 0 % |

## Befunde

1. **Das Basismaterial selbst ist harmonisch dicht.** Die Clean-Referenz
   zeigt h3/h1 ≈ 0,99 und h5/h1 ≈ 0,23 bei HNR 6,9 dB — die
   Produktions-Sättigung des Original-Mixes ist messbar. Die
   Hörer-Wahrnehmung „Quellmaterial verzerrt“ ist damit messgestützt,
   nicht nur subjektiv.

2. **Schadens-Proben verlieren massiv an Harmonie-Dynamik:** HNR fällt von
   6,9 dB (clean) auf −1,7 dB (Schaden) — Rauschen/Defekte dominieren über
   den harmonischen Anteil; Crest-Faktor sinkt 20,2 → 13,8 dB
   (Dynamik-Verlust durch Schädigung).

3. **Die K3-Kette reduziert die Verzerrungs-Metriken praktisch nicht:**
   - HNR: −1,70 → −1,55 dB (+0,15 dB, sub-auditiv/marginal)
   - h5/h1: 0,342 → **0,419** (ungerade Harmonische steigen tendenziell —
     Einzelfall Music Delta Rock (kompression): 0,295 → **0,856**)
   - Crest: 13,76 → 13,59 dB (minimaler weiterer Dynamik-Abbau)
   - Clip-Signatur: 0 % in allen Gruppen.

   Die Reparatur-Kanäle (Witness-Köpfe) zielen auf spezifische
   Defektklassen, **nicht** auf Verzerrungs-Reduktion als Zielgröße. Die
   Messung bestätigt: Ein solches Ziel existiert im Signalpfad nicht.

## Interpretation für D-K3-141

Schritt 1 (THD-Analyse) ist erledigt. Der Befund begründet Schritt 2
(„Verzerrungs-Reduktion als K3-Zielgröße“) empirisch: Verzerrung ist im
Quellmaterial messbar, und die Kette mindert sie nicht — in Einzelfällen
steigt ungerade Harmonik sogar an (h5/h1). Kandidaten-Richtungen für
Schritt 2 (autonom vorbereitbar, Aktivierung bleibt §4):
- Verzerrungs-Never-worse-Boden auf den hier gemessenen Metriken
  (HNR-Delta, h5/h1, Crest) über `data/schadens_proben`-artige Paare.
- Verzerrungs-relevante Witness-/Declip-Kanäle als Kandidaten mit
  A/B-Hörproben nach §4-Verfahren vorbereiten.

**Einschränkung:** Die Harmonik-Ratios sind auf Vollmixen gemessen
(F0-Schätzung auf dem Mix, Instrumenten-Überlagerung verfälscht h2–h5).
Die Gruppen-Mediane über 45 Dateien sind robust; Einzeldatei-Werte sind
orientierend.
