# Verzerrungs-Never-worse-Gate — D-K3-141 Schritt 2 (report-only)

**Datum:** 2026-12-05
**Schema:** `aurik.verzerrung_nw_gate/1` (Beleg: `2026-12-05_verzerrung_never_worse_gate.json`)
**Skript:** `scripts/verzerrung_never_worse_gate.py` (deterministisch, report-only)

## Zweck

Die THD-Analyse (Schritt 1) hat gemessen, dass die K3-Kette die
Verzerrungs-Metriken des Schadensmaterials praktisch nicht verbessert. Dieses
Gate macht die Zielgröße „Verzerrungs-Reduktion“ maschinell prüfbar:
Schaden→Restauriert-Paare aus `data/schadens_proben/` (45 Paare), Delta-Metriken
HNR / h5/h1 / Crest — gemessen an **denselben** Segment-Positionen in beiden
Dateien (Paar-Vergleichbarkeit, §G5 (copilot-instructions.md)).

## Schwellen (delta-basiert, Guard-Kalibrierung)

- **HNR-worsen:** ΔHNR < −3,0 dB — Repo-Norm
  `backend/core/dsp/hnr_guard.py::_HNR_DELTA_THRESHOLD_DB`.
- **h5/h1-Ausreißer:** Anstieg über Median + 3×MAD der Paarverteilung
  (keine erfundene absolute JND).
- **Crest-Verlust:** report-only (keine harte Schwelle).

Der einzige harte Zähler ist der HNR-worsen; alles andere ist Evidenz.
Kein Flag-Flip, keine Produktionsänderung.

## Ergebnis (45 Paare)

| Zähler | Wert |
|---|---|
| HNR-worsen (Δ < −3 dB) | **0/45** ✓ |
| HNR-verbessert (Δ > +3 dB) | **0/45** |
| ΔHNR-Median | +0,08 dB |
| h5h1-Ausreißer (Median+3×MAD) | **2/45** |
| Δh5h1-Median | 0,000 |

**h5h1-Ausreißer (ungerade Harmonik steigt messbar):**
- Music Delta - Rock (kompression): Δh5/h1 = **+0,561**
- Music Delta - Rock (lautheit): Δh5/h1 = **+0,561**

**Bestes ΔHNR:** Alexander Ross (hum) +0,37 dB — weit unter der
3-dB-Schwelle, also keine signifikante Verbesserung.

## Interpretation

1. **Never-worse-Boden ist gehalten:** Kein Paar verschlechtert HNR um die
   Repo-Schwelle; der Verzerrungs-Boden der Kette ist dokumentierbar sauber.

2. **Aber: Verzerrungs-Reduktion findet nicht statt.** 0/45 Paare verbessern
   HNR signifikant; der Median liegt bei +0,08 dB (Rausch-Niveau). Die
   Hörer-Wahrnehmung „Wohlklang weit entfernt“ ist damit messgestützt: Die
   Kette repariert Defekt-Klassen, aber keine Verzerrung.

3. **Konkreter Angriffspunkt:** „Music Delta - Rock“ mit kompression/lautheit
   zeigt den einzigen reproduzierbaren h5/h1-Anstieg (+0,561). Das ist der
   Kandidat für die Ursachen-Analyse, WELCHE Phase ungerade Harmonik addiert
   (nächster Schritt, §G15-Systemkohärenz: Wurzel vor Symptom).

## Nächste Schritte (D-K3-141 Schritt 3)

- Ursachen-Analyse der h5/h1-Erhöhung auf den beiden Ausreißer-Paaren
  (per-Phasen-Harmonik-Trace, Werkzeugbasis `thd_quellmaterial_analyse`).
- §4-Kandidaten für Verzerrungs-Reduktion benennen (Witness-Kanäle
  compression_artifacts/dynamic_compression_excess, Musik-Declip-Kopf) —
  Aktivierung bleibt §4/Hör-Instanz.
