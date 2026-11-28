# D-K4-1 Evaluierung: Kandidaten-Test auf echtem Korpus-Clipping — alle drei verfehlt

**Datum:** 2026-11-27 · **Material:** regenerierter DRT-Clipping-Korpus (np.clip,
93. Perzentil, ~7 % pinned, Scanner: CLIPPING sev 0,5) · **Lizenz-Hinweis:**
A-SPADE-Auswertung ausschließlich zur Evaluation (NTT „for Evaluation"),
keine Auslieferung/Integration.

## 1. Ergebnis (alle Kandidaten erzwungen gemessen, mit Clean-Referenz)

| Kandidat | Q-Median | Harmonik-Proxy (Δ) | maxdiff | Verdict |
|---|---|---|---|---|
| PCHIP (Interpolation) | 0,000 | +0,0002 (flach) | 0,169 | ohne Wirkung |
| Sparse (A-SPADE-lite) | **+0,219** | **+0,221 (schlechter)** | 1,886 | Clipping ↓ ABER Verzerrung ↑ — Never-worsen-Gate lehnt zu Recht ab |
| **A-SPADE-Klassen v1** | **−0,630** | −0,0007 | 0,313 | **verschlimmert die Defektlast** (Q negativ) |

**Kein Kandidat erreicht Q ≥ 0,5.** Das Never-worsen-Gate (Harmonik-Proxy,
delta-basiert) hat in allen Fällen korrekt entschieden — die Kandidaten-
Qualität ist die Begrenzung, nicht die Steuerung.

## 2. Interpretation je Kandidat

1. **PCHIP:** glättet Plateaus (delta_flat_top positiv), lässt Verzerrungs-
   Energie unangetastet (Befund 27.11.). „Handschuh, keine Reparatur."
2. **Sparse:** erster positiver Q der Kampagne, aber mit Preis (Proxy +0,22,
   Overshoot 1,89). Die SOTA-Plan-Evidenz (THD-Gewinn 0,0472 → 0,0096) gilt
   für **lange** Flat-Top-Runs (≥ 50 ms / 6–12×-Bursts); der Korpus hat kurze
   Peak-Runs → Sparse-Hypothese gilt hier nicht. Der deaktivierte Sparse-Pfad
   („SDR-/Hörnahme ausstehend") ist für den Mildfall weiterhin korrekt deaktiviert.
3. **A-SPADE-Klassen v1:** Q −0,63 — die Rekonstruktion entfernt sich vom
   Clean. Verdacht: **Domänen-Mismatch** — trainiert auf MUSDB18-Vocals
   (`scripts/train_aspade_declipper.py`), getestet auf vollständigen Mixes.
   v1 = früher Checkpoint („Challenger"); das Modell ist auf dem Zielmaterial
   schlicht (noch) nicht gut.

## 3. Konsequenz (die Reparatur-Offensive braucht Training, nicht Steuerung)

Die Reihenfolge der Eingriffe ist jetzt durch Messung bestimmt:

1. **A-SPADE auf Mix-Domäne nachtrainieren** — die Infrastruktur liegt fertig:
   `scripts/train_aspade_declipper.py` + `models/applade/port/finetune_music.py`
   (Quick-Lauf MSE 0,501 verifiziert); der **neue DRT-Korpus ist jetzt
   trainingsgeeignet** (echtes Clipping + Clean-Tripel, 10 Titel + erweiterbar).
   Domäne: volle Mixes statt Vocals.
2. **Hör-Zertifizierung (D-K4-9)** der Metrik-Richtung — Q-Formel ist
   report-only bis Hör-Labels; die ersten drei Kandidaten sind so klar
   negativ, dass sich eine Zertifizierung erst am trainierten Modell lohnt.
3. **Flag bleibt AUS** (§v10.802): kein Flag-Flip ohne §SDR-Gate +
   Hör-Sign-off — die Evaluierung ist exakt der dafür vorgesehene Weg.
4. Lizenz-Frage für den Original-Port bleibt offen (NTT-Freigabe oder
   Eigen-Training; Eigen-Training ist der saubere Weg).

## 4. Anschluss: was diese Evaluierung zusätzlich beweist

- Das Never-worsen-Gate ist **kalibriert korrekt** (3/3 negative Kandidaten
  korrekt verworfen — die Kette „Proxy + Metrik" ist verlässlich).
- Die Q-Infrastruktur arbeitet (erste positive wie negative Werte sauber
  gemessen, mit Clean-Referenz, pro Klasse).
- Die Messgrundlage für das Training steht: Schaden/Clean/Tripel + Q als
  Fitnessfunktion.
