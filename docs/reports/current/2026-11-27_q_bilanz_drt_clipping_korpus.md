# Q-Bilanz DRT-Clipping-Korpus (§G191, mit Clean-Referenz) — Standortbestimmung Reparatur

**Datum:** 2026-11-27 · **Korpus:** `data/klassen_paare/manifest_clipping.jsonl` (10 Tripel:
schaden / clean / restauriert, signal10) · **Metrik:** defektlast_lang (niedriger besser) ·
**Q = (Schaden − Restauriert)/(Schaden − Clean)** — Ziel `REPARATURQUOTE_ZIEL = 0,5`
(`backend/core/dsp/defekt_delta.py:52`)

## 1. Ergebnis (10 Titel, Q-Median je Klasse über alle Regionen)

| Klasse (Regionen im Schaden) | Q-Median | Δ-Median | Urteil |
|---|---|---|---|
| transient_smearing (5) | **+0,253** | +0,041 | bester Wert — **unter Ziel 0,5** |
| jitter_artifacts (39) | +0,136 | +0,025 | unter Ziel |
| tape_head_level_dip (24) | +0,040 | −0,000 | vernachlässigbar |
| sticky_shed_residue (9) | — | −0,001 | Null |
| groove_echo (23) | **−0,157** | −0,025 | **verschlechtert** |
| phase_rotation (27) | **−0,366** | −0,027 | **verschlechtert** |
| dynamic_compression_excess (13) | **−0,884** | −0,074 | **deutlich verschlechtert** |
| wow (5) | **−1,041** | −0,022 | **verschlechtert** |
| compression_artifacts (30) | **−1,004** | −0,054 | **deutlich verschlechtert** |
| tape_head_clog (4) | **−1,174** | −0,005 | **verschlechtert** |

**Q ≥ 0,5: 0 von 10 Titeln — das Ziel wird nirgends erreicht.**
7 von 12 Klassen sind NEGATIV (die Verarbeitung erhöht die Defektlast).

## 2. Zwei methodische Befunde (ebenfalls wichtig)

1. **Der DefectScanner findet das Korpus-Clipping NICHT als „clipping"** —
   die 190 Regionen wurden als andere Klassen klassifiziert (tape_head_level_dip,
   compression_artifacts, jitter…). Messblindstelle: die Scanner-Klassifikation
   muss das Rezept-Clipping erkennen, sonst ist die Zielkontrolle Q(Clipping)
   unmöglich. (Die obigen Q-Werte gelten daher für die ersatzweise detektierten
   Klassen — als Schadensbild der Verarbeitung aussagekräftig, als
   Klassen-Q nur eingeschränkt.)
2. **Die Q-Formel selbst kennzeichnet sich als Report-Only** (Hinweis im
   Beleg): „Richtungs-Zertifizierung über Hör-Labels (D-K4-9) erforderlich" —
   die menschliche Hörprobe bleibt die Zertifizierungs-Instanz.

## 3. Gesamtbild (Mensch + Maschine + Historie)

| Systemstand | Q (Clipping-Korpus) | Hör-Urteil |
|---|---|---|
| Alte Renderings (Korpus-`restauriert`) | meist **negativ** (aktive Verschlechterung) | „grottenschlecht" |
| Aktuelles System (Rollbacks 9–10/10) | **0,0** (Passthrough = Eingang = Ausgang) | „Briefbeschwerer" |
| **Ziel (Zielformel)** | **≥ 0,5 + Musik unangetastet** | Defekt weg, Musik unangetastet |

Damit ist die Standortbestimmung vollständig: Die Verteidigungskette verhindert
Schaden (Passthrough statt Verschlechterung), aber **repariert wird nirgends**.
Zwischen Q=0 (heute) und Q≥0,5 (Ziel) liegt die gesamte Reparatur-Offensive.

## 3b. Ehrlichkeits-Korrektur (27.11., späterer Befund — die Zuschreibung war falsch)

Der Abschnitt 2 nennt eine „Messblindstelle des Scanners" — das war der
falsche Adressat. Die Kettenaufklärung (abends) zeigte: **das REZEPT ist die
Wurzel, nicht der Scanner.** `tanh(8·x)` erzeugt SAETTIGUNG (Peak-Schulter,
kein Pile — Band-Pile-Ratio 0,87 vs. Limiter 23), und der Scanner
klassifiziert das korrekt als SOFT_SATURATION („erhalten, nicht reparieren")
— gestützt durch die Vertragstests test_10/test_53 (tanh ≠ Clipping). Drei
unabhängige Befunde bestätigen dieselbe Wahrheit: der Deklipper repariert
tanh-Schaden nicht (PCHIP +0,0004), der Scanner findet kein Clipping (korrekt),
Q(Clipping) ist unmessbar (weil keines da ist). **Fix:** das Rezept erzeugt
jetzt echtes Clipping (np.clip an der Decke — identische Samples, M1-Erkennung,
interpolierbar); validiert: DefectType.CLIPPING severity 0,500, 2364 Regionen.
Die Vertragstests blieben grün (53/53).

## 4. Konsequenz (die Reparatur muss neu gebaut werden — nicht nur gesteuert)

Die bisherige Kette (PCHIP/Sparse/ASPADE/CQT-Diff) erreicht selbst erzwungen
keine positive Q (Experiment 27.11.: +0,0004 auf Real-Material). Der Weg:

1. **Scanner-Rezept-Erkennung** fixen (Messgrundlage — ohne sie ist Q(Clipping)
   blind).
2. **Wirksamen Reparatur-Kandidaten bauen/finden** (ML-Declipping oder
   verbesserte Rekonstruktion) — der einzige verbleibende Hebel nach dem
   PCHIP-Beweis. `models/`-Bestand prüfen (musik_declip = nur Eval-Artefakte).
3. **Erst wenn Q ≥ 0,5 gemessen ist**: Re-Hörprobe (Zertifizierung) →
   Re-Sweep → Gate-Öffnung.
