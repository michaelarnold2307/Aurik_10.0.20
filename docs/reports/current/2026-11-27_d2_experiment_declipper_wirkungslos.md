# D2-Experiment: Warum der Deklipper nicht repariert — drei Schichten aufgedeckt

**Datum:** 2026-11-27 · **Material:** Boogie Woogie Mama (Hörpaket, flag_aus) ·
**Methodik:** Direkt-Experimente auf demselben Material wie Hörprobe + Q-Paar-Messung

## 1. Die drei Schichten der Unterdosierung (nacheinander aufgedeckt)

| Schicht | Befund | Status |
|---|---|---|
| **(1) Stärke-Caps** | 0,25-Cap für „phase_07" (breiter Treffer) drosselte den Deklipper mit — Harmonic-Restoration-Silence-Workaround, der Deklipper fälschlich mitgetroffen. §G188 (GEBOTE.md) verbietet solche Pauschal-Kappen. | **BEHOBEN** (`fdfb838c`: Caps auf `phase_07_harmonic_restoration` eingegrenzt) |
| **(2) Interne Veto-Kette** | Der Deklipper hat 5 Reparatur-Kandidaten (PCHIP, Sparse, ASPADE, ASPADE-klassisch, CQT-Diff) — der Harmonik-Proxy verwirft ALLE (§D-K3-97 Wahrheits-Passthrough, `reason: never_worsen_proxy`). Bei 8.749 Clip-Runs liefert die Phase unverändertes Audio zurück. | Untersucht (Experiment 2+3) |
| **(3) Reparatur-Algorithmen** | **Entscheidungsexperiment:** PCHIP erzwungen ⇒ Audio ändert sich deutlich (maxdiff 0,23), ABER clipping-Delta nur **+0,0004** (38 Regionen, 0 % über JND) und Harmonik-Proxy +0,00031 (flach). **Der Kandidat repariert tatsächlich nicht.** | **URSACHE BESTÄTIGT** |

**Schlussfolgerung:** Das Veto ist ERLICH (sein Proxy-Urteil stimmt mit der
Q-Messung überein: +0,00031 ≈ +0,0004 ≈ null). Die Unterdosierung ist kein
Steuerungs-Problem, sondern ein **Algorithmus-Problem**: die vorhandenen
Rekonstruktions-Kandidaten können die Clipping-Schäden dieses Materials nicht
beheben.

## 2. Warum die Algorithmen scheitern (Material-Befund)

- Clip-Threshold 0,999, 52.142 Clipped-Samples (10,9 %), 8.749 Clip-Runs,
  einzelne Runs bis 2.045 Samples (42 ms!) — **extrem lange Verluste**.
- Bei 42-ms-Clips ist die Wellenform physikalisch zerstört — Interpolation
  (PCHIP) glättet, rekonstruiert aber nicht. §G190 (GEBOTE.md, Kat. XXV):
  „Physikalische Grenzen sind zu akzeptieren (kein Verstoß)".
- Quelle: 320-kbps-YouTube-Rip (1977) — vermutlich **Mastering-Clipping /
  Limitierung**, nicht klassischer ADC-Übersteuerungs-Schaden. Solches
  „natürliches" Clipping ist kaum rekonstruierbar.

## 3. Wo die +0,095 des Produktionspaars herkamen

Das Flag-an-Paar zeigte +0,095 — aber der Deklipper lief (siehe Schicht 2)
im Passthrough. Das Delta stammt also aus **anderen Teilen der
UV3-Verarbeitung**, nicht aus dem Deklipper. Für die Attribution: die
Flag-Variable des Hörpakets toggelt den Produktionspfad-Zweig, nicht
isoliert den Deklipper.

## 4. Konsequenz für D2 (neue Zielsetzung)

1. **Messgrundlage wechselt:** Das Q-Ziel (≥ 0,5) ist auf **synthetisch
   beschädigtem Material mit Clean-Referenz** prüfbar (DRT-Korpus
   `data/schadens_proben` + Clean-Quellen) — dort ist Reparatur messbar
   und Q berechenbar. Das Hörpaket-Material (extremer Real-Schaden) ist für
   den Q-Nachweis ungeeignet (keine Clean-Referenz + teils irreparabel).
2. **Algorithmus-Front:** Für **reparierbaren** Schaden (kurz/mittel lange
   Clipping-Runs, kontrollierte Rezepte) braucht es wirksame Rekonstruktion
   (stärkere Kandidaten: ggf. ML-Declipping-Modell `models/klassen_koepfe/
   musik_declip` existiert!); für irreparablen Schaden gilt §G190 (Grenze
   akzeptieren) + bestmögliche Milderung.
3. **Veto-Logik bleibt** (sie ist korrekt) — aber die Kandidaten-Liste ist
   der Hebel: mehr/bessere Kandidaten ⇒ häufiger ein akzeptierter Repair.

## 5. Sofort-Maßnahmen (nächste Schritte)

1. **Q-Messung auf dem DRT-Korpus** (synthetische Rezepte, Clean-Referenzen
   vorhanden): Q je Klasse — dort ist das Ziel Q ≥ 0,5 real prüfbar.
2. **musik_declip-ML-Modell testen** (`models/klassen_koepfe/musik_declip`)
   als zusätzlicher Kandidat im Deklipper — der Algorithmus-Hebel.
3. Hörprobe auf **synthetischem** Material (kontrollierter Schaden) — dort
   ist „Defekt weg?" überhaupt hörbar entscheidbar.
