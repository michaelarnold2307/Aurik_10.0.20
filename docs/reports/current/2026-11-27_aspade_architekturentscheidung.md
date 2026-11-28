# A-SPADE-Architekturentscheidung: Domänen-Konditionierung statt Modell-Vervielfachung

**Datum:** 2026-11-27 · **Anlass:** D-K4-1-Evaluierung (Q −0,63 Domänen-Mismatch),
Frage „2–3 Modelle (Musik/Vocals/Voll-Mix)? Position vor/nach STEM? Höherwertiger
Ansatz?" · **Basis:** SOTA-Plan 12.09.2026, Korpus-Evaluierung 27.11.

## 1. Befunde, die die Entscheidung tragen

1. **Keine STEM-Verarbeitungsstufe in Aurik:** HTDemucs/BSRoFormer dienen der
   *Messung* (separation_fidelity-Goal) und Vocal-Verarbeitung; die Pipeline
   verarbeitet den Voll-Mix durchgehend. „A-SPADE nach STEM" würde eine neue
   Verarbeitungsstufe erfordern — große Architekturänderung ohne Notwendigkeit.
2. **v1-Misserfolg ist Domänen-Mismatch:** trainiert auf MUSDB18-Vocals
   (Q −0,63 auf Mixes). Das Netz lernt „Gesangs-Wellenform-Prior"; auf
   instrumentalen Mixes halluziniert es den falschen Inhalt.
3. **Determinismus-Grenze (§G5 (copilot-instructions.md)):** die
   Qualitäts-Spitze 2026 (Diffusion/SGMSE-Declipper) scheidet aus
   (Sampling). Die deterministische Unrolled-ADMM-Familie (A-SPADE,
   TASLP 2023, Top-Rankings SDR-Challenges) ist der beste *erlaubte* Pfad —
   keine Einschränkung auf Mittelmaß.
4. **MSE ≠ Q:** das Finetune-Quick-Lauf-Resultat (MSE 0,501) optimiert
   Sample-Abstand, nicht die Abnahme-Größe Q/Defektlast.

## 2. Entscheidung

**EIN domänen-konditionales A-SPADE statt 2–3 getrennter Modelle — früh in der
Pipeline (phase_07, Quell-Schaden-Reparatur).**

### Modell (eine Datei, mehrere Domänen)
- `AspadeProximalNet` (dilatierter Conv1d-Stack) um **Domänen-Konditionierung**
  erweitern (FiLM/AdaLN auf die ResBlocks — kleiner, deterministisch
  erhaltender Eingriff): ein Domänen-Embedding {Voll-Mix, Vocal, Instrumental,
  Einzelinstrument} steuert den Wellenform-Prior.
- Vorteile gegenüber 3 Modellen: geteilte Low-Level-Features (Clip-Rekonstruktion
  ist domänenunabhängig), Domäne als Prior-Schalter; **dateneffizienter**
  (seltenere Domänen profitieren von geteiltem Wissen); ein Deployment,
  ein Update, eine Lizenzfrage.
- Bei Mischmaterial (Alltagsfall) liefert die Konditionierung weiche
  Übergänge statt harter Modell-Grenzen.

### Position (vor der Trennung — Quelle zuerst)
- Clipping ist **Quell-Schaden** (ADC/Mastering). Reparatur gehört an den
  Kettenanfang (phase_07, `distortion_repair`):
  1. Trennung arbeitet auf **repariertem** Input (Clip-Artefakte verwirren
     Separation-Metriken und -Modelle).
  2. Spätere Phasen stören die Wellenform-Rekonstruktion nicht.
  3. Per-Stem-Rekonstruktion + Merge erzeugt eigene Artefakte (Kanten,
     Phasen) — der Aufwand überwiegt den Domänen-Gewinn, sobald das Modell
     selbst domänen-konditioniert ist (Punkt 1 ersetzt Punkt 2).

### Training (die zwei größten Hebel liegen hier)
1. **Korpus = Ziel:** vollständige Mixes (neuer DRT-Korpus + MUSDB18-HQ-Mixes)
   + Vocals (MUSDB18-Vocals) + Instrumental-Stems — Clipping-Schaden per
   Rezept (adaptives np.clip, Schwere-Grauwerte 3–30 % pinned), Clean als
   Ziel. Domänen-Labels parallel.
2. **Verlust = Abnahme-Größe:** Q/Defektlast-orientierter Verlust
   (geclipte Regionen gewichtet) + Sample-MSE als Fußnote — nicht
   umgekehrt. Optional: Proxy-THD als regularisierender Term (die
   Never-worsen-Metrik, die das Deployment-Gate prüft, ist dann schon
   im Training sichtbar).
3. **Fitness = Q auf Holdout** (≥ 0,5 als Abnahme) — dieselbe Metrik wie
   die Abnahme, kein Train-/Test-Klaffen.

## 3. Was diese Entscheidung NICHT ändert

- §G5 Determinismus: inferenz-deterministisch (Feed-Forward-UNet-Architektur,
  kein Sampling) — unverändert erfüllt.
- Never-worsen-Gate (Harmonik-Proxy, delta-basiert) bleibt die Deploy-Wache
  — 3/3 negative Kandidaten korrekt verworfen, die Wache ist verlässlich.
- Flag-Regel §v10.802: kein Flag-Flip vor §SDR-Gate + Hör-Sign-off — die
  Evaluierungskette (Q + Hörprobe) ist der dafür vorgesehene Weg.

## 4. Nächste Schritte (in Reihenfolge)

1. Konditionierungs-Erweiterung von `AspadeProximalNet` (FiLM/AdaLN) +
   Vertragstests (Determinismus, Fallback ohne Embedding).
2. Trainingskorpus generieren (DRT-Rezept auf MUSDB18-Stems/-Mixes, Schwere-
   variierung) + Domänen-Labels.
3. Training mit Q-Verlust; Holdout-Q ≥ 0,5 als Abnahme.
4. Hör-Sign-off (D-K4-9) → Flag-Flip → Re-Sweep → Gate-Öffnung.
