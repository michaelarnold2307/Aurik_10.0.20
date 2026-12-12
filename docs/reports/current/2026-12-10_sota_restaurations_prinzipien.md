# SOTA-Restaurations-Prinzipien 2026 — Literatur-Synthese (Optimum aus früher und heute)

**Datum:** 2026-12-10 · **Auftrag:** Literatur in die Vorgaben/Specs übernehmen,
die die gewünschten Resultate optimal begünstigt — das Optimum aus früher und
heute in der optimalen Kombination — und umsetzen.
**Recherche:** arXiv-API (eess.AS/cs.SD, submittedDate absteigend, abgefragt
2026-12-10) + Einzelabrufe; klassische Referenzen aus dem Bestand.

## 1. Ausgangsbefund (Hör-Instanz, Sitzung 6a312f03eb48, 2026-12-10)

**Einordnung nach dem Re-Audit:** Dies ist die historische Synthese. Das folgende
24:7 mischt 16 echte Paare und 15 Rezept-Kontraste, nicht 31 unabhängige
Restaurationsvergleiche. Der damalige Vorschlag einer generativen Pflicht ab
8 ms in §§4–6 ist durch [R-3](../../../.github/copilot-instructions.md) ersetzt.
Gründe und Gegenprobe: [Re-Audit](../spec_evidence/2026-12-12_sota_literatur_audit.md).

Balancierte Preference-Paare (45× Schaden vs. restauriert, Seiten balanciert,
Anker 8/8 gültig): **24× Schaden, 7× Restaurierung** (p=0,003, signifikant
Richtung Bestand; Beleg `output_audio/hoersitzung/sitzung_pref/ergebnis/
hoerbeleg_pref_balanciert.json`). Die Pipeline verschlechtert diese Proben
hörbar — Verstoß gegen die Zielformel („mehr Bearbeitung als nötig ist ein
Verstoß, kein Optimum“).

## 2. Klassiker = Schranken, nicht SOTA

Boll (1979, spektrale Subtraktion) und Ephraim & Malah (1984, MMSE-STSA)
bleiben gültig als **untere Referenz und Sicherheits-Boden**, sind aber nicht
mehr Stand der Technik für Ziele. Gültig bleiben außerdem: Vaseghi & Rayner
(1990, Click-Modelle), Godsill & Rayner (*Digital Audio Restoration*),
Zwicker & Fastl (Maskierung), ITU-R BS.1534 (MUSHRA).

## 3. Moderne SOTA-Linien (2024–2026) — verifiziert per arXiv-Abruf

1. **RESTORE — steuerbare semantische Zerlegung statt rigider Mappings.**
   Chen, Thompson, Heilemann (arXiv 2609.28683): rigide „degradiert→sauber“-
   Mappings erzwingen Entscheidungen darüber, welcher Inhalt entfernt wird.
   Lösung: Zerlegung in Vocals/Musik/Hiss/Transienten/Residual + HF-Extension
   mit hörbar steuerbaren Gains (FAD 12,13 VGGish, Steuerbarkeit Spearman > 0,91,
   50× Echtzeit). **Erklärt exakt den 24:7-Befund.**
2. **SimDPS — generatives Inpainting.** Turland, Moliner, Välimäki
   (arXiv 2611.11522, ISMIR 2026): Similarity-Guided Diffusion Posterior
   Sampling übertrifft RePaint/DPS auch subjektiv. Basis lokal vorhanden
   (SGMSE+, Richter et al. 2023).
3. **MiDiff — strukturelle Prioren früh.** Aspis, Gannot (arXiv 2610.38619):
   MIDI-konditionierte Diffusion, FAD −47 %; Prior wirkt nur als
   Netz-Konditionierung, nicht als Post-Filter.
4. **Koops et al. (arXiv 2608.03721, ISMIR 2026) — „weniger ist mehr“ messbar:**
   eine Transport-Vektor-Addition im Codec-Latent erreicht Leistung auf Höhe
   großer Diffusionsmodelle → einfachste strukturierte Baseline immer messen.
5. **NPU-ASLP (arXiv 2610.15464, CCF-AATC 2026):** 2,95 M Parameter +
   1 572 h challenge-kalibrierte Degradations-Simulation schlagen große Modelle
   → **Degradations-Simulator ist der Datenhebel, Parameterbudget kein Mangel.**
6. **MPASCNet (arXiv 2610.16416):** Magnitude-Phase-Aware Restoration für MP3
   (6,49 M Parameter) — Phase explizit modellieren statt ignorieren.
7. **Flow Matching für historische Musik (arXiv 2610.00607):** end-to-end
   Latent-Flow-Matching mit realitätsnaher Degradationskette übertrifft
   HMR-Baselines auch subjektiv.
8. **MetricGAN+ (Fu et al. 2021, weiterhin SOTA-Muster):** nicht-differenzierbare
   Metrik (PESQ) als GAN-Ziel = „Loss = Metrik“ → überträgt sich auf musik_mos/
   Preference-Orakel (deckungsgleich mit DRT-8/10-Re-Train, D-K3-154).

## 4. Norm-Verdichtung R-1…R-7 (Übernahme in die Vorgaben)

- **R-1 Minimal-Eingriff:** Eingriff nur auf hörbaren Defekt der eigenen
  Klasse; Standard-Eingriff = 0 (Audibility-Trigger). Ganz-Signal-Mappings
  verboten, wo Zerlegung möglich ist.
- **R-2 Trennen statt Entfernen:** vor jeder Entfernung separieren; als
  Musik klassifizierte Anteile werden nie gedämpft, höchstens rekonstruiert.
- **R-3 Rekonstruieren statt interpolieren:** Lücken > 8 ms (Dropouts, Splices,
  Bandlücken) über generatives Inpainting (SGMSE+-Basis, Seed §G5);
  Interpolation nur §V6-Fallback.
- **R-4 Hörgestützter Loss:** ML-Reparatur-Training trägt musik_mos/
  Preference-Orakel als Ziel (MetricGAN+-Muster); L1/L2 allein unzulässig.
- **R-5 Simulation statt Größe:** Degradations-Simulator vor Parameter-Zahl;
  jede generative Stufe gegen die einfachste Baseline (Wiener/Latent-Vektor)
  messen, bevor sie in Produktion darf.
- **R-6 Prior früh:** strukturelle Prioren als Netz-Konditionierung, nie als
  Post-Filter.
- **R-7 Zeugen-Kalibrierung:** widerspricht eine Metrik der Hör-Instanz, wird
  die Metrik kalibriert — nie das Ohr (Hörordnung §7, D-K3-154).

## 5. Umsetzungs-Reihenfolge (gebucht)

1. Rezept-Aufschlüsselung der 24 Schaden-Siege → Eingriffs-Senkung dort
   (§V7: zentral, kein Phasen-Workaround).
2. R-1/R-2 in die Phasen-Guards; R-3 Inpainting-Pfad auf SGMSE+-Basis.
3. R-4 läuft bereits (Witness-Re-Train DRT-8/10); Preference-Orakel-Re-Train
   mit den 31 frischen Urteilen (7:24).
4. R-5: bestehende Modelle defekt-spezifisch feintunen; jede Änderung gegen
   Wiener-Baseline messen.
5. Spec-Integration: R-1…R-7 als §0b in `.github/copilot-instructions.md`
   (Evidenzblock + spec_drift-Baseline-Regeneration) + AGENTS.md §7.

## 6. Gesamtsystem-Integration (ineinandergreifend, nicht Einzel-Specs)

R-1…R-7 bilden mit dem Bestand EIN System mit festen Übergabeverträgen:

```
Eingang
  │ 1. Voranalyse: Defekt-Scanner (65 Typen) klassifiziert je Region
  │    die Klasse + Audibility (Maskierungsschwelle, Zwicker/Fastl)   [R-1]
  ▼
  │ 2. Zerlegung: Stems/Defekt-Residual (HTDemucs/BSRoFormer)          [R-2]
  │    — als Musik klassifizierte Anteile sind unantastbar
  ▼
  │ 3. Reparateur je Klasse, Eskalationsleiter je Region:              [R-1/R-5]
  │    a) DSP-Minimal-Eingriff (Standard-Eingriff = 0)
  │    b) ML-Kopf der Klasse (kleines Modell, defekt-spezifisch)
  │    c) generatives Inpainting NUR für Lücken > 8 ms (SGMSE+)        [R-3]
  │    Prior: Stems/Transkription konditionieren das Netz,             [R-6]
  │    nie als Post-Filter
  ▼
  │ 4. Perzeptuelle Schranken (fail-closed):                           [R-4/R-7]
  │    a) Blind-Paar Restauriert ≥ Schaden (perzeptiver Never-worsen)
  │    b) Volltitel-gepaarte Messung (DRT-8) mit musik_mos/Orakel
  │    c) Gegenprobe auf fremdem Song (Materialunabhängigkeit)
  │    — verschlechtert eine Stufe, wird sie zurückgenommen
  ▼
  │ 5. Re-Synthese: Gain-Steuerung je Komponente (RESTORE-Prinzip)     [R-2]
  │    + Glue als vorletzte Phase (§III)
  ▼
  │ 6. Export: CD-Rauschprofil → POW-r-Dither (layout-dual)            [§V5]
Ausgang (16/24-bit, deterministisch §G5)
```

**Verzahnung mit dem Bestand (kein Widerspruch):** R-1 = Zielformel
„mehr Bearbeitung als nötig ist ein Verstoß“ + D-K3-154-Leitsatz 3
(Audibility-Trigger); R-2/R-3 = UV3-Phasen-Ordnung (PIM-first, RLP-last);
R-4 = Zielformel-Verdrahtungs-Vertrag + DRT-8/10 (musik_mos ist der
richtungszertifizierte Teacher, D-K3-161-Volltitel-Arm); R-5 = §III.9
(kleine lokale Modelle, Paritätsnachweis); R-6 = ML-Domänen-Registry
(§III.11, Struktur vor Sprache); R-7 = Hörordnung §7 (Metrik-Ohr-Diskrepanz).
Damit ist §0b keine Parallel-Norm, sondern die System-Klammer über die
bestehenden Einzel-Regeln — genau das geforderte „optimal ineinandergreifende
Gesamtsystem“.
