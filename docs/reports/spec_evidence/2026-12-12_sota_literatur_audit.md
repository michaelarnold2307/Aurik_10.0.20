# Spec-Evidenzbericht: SOTA-Literatur-Audit 2026-12-12 (Dither-Umsetzung, BS.1770-5, MUSHRA, R-3)

**Datum:** 2026-12-12
**Geänderte Specs/Normen:** `.github/copilot-instructions.md` (§V5, §III.8, §IV Zeile 4, §0b R-3),
`AGENTS.md`, `SPEC.md`, `.github/GEBOTE.md` (§G16; BS.1770-4→-5 in §G36/§V20/§G103),
`.github/specs/03_cognitive_modules.md`, `.github/specs/04_dsp_standards.md` (§4.1b, Dithering-Block, Literatur),
`.github/specs/05_material_system.md`, `.github/instructions/hoerordnung.instructions.md`,
`docs/guides/MUSHRA_STUDIENPROTOKOLL.md`, `docs/literature.md`.
**Anlass:** Auftrag, die Vorgaben/Specs gegen den Stand der Fachliteratur 2026 zu prüfen und Veraltetes
durch aktuelle Lösungen zu ersetzen. Nutzer-Vorgabe zum Dither: „Die Vorgaben und Specs müssen SOTA
Stand 2026 sein. In diesem Fall gilt §4 nicht.“ — der Code wurde deshalb umgesetzt, nicht nur der Text.

## Befunde und Umsetzung

- **F-D1 Dither (D-K3-171, D-K3-134):** Der Kern `powr_dither.py` formte nur das Dither-Spektrum, ohne
  Fehlerrückführung; Fehler weiß, höherer Klirr als TPDF (−70 dBFS: −48,4 dB vs. TPDF −55,8 dB), Rauschdichte
  2–5 kHz nur −9 dB statt der behaupteten −14 dB. **Ersatz:** TPDF (±1 LSB) in der Fehlerrückführung, minimalphasiges
  NTF-FIR 8. Ordnung (LPC auf der Ruhehörschwellen-Empfindlichkeit), deterministisch (§G5), numba/Python-Pfad bit-identisch.
- **F-D2 libsndfile-Raster (bei der Umsetzung gefunden, am Round-Trip gemessen):** libsndfile 1.2.2 bildet
  float→PCM per `floor(x·2^(bit−1))` ab. Ein Raster ×(2^(bit−1)−1) hätte negative Samples um 1 LSB verschoben
  (vorzeichenabhängiger Fehler = Klirr); der Kern quantisiert deshalb auf k/2^(bit−1), Bereich
  [−2^(bit−1), 2^(bit−1)−1]. Auch der TPDF-Ersatzpfad im Exporter rundet jetzt auf dieses Raster (vorher −0,5 LSB Gleichanteil).
- **BS.1770-4 → -5:** ITU führt -4 als „Superseded“, -5 (11/2023) gilt (Textkorrektur, Messkern unverändert).
- **MUSHRA:** BS.1534-3 nennt keine Mindestzahl; n ≥ 30 ist Aurik-Konvention. Mid Anchor (7 kHz) und
  Post-Screening-Regeln ergänzt; `scripts/build_mushra_stimuli.py` baut jetzt Low- und Mid-Anchor.
- **R-3:** Die erste Gegenüberstellung „20/50/375–1500 ms vs. 8 ms“ vermischte Detektion und Routing. Ersetzt durch den folgenden Re-Audit-Befund; 8 ms sind keine wissenschaftliche Eingriffsgrenze.

## Quellen (Verifikationsgrad)

- Lipshitz, Wannamaker, Vanderkooy, JAES 40(5), 1992 (Dither in der Schleife) — 🟢 klassisch, nicht neu geprüft.
- Wannamaker et al., IEEE TSP 48(2), 2000 — 🟢 klassisch, nicht neu geprüft.
- ITU-R BS.1770-5 (11/2023), BS.1534-3, BS.1116-3, ISO 226:2023 — 🟢 Statusseiten geprüft.
- Research-Lauf (Details in Register D-K3-174): Apollo arXiv:2409.08514, MSR-Challenge arXiv:2601.04343,
  Restore-dann-Separate arXiv:2610.08284, SimDPS arXiv:2509.16342 — überwiegend Abstracts gelesen (🟡).
- Verifizierte Dither-Literatur 2024+: nicht gefunden (⚪).

## Statistik/Messung

Messskript: `scripts/dither_abnahme_messung.py --fail-on` (997-Hz-Ton bzw. Rauschen, 48 kHz, Seed 42/1/2/3, 16 und 24 bit)
und Round-Trip-Pins in `tests/unit/test_powr_dither_noise_shaping.py`.

| Größe (16 bit, 48 kHz) | alter Kern | neuer Kern | TPDF |
|---|---|---|---|
| Klirr −70 dBFS | −48,4 dB | −64,3 dB | −54,6 dB |
| Klirr −90 dBFS | −21,1 dB | −44,3 dB | −36,0 dB |
| Rauschdichte 2–5 kHz vs. TPDF | −9 dB | −16,9 dB | 0 |
| Rauschdichte 10–20 kHz vs. TPDF | — | +9,4 dB | 0 |
| ATH-gewichtet vs. TPDF (16/24 bit) | ≈ −9 dB | −13,1 / −13,1 dB | 0 |
| Kleinsignal-Gain 0,3 LSB | 0,57 | 1,00 | 1,00 |
| Fehler-RMS | — | 1,17 LSB | 0,50 LSB |

60 s Stereo: 0,26 s. Tests: 14 neue Kern-Pins, `test_dither_gate_fail_on` (6), Export-/PCM16-Pfade grün.

## Pflichtfelder

- Spec-Datei: `.github/copilot-instructions.md`, `.github/specs/04_dsp_standards.md`, `.github/specs/05_material_system.md`
- Abschnitt: §V5, §III.8, §IV; Dithering-Block
- Änderungstyp: Korrektur (Anspruch → Ist-Zustand) mit Code-Umsetzung des SOTA-Verfahrens
- Alte Regel: „POW-r Type 3“-Dither mit ≥ 14 dB (24 bit) bzw. −14 dB (2–5 kHz) unter TPDF
- Neue Regel: TPDF in Fehlerrückführung mit NTF 8. Ordnung; Gate ATH-gewichtet ≥ 6 dB unter TPDF und Kleinsignal-Gain ≥ 0,9; Raster k/2^(bit−1)
- Hypothese: Fehlerrückführung mit Dither in der Schleife macht den Fehler signalunabhängig und verschiebt Rauschen aus dem empfindlichen Band
- Referenzen/Standards: Lipshitz/Wannamaker/Vanderkooy JAES 1992; Wannamaker et al. IEEE TSP 2000; ITU-R BS.1770-5; BS.1534-3
- Datensätze/Szenarien: synthetische 997-Hz-Töne (−70/−90 dBFS), Gauß-Rauschen, 0,3-LSB-Sinus; 16 und 24 bit
- Umfang (n): 2–60 s je Messung, 4 Konfigurationen je Kern; deterministisch
- Primärmetrik: Klirr (THD) und ATH-gewichtete Rauschdichte gegen TPDF
- Effektstärke: Klirr −70 dBFS −9,7 dB gegenüber TPDF; 2–5 kHz −16,9 dB; ATH-gewichtet −13,1 dB
- 95 %-CI: nicht anwendbar, die Messung ist deterministisch (fester Seed, keine Stichprobe)
- Signifikanztest + p-Wert: nicht anwendbar, deterministische Messung ohne Zufallsstichprobe; eine Hörstudie steht aus
- Seed(s): 1, 2, 3, 42 (Messungen); Exportseed aus sha256 des Audioinhalts (§G5)
- Commit: wird beim Commit festgelegt (Arbeitsstand auf f8a4dcfe)
- Skript/Befehl: `.venv_aurik/bin/python scripts/dither_abnahme_messung.py --seconds 20 --fail-on`
- Artefaktpfade: `tests/unit/test_powr_dither_noise_shaping.py`, `scripts/dither_abnahme_messung.py`, `backend/core/dsp/powr_dither.py`
- Risiko für P1/P2: kein Eingriff in Musik/Gesang; Fehler < −88 dBFS, Round-Trip verlustfrei. Das geformte Spektrum (+9,4 dB bei 10–20 kHz, +2,0 dB A-gewichtet) ist nur messtechnisch belegt
- Risiko für Artefakte: Export-Bytes ändern sich bewusst (Nutzer-Entscheidung); Klirr sinkt, Rauschen wandert zu > 10 kHz
- Bekannte Unsicherheiten: Hörstudie zum geformten Spektrum fehlt (`vorbelegung_hoerpanel_offen`); 2024+-Dither-Literatur nicht gefunden; Zahlenäquivalenz BS.1770-4→-5 aus Sekundärquellen
- Rollback-Kriterium: Gate `--fail-on` oder Round-Trip-Pin rot; Rückfall auf `apply_powr_dither_feedback` (1. Ordnung) als Baseline
- Entscheidung: umgesetzt
- Maintainer Sign-off: Die Nutzer-Ausnahme „in diesem Fall gilt §4 nicht“ betrifft die Dither-Umsetzung. Ein Hörpanel-, Merge- oder Release-Sign-off ist nicht belegt.
- Datum: 2026-12-12

## Reibungs-Check §G15 (copilot-instructions.md)

Determinismus (§G5): Seed aus Audioinhalt, numba = Python bit-identisch, kein Live-System-Zustand. Kein
neuer Rollback-Pfad, Kanal-Unabhängigkeit (Stereo-Test), Layout channels-last wie zuvor am Exporter.
Konsumenten (`audio_exporter`, `bridge_audio`, `bridge_pipeline`) laufen unverändert über dieselbe API;
Export-/Preview-Tests grün.

## Nachtrag 2026-12-12: weitere SOTA-Umsetzungen (D-K3-169 C5/C6/C7/B4, D-K3-173 c)

- **C5 BMLD (Hörordnung §4):** Das Modell hob die Schwelle für kohärente Reste an (N0S0 = NπS0 = 6 dB) — physikalisch umgekehrt. Ersatz: Equalization-Cancellation (Durlach 1963; `interaural_cues.bmld_release_db`), Schwelle wird um die Freisetzung **gesenkt** (N0S0 0 dB, NuS0 2,78 dB, NπS0 Cap 6 dB). Test `test_cross_ear_bmld_release`, Harness-Invariante 21. Kein Produktionsverbraucher ⇒ Export-Bytes unverändert.
- **C7 ComfortGuard:** Sharpness-Proxy mittelt über alle 8192-Sample-Frames statt nur der ersten; Spec 04 §4.11 und Spec 16 §16.2.2 angepasst. Schwellen unverändert, aber klangwirksam; kein eigener Hör- oder Release-Sign-off aus der Dither-Ausnahme ableitbar.
- **B4 Kalibrierannahme:** eine dBFS→SPL-Annahme (0 dBFS ≡ 100 dB SPL, `zwicker_loudness.DB_SPL_FULL_SCALE`) statt 90/94/100 dB. Absolute Sone-Differenzen sind nicht invariant: beim eingesetzten Umrechner ergeben 50→60 dB 2,0 sone Differenz, 60→70 dB dagegen 4,0 sone. Die interne Bezugsannahme ersetzt keine kalibrierte Wiedergabekette.
- **C6:** toter Schalter `enable_cd_noise_profile` entfernt (§G4 kennt keinen Opt-out).
- **D-K3-173 (c):** 2026-11-28-Hörbericht als Blind-A/B-/2AFC-Befund gekennzeichnet (formal kein MUSHRA).
- **Bewusst offen:** B6 (SII ist für Musik nicht definiert; relativer Proxy bleibt), D-K3-173 (a) (Lückenschwellen brauchen Messung 8–300 ms), A2/A4 (Panel), E1 (externe Benchmarks).
- Reibungs-Check §G15: Determinismus unverändert (reine Funktionen), kein neuer Rollback-Pfad, Stereo-Layout (2, N) geprüft, Tests grün (siehe Abschlussmeldung).

### Nachtrag C6-Rest: Onset-Metrik des CD-Rauschprofils

`cd_noise_profile._compute_onset_strength` maß die Frame-zu-Frame-Schwankung eines schmalen Bandes und damit die Chi-Quadrat-Varianz des Rauschens selbst (stationär 0,297, harte Stufe 0,333, 500-ms-Blende 0,303) — die Warnung „Onset > 0,1“ feuerte bei jedem Profil. Ersatz: Breitband-Energie, 8-Frame-Glättung (≈ 43 ms), maximale Stufe zwischen zwei Fenstern, normiert auf das Maximum. Messwerte: stationär 0,114, 500-ms-Blende 0,168, 50-ms-Blende 0,736, Stufe 0,882; Warnschwelle 0,35. Die Einblendung selbst ist unverändert (nur die Messung); Test `tests/unit/test_cd_noise_onset_metric.py`.

## Re-Audit am 11.12.2026 – Arbeitsstand 10.15.0

Der Dateiname des Vorberichts bleibt als Referenz erhalten. Dieser Nachtrag
unterscheidet Publikation, selbst gemessenen Komponentenbefund und Systemabnahme.
**Ergebnis: Fehler in Normtexten und Prüfverfahren korrigiert, keine Klangfreigabe.**

### Gesangslücken: verdeckte Referenz statt Antwort im Eingang

S1/Q11 und S4 reichten den Armen auch die sauberen Samples *innerhalb* der
Lücke. Ein Arm, der nur kopierte, konnte so perfekten SDR erzielen. Jetzt
sieht der Arm dort Nullen; Kopieren erzielt 0 dB, genau wie Nichtfüllen.
Das saubere Original bleibt der Auswertung vorbehalten. S4 prüft
Wiederholbarkeit **je Lücke**, verlangt für jede Messung ein Embedding und
weist leere Stichproben zurück. Ein ausgelassener Zeuge ist kein Erfolg.
S1 unterscheidet einen nicht gemessenen Arm (`null`) von einem gemessenen
0-dB-Ergebnis. Die September-Berichte sind historische Ausgaben, keine
Entscheidungsgrundlage. Aus ihnen folgt kein Auftrag für GPU-Training.

**Vergleich:** sechs MUSDB18-HQ-Test-Gesangsspuren, eine aktive Stelle je
Titel, sechs Längen an derselben Stelle, 48 kHz, je 12 s Kontextmaterial,
Seed 42. Das sind sechs unabhängige Titel, **nicht** 36 unabhängige Titel.
Median des SDR in der verdeckten Lücke (dB, Null-Fill = 0):

| Lücke | Linear | Burg-AR beidseitig | DSP 50 Schritte | DSP 50/100/150 | lokaler FlowAudio |
|---:|---:|---:|---:|---:|---:|
| 8 ms | −1,038 | +0,373 | −3,064 | −3,064 | −2,555 |
| 20 ms | −1,928 | +0,322 | −3,266 | −3,266 | −2,147 |
| 50 ms | −1,311 | +0,116 | −3,555 | −3,539 | −3,180 |
| 80 ms | −2,733 | +0,080 | −3,636 | −3,656 | −2,478 |
| 150 ms | −2,164 | +0,020 | −3,677 | −3,635 | −2,503 |
| 300 ms | −2,444 | +0,017 | −3,898 | −3,857 | −3,259 |

Burg-AR (bestehender Kern, Ordnung 64, bis 10 240 Kontextsamples je Seite,
ohne Tuning auf den sechs Titeln) schlug den 50-Schritt-DSP in **35/36** und
die Stille in **29/36** Fällen. Außerhalb der Lücke blieb Burg-AR
samplegenau gleich; für FlowAudio war das maximale Kontroll-Δ ebenfalls 0.
SDR ist phasenempfindlich; „unter 0 dB“ bedeutet **nicht**, Stille klinge
besser. Der lokale FlowAudio-Arm ist weder AIDD noch die vollständige Phase.
Burg-AR ist keine Replikation des iterativen gap-wise Janssen. Keine
Produktionsumschaltung; nächster Vergleich auf frischen Titeln, dann Hören.

[Rohwerte mit Titel, Startsample, Version, Build und Seed](../current/2026-12-11_short_gap_probe.json).
Reproduktion: `PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv_aurik/bin/python scripts/benchmark_vocal_inpaint_baseline.py --tracks 6 --seconds 12 --seed 42 --short-gap-report /tmp/aurik_short_gap_probe.json`.
Zwei Läufe auf diesem Arbeitsstand ergaben dasselbe JSON byteweise.

**Disjunkte Gegenprobe ohne Nachjustieren:** Vor der zweiten Messung wurde
allein anhand der Titelnamen der erste Seed nach 42 mit sechs disjunkten
Titeln gewählt (46). Identischer Aufruf mit `--seed 46`; [Holdout-Rohwerte](../current/2026-12-11_short_gap_holdout.json).
Burg schlug den 50-Schritt-DSP und die lineare Interpolation jeweils in
**36/36**, die Null-Lücke aber nur in **25/36** Fällen (schlechtester
Fall −0,197 dB). Median-Burg-SDR bei 8/20/50/80/150/300 ms:
+0,558/+0,101/+0,049/+0,022/+0,023/+0,024 dB. Insgesamt 71/72 gegenüber
DSP, aber nur 54/72 gegenüber Nichtfüllen. Die disjunkten Titel bestätigen
die **Wahl des Vergleichsarms**, nicht eine globale Aktivierung. Die
Kontrollen gelten für diese beiden Testgruppen, nicht für den Trainingskorpus
beliebiger Fremdmodelle.

**Dritte disjunkte Gegenprobe ohne Ergebnis-Nachjustierung:** Seed 48 ist
der erste Seed nach 46, dessen sechs ausgewählte Titel nicht in den Gruppen
42 oder 46 vorkommen. Eine aktive Position je Titel, sechs Längen an
derselben Position, 48 kHz, je 12 s, insgesamt 36 Messungen:

| Titel | Startsample | Burg-AR < Null-Fill | Median Burg-AR (dB) |
|---|---:|---:|---:|
| BKS - Too Much | 88800 | 1/6 | +0,975 |
| James Elder & Mark M Thompson - The English Actor | 108000 | 1/6 | +0,087 |
| Moosmusic - Big Dummy Shake | 237600 | 4/6 | −0,004 |
| Mu - Too Bright | 50400 | 3/6 | +0,008 |
| PR - Oh No | 40800 | 0/6 | +0,214 |
| Secretariat - Over The Top | 50400 | 3/6 | +0,027 |

Burg-AR schlug Null-Fill in **24/36**, DSP-50 in **34/36** und lineare
Interpolation in **35/36** Fällen; Minimum gegenüber Null-Fill: −0,227 dB.
Die FlowAudio-Kontrollregionen blieben unverändert (max Δ = 0). Median-SDR
und Anzahl positiver Werte je Lückenlänge 8/20/50/80/150/300 ms:
+1,625 (5/6), +0,473 (4/6), +0,062 (5/6), +0,089 (4/6), +0,013 (3/6),
+0,018 (3/6).

Über alle drei disjunkten Gruppen sind es **18 Titel-Kontexte** und 108
Längenvarianten an je einer Position (keine 108 unabhängigen Beobachtungen):
Burg-AR schlägt DSP-50 in 105/108, lineare Interpolation in 107/108 und
Null-Fill in 78/108 Fällen. 30/108 Werte liegen somit unter Null-Fill.
Die dritte Gruppe bestätigt den Vergleichsvorteil gegenüber den beiden
Reparaturarmen, aber nicht die universelle Überlegenheit gegenüber
Nichtfüllen. [Seed-48-Rohwerte mit Build, Titel und Startsample](../current/2026-12-11_short_gap_validation_seed48.json).
Reproduktion: `PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv_aurik/bin/python scripts/benchmark_vocal_inpaint_baseline.py --tracks 6 --seconds 12 --seed 48 --short-gap-report docs/reports/current/2026-12-11_short_gap_validation_seed48.json`.
Der Lauf weist denselben Commit `f8a4dcfe9764c2276f6f89fa4a04d21f8d70f037`
wie die vorherigen Proben aus, aber `dirty=true`; er ist kein Clean-Checkout-
Releasebeleg. Eine Wiederholung desselben Befehls ergab byte-identisches JSON.

**Forensik der Null-Fill-Verlustfälle:** In den ersten beiden Gruppen
liegen 18/72 Burg-AR-Scores unter 0 dB. Davon liegen 14 höchstens 0,1 dB
unter Null-Fill; der schlechteste Fall ist −0,197 dB, entsprechend rund
4,65 % mehr Fehlerenergie. In der dritten Gruppe sind weitere 12/36 Fälle
negativ (verteilt auf fünf Titel), Minimum −0,227 dB. Alle 30 negativen
Fälle zusammengenommen haben eine mediane vorhergesagte Lücken-RMS von
12,7 % des verdeckten Ziels (Spanne 2,2–34,7 %) und mediane absolute
Zielkorrelation 0,036 (Maximum 0,165). Diese Vergleiche nutzen das
verdeckte Ziel ausschließlich offline; sie sind kein Laufzeit-Trigger.

Für die ursprünglichen 18 Fälle aus Seed 42 und 46 wurde derselbe
Burg-Prädiktor separat mit den identischen Maskierungen erneut ausgeführt
und erst danach mit dem verdeckten Ziel verglichen (Offline-Diagnose, kein
zur Laufzeit verfügbares Merkmal): Die vorhergesagte Lücken-RMS beträgt im
Median 10,3 % der Ziel-RMS (Spanne 3,0–34,7 %); die mediane absolute
Zielkorrelation ist 0,026 (Maximum 0,165). Das passt zur Diagnose über alle
30 Fälle. Es belegt weder Hörbarkeit noch, dass Stille musikalisch
vorzuziehen wäre.

Über die 18 Kontexte hinweg überlappen die verfügbaren Merkmale deutlich:
10 Kontexte enthalten mindestens einen negativen Wert, acht keinen.
Bei links/rechts-RMS-Differenz reichen Kontexte mit mindestens einem
Negativwert von 0,016 bis 19,57 dB; Kontexte ohne Negativwert reichen von
0,038 bis 3,90 dB. Auch die 100-ms-RMS-Hüllkurven-CVs je Seite überlappen.
Damit ist kein einfacher, verfügbarer Kontext-Trigger belegt. Die
Stichprobe ist weiterhin klein und die sechs Längen pro Titel sind
abhängig; aus ihr folgt keine belastbare Schwelle und kein produktiver
Fallback-Detektor.

Der Vergleichsarm ist `ar_fill_gap`: beidseitige Burg-AR-Extrapolation mit
linearer Überblendung je Lücke. Er ist **nicht** die iterative
gap-wise-Janssen-Methode und nicht deren Replikation. Diese Messung
bestätigt den Nutzen von Burg-AR gegenüber linearer Interpolation, aber
keine universelle Überlegenheit gegenüber Nichtfüllen. Ein separater
Vergleich zur iterativen Methode, mit Audibility- und Musikschutz sowie
anschließendem Hörtest, bleibt offen. Keine Stärke-/Schwellenänderung,
kein GPU-Training und keine Produktionsumschaltung folgen aus diesen
Ergebnissen. Der vereinbarte 10-Titel-Volltitellauf bleibt bis zum eigenen
Rechenfenster ausgesetzt.

**Echter S4-Gegenfall:** „BKS - Bulldozer“, Seed 42, 6-s-Ausschnitt, eine
300-ms-Lücke ab 0,25 s. CQTdiff+ war in beiden Läufen bitidentisch, ΔSDR
aber **−0,323 dB** (Soll ≥ 0), Resemblyzer-Cosinus **0,9144** (Soll ≥ 0,92).
Ein einzelner Gegenfall widerlegt die Aussage „in jeder Lücke bestanden“,
nicht die Nützlichkeit des Verfahrens insgesamt. Der Versuch mit fünf
Positionen auf einem Titel wurde bei 150 s begrenzt; kein Gesamturteil daraus.
Reproduktion des Einzelfalls: `validate_vocal_inpaint_s4.main()` mit
`--tracks 1 --seconds 6 --seed 42`, `_N_GAPS=1`. Die Schwellen blieben unverändert.

**SOTA-Kandidat für kurze Lücken — gap-wise Janssen:** [Mokrý & Rajmic,
EUSIPCO 2025](https://arxiv.org/abs/2403.04433) berichten die beste
AR-Variante als gap-wise Janssen: ein AR-Modell wird gemeinsam aus linkem
und rechtem Kontext geschätzt; AR-Parameter und fehlende Samples werden
abwechselnd aktualisiert. Der Vergleich umfasst neun SQAM-Soloinstrumente
und zusätzlich **60 IRMAS-Musikausschnitte**; in der IRMAS-Stichprobe blieb
die Methodenrangfolge gleich. Geprüft wurden 10–80-ms-Lücken (zehn
Lücken je Signal), Burg und LPC, mehrere Modellordnungen und 4096 bzw.
8192 Kontextsamples je Seite. Der subjektive Vergleich auf drei
Soloinstrumenten (20/50/80 ms; zehn nach Screening verbliebene Hörer)
favorisierte gap-wise Janssen. [Mokrý et al., ICUMT 2026](https://arxiv.org/abs/2609.18401)
vergleichen später die vollständige Etter-Lösung mit AR-Baselines; auch
dort bleibt gap-wise Janssen im Hörtest vorn (19 Teilnehmer, 14 nach
Screening; drei Soloinstrumente, 20/50/80 ms). Das ist starke Evidenz für
einen priorisierten Kandidaten, aber keine Abnahme von Auriks Gesangspfad:
die Lücken enden bei 80 ms, und die Hörtests sind keine gemischten
Gesangstitel.

Der in diesem Audit gemessene `ar_fill_gap`-Arm ist **nicht** gap-wise
Janssen: Er schätzt je eine Burg-Prognose aus jeder Seite und überblendet
beide. `AdaptiveJanssenIterative.declip()` ist ein Declipping-Verfahren,
kein reproduzierter Gap-wise-Inpainter. Daher ist das schlechte Ergebnis
derzeitiger Kandidaten kein Gegenbeleg gegen die veröffentlichte
Gap-wise-Variante; deren fairer, unabhängiger Vergleich ist die nächste
algorithmische Aufgabe. Der offizielle Referenzcode ist MATLAB; weder
MATLAB noch Octave sind in der Arbeitsumgebung vorhanden. Eine Portierung
muss zuerst gegen die publizierte Formulierung/Referenzfälle verifiziert
werden, bevor sie als Ergebnis gilt.

[Dror et al.](https://arxiv.org/html/2507.08333v1) prüften diskrete
Diffusion u. a. auf MusicNet, 50–300 ms, mit objektiven Metriken. Keines
der Ergebnisse begründet eine generative Pflicht ab 8 ms.
Phase 55 hat eine material- und stärkeabhängige Detektionsgrenze; 50 ms gilt
für CQTdiff+, 375–1500 ms nur für GaCELA (weitere Guards begrenzen die
tatsächlich erreichten Zweige). Das frühere vierte Positionsargument des
DSP-Kerns war die ungenutzte Abtastrate, **nicht** die Schrittzahl. Normale
und Speicher-Notfall-Aufrufe bleiben bei tatsächlich 50 Schritten; bei
20/80/150 ms waren alter und neuer Aufruf samplegenau gleich.

### Hörversuch, Exportdiagnostik und Normen

- **MUSHRA:** [ITU-R BS.1534-3 §5.1](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1534-3-201510-I!!PDF-E.pdf)
  fordert am 3,5-kHz-Anker ≤ ±0,1 dB Durchlasswelligkeit, ≥ 25 dB Dämpfung
  bei 4 kHz und ≥ 50 dB bei 4,5 kHz. Alter Filter: 12,13/19,28 dB;
  neuer: 91,90/90,06 dB, Welligkeit ≤ 0,08 dB. Der Pilot verwendet denselben
  Sampleoffset für Eingang und Kandidat, pegelgleiche Anker und reproduzierbare
  Float-WAVs. Beschädigter Eingang ist keine Clean-Referenz. **Sechs Eingänge,
  null verwendbare Aurik-Ausgaben** an den konfigurierten Pilotpfaden.
  Vor Release braucht es saubere Referenzen, passende Exporte und Hörer;
  ABX-Unterscheidbarkeit ist keine Präferenz. Gepaarte Effekte und
  Hörer-Bootstrap statt Scheingenauigkeit aus einzelnen Ratings.
- **CD-Profil:** Das früher in Samples feste Zeitfenster löste beim
  500-ms-Fade bei 8/16 kHz falschen Alarm aus. Mit gleicher physikalischer
  Fensterdauer: 0,326/0,272/0,168 bei 8/16/48 kHz (Warnschwelle 0,35);
  abrupte Ausblendung: 0,685/0,747/0,882. Sechs Abtastraten geprüft. Nur
  Diagnostik, kein zusätzlicher Eingriff in Musik. 24-bit-Profil vor Maskierung:
  Ziel −120, Generator −114 dBFS RMS. **Offen**, keine universelle
  Wandlernorm und nicht mit Dither verwechseln.
- **Dither:** 16 und 24 bit bei 48 kHz, 20 s, `dither_abnahme_messung.py
  --fail-on` je Bittiefe: Kleinsignal-Gain 1,00; ATH-gewichteter Fehler
  jeweils −13,1 dB ggü. TPDF. Bei 16 bit zugleich +2,0 dB A-gewichtet.
  Das ist ein belegter Zielkonflikt zwischen Gewichtungen, kein Hörurteil.
- **Trägermessung:** [IEC 60386:1972, AMD1:1988](https://webstore.iec.ch/en/publication/2015)
  beschreibt die gewichtete Spitzenwertmessung an Geräten. Auriks
  `wow_flutter_index` misst die Streuung von Hüllkurvenänderungen, nicht
  Pitch oder WRMS. Produktions-Fingerprint eines 1-kHz-Tons, 48 kHz, 4 s,
  Amplitude 0,4: stationär **0,00000000**; 2-Hz-FM mit 4-Hz-Hub
  **0,00025345**; 2-Hz-AM mit 50 % Tiefe ohne jede Tonhöhenänderung
  **0,15494821**. Letztere überschreitet die Trennschwelle 0,06. Das prüft
  das Feature, nicht das vollständige Klassifikationsergebnis. Spec 05
  weist die Mess- und Implementierungsabweichung aus. Ein frequenzbasierter
  Zeuge braucht vor einer geänderten Trägerentscheidung Kalibrierung auf
  echten Trägerpaaren, Vibrato- und Tremolo-Kontrollen.
- **Lautheit und Spezialliteratur:** ISO führt [532-1:2017](https://www.iso.org/standard/63077.html)
  als 2022 bestätigt (Revision vorgesehen); die alte „532B“-Angabe ersetzt.
  [ECMA-418-2, 4. Ausgabe](https://www.ecma-international.org/wp-content/uploads/ECMA-418-2_4th_edition_june_2025.pdf)
  beschreibt das Sottek-Modell für ITT-Geräusche, kein Musik-Gate. Bei
  [Sechaud et al., §IV-B](https://arxiv.org/html/2409.15283v1#S4.SS2)
  ist neuronales Declipping **auch auf Musik** untersucht (GTZAN-Klassik,
  63 Testausschnitte), aber nicht als Hörnachweis gegen A-SPADE.
  [Apollo, Tab. II](https://arxiv.org/html/2409.08514) belegt Vorteile
  gegenüber SR-GAN auf synthetisch MP3-komprimierter Musik; keine universelle
  Rekonstruktion historischer Quellen. [Historisches Denoising](https://www.colibri.udelar.edu.uy/jspui/handle/20.500.12008/49782)
  hat Evidenz u. a. auf Solo-Klavier, nicht auf beliebigem Gesang.
  [MagTapeDB](https://ieeexplore.ieee.org/document/11302824) ist ein
  möglicher Prüfkorpus für Bandrauschen, kein fertiger gepaarter Hörbeleg.
  ISO/ECMA-Katalogangaben und IEEE-/Hiss-Abstracts sind keine
  Normvolltextprüfung oder unabhängige Replikation.

### Freigabe und Reihenfolge der Restarbeiten

1. **R-3:** Drei disjunkte Sechsergruppen sind gemessen. 30/108
   Längenvarianten liegen unter Null-Fill; die AR-Prognosen dieser Fälle
   sind sehr energiearm und kaum zielkohärent. Ein einfacher Kontext-Trigger
   ist nicht belegt. Höchste algorithmische Priorität: eine überprüfbare
   gap-wise-Janssen-Implementierung nach Mokrý & Rajmic (2025), offline
   gegen Burg-Extrapolation, DSP-50 und Null-Fill auf unabhängigen
   Gesangskontexten prüfen. Danach Audibility-/Musikschutz und Blindtest;
   kein Produktionswechsel ohne diese Nachweise.
2. **Real-Audio:** Auf den vorhandenen Berichten sind 13,7 % nicht
   degradierte Exporte (Soll ≥ 50 %), Laufzeitfaktor 38,342 (Soll ≤ 12),
   Goosebumps-Rate 54,9 % (Soll ≥ 85 %), 0/10 externe Fälle und ein 18
   Tage alter UAT-Nachweis dokumentiert. Das sind **keine frischen
   10.15.0-Exporte**. Keine Schwelle gelockert, keine Zeitstempel erneuert.
3. **Systemabnahme:** 65/65 Defektklassen in Harness und Mapping bedeuten
   nicht 65 bestandene Reparaturen. Der Korpus-Preflight bestätigte zehn
   unabhängige Volltitel (2 588,522 s). Die bestehende Evidenz gehört zu
   10.14.1; der neue Volltitellauf ist auf Nutzerwunsch für ein eigenes
   Rechenfenster zurückgestellt. Never-worsen, Rollbacks und Laststabilität
   der gesamten Kette bleiben unbewiesen. Keine RX-Parität, keine
   Panelkalibrierung, keine Behauptung vollständiger SOTA-Abdeckung.

**Lokale Abschlussprüfung:** 159 gezielte Tests bestanden. Normative Suite:
1 071 bestanden, 4 fehlgeschlagen (Real-Audio-Gesamturteil, Goosebumps,
externe Fälle, UAT-Alter), 5 übersprungen, 89 abgewählt. Der zunächst
zusätzlich rote Build-Beleg-Test ist durch die Build-Identität am
Beleg-Schreiber behoben, nicht durch Erhöhen seiner Baseline. Spec-Drift
und Version konsistent; Integrations-Scanner 0 Fehler/0 Warnungen,
Gebote 31/31, Hörkalibrierung und Mypy-Release-Gate bestanden. Kein
externer Quellcode-Scan, keine Veröffentlichung.

## Fortsetzung: Mess- und Rekonstruktionspfade, Arbeitsstand 10.15.0

Auftrag: **„Zuerst bringe alle Pfade auf SOTA“**. Dieser Abschnitt ersetzt
die noch als geplant beschriebenen Komponentenarbeiten oben, nicht deren
ausstehende Wirksamkeits- und Systemabnahme. Arbeitsbaum weiterhin dirty,
Basis `f8a4dcfe`; kein Commit, keine Modellaktivierung, kein Volltitellauf.

### Gemeinsame Messkerne statt widersprüchlicher physikalischer Einheiten

`zwicker_loudness` liefert stationäre ISO-532-1-basierte Lautheit und
DIN-45692-Schärfe über MoSQITo 1.2.1. Die Abhängigkeit ist in Runtime- und
Dev-Anforderungen gepinnt. `psychoacoustic_frame`, `psychoacoustics`,
`roughness_model`, HPE und Einladungs-Gate verwenden die gemeinsamen
Kerne statt eigener widersprüchlicher Sone-/Asper-/Acum-Skalierungen.
Der stationäre Alt-API-Default misst das ganze übergebene Signal;
explizite Analysefenster bleiben möglich, aber sind keine Volltitelbelege.

**Pegelkonvention:** Ein Sinus mit Peak 1 entspricht angenommenen
100 dB SPL, nicht PCM-RMS 1. Umrechnung:
`pressure = x * sqrt(2) * 20e-6 * 10**(100/20)`.
Das ersetzt keine akustisch kalibrierte Wiedergabekette.

| Referenz bei 48 kHz | Gemessen |
| --- | ---: |
| 1 kHz, 40 dB SPL | 1,006 sone |
| 1 kHz, 60 dB SPL | 4,09 sone |
| 1 kHz, 80 dB SPL | 17,1 sone |
| 1 kHz, 40 dB SPL | 1,0166 acum |
| 1 kHz, 70-Hz-AM, 100 % Tiefe, 60 dB SPL | 1,0192 asper |
| Digitale Stille, DLM | 0 sone |

Die alte stationäre Alt-API lieferte auf dem 40-dB-Ton 4,130811 sone,
die alte DLM-Potenzsumme auf Stille etwa 1765 sone. Beide Ursachen sind
behoben. DLM-STL nutzt nun denselben Zeitkern; LTL-Glättung und binaurale
Betragskorrelations-Inhibition bleiben **Projekt-Proxys**, keine
ISO-532-3-/Moore-Glasberg-Implementierung. Die binaurale Diagnose wird nicht
gegen einen auslöschenden Gegenphasen-Downmix normiert. Modellkennung und
Messstatus werden berichtet. Der Produktionsverbraucher in PQS bleibt
report-only; sein MOS wird nicht durch diese DLM-Diagnose verändert.

Die Daniel-Weber-Rauigkeit ist vektorisiert und auf Rauschen, AM und
Sinus zahlenparitätsgeprüft gegen den MoSQITo-Kern (relative Abweichung
in den Proben bis etwa 2e−16). Sie mittelt vollständige 200-ms-Fenster
mit 50 % Überlappung und erfasst auch das Ende; kurze Signale werden
auf die feste Fensterlänge ergänzt. Dauerabhängige FFT-Energiesummen
und ein künstlicher Asper-Clip entfallen. Kein Anspruch auf
ECMA-418-2:2025: Das ist ein anderes Modell mit anderen Einheiten.

### Zeitlautheit: kausale Rekurrenz und gemessene Beschleunigung

MoSQITo 1.2.1 liest in `_nl_loudness` beim ersten Zeitschritt den letzten
Signalwert als Vorgeschichte. Repro: erste 0,5 s Stille, danach 0,5 s
1-kHz-Sinus mit Peak 0,01. Vorher:

```text
leading_silence_max_sone 0.028687821149849867
first_sone 0.00040079525323782715
```

Die neue skalare Zwei-Zustands-Rekurrenz startet bei null. Normzeitkonstanten
und übrige MoSQITo-Bausteine bleiben erhalten. NumBa/Python sind im
Regressionstest **bit-identisch**. Gegen die Referenz ist der Kern mit
neutralisiertem zirkulärem Startfehler (`core[:, -1] = 0`) bei
`rtol=1e-13`, `atol=1e-14` geprüft. Ein nichtstummes Ende erzeugt keine
Lautheit mehr in vorausgehender Stille. N5/N10 stammen aus dem nativen
2-ms-Raster, unabhängig vom angeforderten Ausgaberaster.

Lokale Warmmessung mit einem 1-s-Signal, Ton von 0,2 bis 0,5 s, sonst
Stille; jeweils drei aufeinanderfolgende Referenz-/Kandidatenaufrufe,
48 kHz, BLAS/OMP je ein Thread, vorher ein Kandidaten-Warmup:

```text
repeat 0 reference_seconds 1.953762 current_seconds 0.125974 max_abs 0.0
repeat 1 reference_seconds 1.904543 current_seconds 0.115769 max_abs 0.0
repeat 2 reference_seconds 1.852815 current_seconds 0.115454 max_abs 0.0
leading_silence_max_sone 0.0
```

Hier etwa 15,5–16,5-fache Beschleunigung mit identischer ausgegebener
Lautheitskurve; gemessen mit `time.perf_counter`, **Wandzeit**, nicht
CPU-Zeit. Kein Kaltstart-, Volltitel- oder Gesamtpipeline-Budgetnachweis.
Die neue Kalibrierungs-Invariante 22 pinnt Absolutwerte und Dauerinvarianz;
Invariante 12 enthält zusätzlich den DLM-Absolutanker und digitale Stille.

### Fehlende Messung ist kein bestandenes Gate

Reproduzierte Fehlpfade: Exceptions, NaN aus jedem der vier Messhelfer,
intern verschluckter Welch-Fehler und eine zu kurze ausdrücklich
übergebene Referenz lieferten zuvor `passed=True`. Jetzt protokolliert
das Einladungs-Gate die Ursache, setzt `measurement_complete=False`,
führt `measurement_errors` und besteht nicht. Der Fluktuationskern
reicht Fehler weiter, statt sie in einen erfolgreichen Nullwert
umzuwandeln. Keine Hörschwelle wurde gelockert.

Die 60-s-Abschnitte des Pumpen-Gates bleiben unverändert. Die frühere
Begründung „5 s lösen 4-Hz-Modulation nicht auf“ war falsch: Bei
2-s-Welch-Segmenten beträgt der Bin-Abstand 0,5 Hz. 60 s sind eine
Aggregationskonvention; der Hüllkurven-PSD-Ansatz bleibt ein empirischer
Proxy, kein normvalidiertes vacil-Modell.

### IF-/Warp-Kern und Trägerdiagnose

Der IF-Kandidat berücksichtigt jetzt den Bin-Phasenvorschub, verwendet
F0 wirklich und misst gegen harmonische Träger statt FFT-Binmitten.
Die Projektion am verfeinerten Träger verhindert im Referenzfall eine
AM-zu-FM-Verwechslung. Vier Sekunden bei 1 kHz:

| Fall | Neuer Cent-RMS-Zeuge | Alter Hüllkurvenindex |
| --- | ---: | ---: |
| Stationär | etwa 1,66e−10 | etwa 0 |
| 2-Hz-FM, 4-Hz-Hub | 4,840277 | 0,00025345 |
| 2-Hz-AM, 50 % Tiefe | 0,0011726 | 0,15494821 |

`SpectralFingerprint` trägt `pitch_variation_cents_rms` und
`pitch_variation_confidence`; nicht messbar bleibt `None`.
Die Konfidenz ist harmonischer Energieanteil, keine Defektwahrscheinlichkeit.
Der historische Index bleibt für bestehende Trägerschwellen erhalten und
hat einen expliziten Hüllkurven-Alias. **Keine unkalibrierte Übernahme
der alten 0,06-Schwelle in Cent.**

Der Zeitwarp integriert die positive Geschwindigkeitskurve, invertiert
die Zeitachse und verwendet den vorhandenen bandbegrenzten Sinc-Kern.
Beide Kanäle bleiben gemeinsam ausgerichtet; Null-Warp ist exakt
identisch. Das qualifiziert weder Polyphonie noch absichtliches Vibrato
oder konstante Verstimmung bei erzwungener gleicher Ausgabelänge.

### Gap-wise Janssen: implementiert, Vergleich nicht bestanden

Grundlage: [Mokrý & Rajmic, EUSIPCO 2025](https://arxiv.org/html/2403.04433v4).
`janssen_fill_gap` aktualisiert das gemeinsame AR-Modell und die
fehlenden Samples alternierend. Clean-Samples in der Lücke sind
verborgen; Kontrollsamples bleiben unverändert. Der direkte
rangaufdeckende QR-Solve ersetzt numerisch instabile Normalgleichungen.
Die vektorisierte Burg-Rekursion war auf Rauschen/harmonischem Material
bei Ordnungen 32/64/256 zur alten Skalarrekurrenz bit-identisch.

Probe: Seed 42, drei bereits bekannte MUSDB-Gesangskontexte à 12 s,
AR-Ordnung 2048, Kontext 4096 Samples je Seite, zehn Iterationen.
18 Längenfälle, davon zwölf Janssen-Fälle bei 8/20/50/80 ms;
150/300 ms nicht mit Janssen gemessen (`null`, kein Nullscore).

```bash
AURIK_FORCE_CPU=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
.venv_aurik/bin/python -B scripts/benchmark_vocal_inpaint_baseline.py \
  --tracks 3 --seconds 12 --seed 42 --janssen \
  --short-gap-report /home/michael/.copilot/session-state/4a453c73-57c6-4564-96fc-9ebad77edcf4/files/short_gap_janssen_probe.json
```

Der JSON-Rohbericht liegt nur im Session-Arbeitsbereich, nicht als
versionierter Repository-Beleg vor. Deshalb hier die gemessenen Fälle
(SDR in dB gegen die verborgene Clean-Lücke; Laufzeit = Wandzeit):

| Kontext | Startsample | Lücke ms | Janssen SDR | Burg-2048 SDR | Janssen s |
| --- | ---: | ---: | ---: | ---: | ---: |
| BKS - Bulldozer | 26400 | 8 | −0,245780 | 1,716989 | 1,071 |
| BKS - Bulldozer | 26400 | 20 | 0,217615 | 1,256205 | 4,732 |
| BKS - Bulldozer | 26400 | 50 | −0,971073 | 0,368986 | 43,246 |
| BKS - Bulldozer | 26400 | 80 | −0,871242 | 0,074308 | 141,094 |
| Secretariat - Borderline | 31200 | 8 | 6,387978 | 6,721936 | 1,041 |
| Secretariat - Borderline | 31200 | 20 | 7,086482 | 8,089978 | 4,386 |
| Secretariat - Borderline | 31200 | 50 | 8,245161 | 4,717454 | 44,365 |
| Secretariat - Borderline | 31200 | 80 | 1,558388 | 3,097485 | 150,807 |
| Speak Softly - Broken Man | 31200 | 8 | 14,809261 | 10,628762 | 1,107 |
| Speak Softly - Broken Man | 31200 | 20 | 8,483942 | 7,625058 | 4,638 |
| Speak Softly - Broken Man | 31200 | 50 | 1,405138 | 1,203881 | 45,005 |
| Speak Softly - Broken Man | 31200 | 80 | 1,694307 | 2,027864 | 133,827 |

Janssen gewinnt **4/12** gegen gleichparametriges Burg und **9/12**
gegen Null-Fill. Median-Wandzeit bei 80 ms: **141,094 s je Lücke**.
Kein allgemeiner Vorteil, kein neuer unabhängiger Holdout, kein
Produktionswechsel. Keine p-Wert-/CI-Behauptung aus zwölf abhängigen
Längenvarianten dreier Kontexte.

### Validierung und verbleibende Grenzen

- Kombinierter Pytest-Lauf über `test_psychoacoustic_frame`,
  `test_zwicker_loudness`, `test_roughness_sharpness_guard`,
  `test_inviting_sound_gate`, `test_zwicker_metrics`,
  `test_p5_time_varying_zwicker`, `test_warp_toolkit`,
  `test_phase55_inpainting_profile`, `test_forensics_medium_detector`,
  `test_perceptual_quality_scorer`, `test_pleasantness_goal_achievement`
  und `test_witness_sota_p1p2`: **225 passed in 418.99s (0:06:58)**.
  Befehl: `AURIK_FORCE_CPU=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv_aurik/bin/python -B -m pytest -q`
  mit diesen zwölf Dateien unter `tests/unit/` und `--tb=short`.
- Danach sechs weitere Fail-open-Repros: **6 failed, 13 deselected in 4.29s**;
  nach Ursachenbehebung inklusive zweier vorhandener Fehlerfalltests:
  **8 passed, 11 deselected in 2.97s**. Befehl:
  `.venv_aurik/bin/python -B -m pytest -q tests/unit/test_inviting_sound_gate.py -k 'nonfinite_measurement or fluctuation_kernel_failure or short_reference or failed_measurement or short_audio' --tb=short`
  mit denselben CPU-/Thread-Umgebungswerten. Testmengen überlappen;
  nicht als 233 unterschiedliche Tests zählen.
- `.venv_aurik/bin/python -B scripts/horordnung_calibration.py`:
  **22/22 Invarianten erfüllt**, auch nach der letzten Fehlerpfadkorrektur.
- `.venv_aurik/bin/python -B scripts/check_mypy_real_bugs.py`:
  **0 Fehlercodes in Release-Layern**.
- Ruff auf den 21 bearbeiteten Python-Dateien: **All checks passed!**,
  **21 files already formatted**; Fehlerpfad-Ergänzungen danach separat geprüft.
- Snyk-Code-Scans der bearbeiteten Produktions-/Test-Pythondateien:
  **0 Befunde**, einschließlich erneuter Scans des Zeitkerns, DLM und
  der abschließenden Fehlerpfade. Das ist kein Hör- oder Systemnachweis.

Registerkorrekturen: D-K4-2 (TF-GridNet) wieder in Arbeit; M9 besteht
Never-worsen nicht. D-K4-7/WF4: `never_worsen=false`, 6/15 Vorteile,
p = 0,607239, abgelehnt. D-K4-9: 30 historische A/B-/2AFC-Urteile sind
kein MUSHRA-/30-Hörer-Nachweis. D-K4-4 besitzt echte Musik-Ratings;
offen sind Training und Qualifikation, nicht pauschal fehlende Daten.

**Reibungs-Check (§G15 (copilot-instructions.md)):** reine, deterministische
Messkerne; NumBa/Python-Parität, Wiederholungs- und Stereo-Tests; keine
lastabhängige Pfadwahl, keine neuen globalen Song-Zustände. IF-Zeuge
report-only, historische Trägerentscheidungen unverändert, keine neuen
Reparatur-Flags aktiv. Geänderte Messwerte können bestehende Gates und
damit Exportentscheidungen beeinflussen: Klangneutralität wird **nicht**
behauptet. Vollketten-Rollbacks, B1≡B2, Never-worsen und Hörfreigabe sind
weiter offen. Der Zehn-Titel-Lauf bleibt auftragsgemäß zuletzt.

**Nicht abgeschlossen:** unabhängige Träger-/Vibrato-/Polyphonie-Kalibrierung,
überlegene Gesangslücken-Rekonstruktion, gescheiterte ML-Kandidaten und
deren Training, Proxy-/Panelkalibrierung sowie anschließende
versionsgebundene Systemabnahme. D-K3-175/176 bleiben deshalb in Arbeit.
Diese Umsetzung ist kein Beleg, dass bereits alle Pfade SOTA oder das
Produkt freigabereif seien; ein zusätzlicher Maintainer-Sign-off wird
nicht erfunden.
