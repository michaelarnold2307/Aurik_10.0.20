# MUSHRA-Studienprotokoll (extern, ITU-R BS.1534-3)

Version: 1.0
Stand: 2026-04-08
Geltung: RELEASE_MUST fuer Schwellwert-Aenderungen in Musical Goals und OQS/PQS-Gates

## 1. Ziel und Hypothese

Ziel: Externe, statistisch belastbare Validierung der Aurik-Qualitaetsziele mit ITU-R BS.1534-3-konformer Hoerstudie.

Primarhypothese (H1):
Aurik ist in den definierten Szenarien gegen die Baseline ueberlegen.

Nullhypothese (H0):
Kein signifikanter Unterschied zwischen Aurik und Baseline.

## 2. Studiendesign

- Protokoll: ITU-R BS.1534-3 MUSHRA (10/2015, laut ITU „In force“, keine neuere Fassung), double-blind
- Randomisierung: Latin-Square oder vollstaendig randomisiert pro Teilnehmer
- Teilnehmerzahl (Minimum): n >= 30 (Aurik-Konvention fuer Power/CI — BS.1534-3 nennt keine feste Mindestzahl; die Stichprobe folgt der Studienplanung/Statistik)
- Empfohlen fuer finale Freigaben: n >= 50
- Materialumfang: 10 AMRB-Szenarien, je 30-60 s (Norm: Sequenzen ca. <= 10 s, <= 12 Signale je Trial — bei 30-60 s Ausschnitten begruendet abweichen oder Items kuerzen)
- Modi: `restoration` und `studio2026`
- Baselines:
  - interne Vorversion
  - mindestens ein externer Wettbewerber
  - Hidden Reference + Low Anchor (3,5-kHz-Tiefpass) + Mid Anchor (7-kHz-Tiefpass, BS.1534-3-Standardanker); Anker sollen den Systemartefakten aehneln
- Hinweis: Ein A/B-/2AFC-Paarvergleich ist kein MUSHRA; ohne Hidden Reference und Anker darf er nicht so heissen (BS.1534-3 warnt vor dem Missbrauch des Namens).

## 3. Ein-/Ausschlusskriterien

Einschluss:

- Hoertest-Selbstauskunft ohne bekannte akute Hoerschaeden
- Training-Block bestanden

Ausschluss (Post-Screening nach BS.1534-3, quantitativ):

- Hidden Reference in mehr als 15 % der Items unter 90 bewertet
- Mid Anchor in mehr als 15 % der Items ueber 90 bewertet. Bewerten mehr als
  25 % der Hoerer den Mid Anchor eines Items ueber 90, dessen Eignung vor dem
  Ausschluss von Hoerern pruefen (BS.1534-3, Post-Screening).
- Unvollstaendige Sessions

## 4. Testumgebung

- Abhoere: kalibrierte Kopfhoerer oder kontrollierter Monitorraum
- Pegelkalibrierung vor Start dokumentiert
- Dateiformat: WAV/FLAC, 48 kHz
- Lautheitsabgleich: ITU-R BS.1770-5, keine pegelbedingte Bevorzugung

## 5. Bewertungsachsen

Primär bewerten die Hörer die **Gesamtqualität** auf der 0–100-Skala;
die folgenden Zusatzachsen dienen der Diagnose, nicht als Ersatz für das Primärurteil.

Pflichtachsen `restoration`:

- Natuerlichkeit
- Authentizitaet
- Artefaktfreiheit
- Tonale Treue

Pflichtachsen `studio2026`:

- Klarheit/Presence
- Punch/Bass-Kraft
- Raumwirkung
- Artefaktfreiheit

## 6. Statistikplan (vorab festgelegt)

- Signifikanzniveau: alpha = 0.05
- Mehrfachtests: Holm-Bonferroni
- Primärer Kontrast: Qualität Aurik minus Baseline bei denselben Hörern und Items.
  Je Hörer über die vorab festgelegten Items mitteln; für diesen **Paarvergleich**
  standardisierte Differenz `d_z` (Mittelwert / Standardabweichung der
  Hörerdifferenzen) und Differenz in Skalenpunkten mit 95-%-KI berichten.
  Kein Cohen-d für den Omnibustest über alle Bedingungen.
- Unsicherheit: Bootstrap-KI (mind. 10.000 Resamples), ganze Hörer mit ihren
  gepaarten Bewertungen ziehen, nicht einzelne Ratings als unabhängig zählen.
  Inferenz gilt für das vorab festgelegte Material.
- Reporting pro Szenario und aggregiert

## 7. Abnahmekriterien

Ein Release-Kandidat gilt als extern validiert, wenn alle Punkte erfuellt sind:

1. Primarmetrik signifikant besser als Baseline (korrigiertes p < 0.05)
2. Effektstaerke des praeregistrierten Paarkontrasts mindestens `d_z >= 0.3`
3. Keine systematische Verschlechterung in P1/P2-nahen Achsen
4. Artefaktfreiheit ohne Veto-Ereignis

## 8. Pflichtartefakte

- Praeregistriertes Statistikprotokoll (unveraenderbar versioniert)
- Rohdaten (anonymisiert)
- Auswerteskripte inkl. Seed
- Abschlussbericht mit CI, p-Werten, Effektstaerken
- Mapping auf betroffene Schwellwerte in Specs

## 9. Governance

- Ohne externen Studienreport: keine Schwellwertverschaerfung oder -lockerung in `.github/specs/01` und `.github/specs/07`
- Jede Aenderung muss auf einen Studienreport verweisen (Dateipfad + Datum + Commit)

## 10. Vorbereitung 2026-09 — konkreter Studienplan (P1-4)

> Ergänzung vom 2026-09-14; ersetzt nicht §2–§9, sondern konkretisiert den Einstieg.

**Stimuli-Set (Pilot, 6 Szenarien × 30 s, Seed 42):**

1. Vinyl worn (rock_1970s_worn) — Restoration
2. Cassette Wow (cassette_1980s_wow) — Restoration
3. MP3 64 kbps (mp3_64kbps_artifacts) — Restoration
4. CD clipped (cd_clipped_2000s) — Restoration
5. Reel dropout (reel_1940s_dropout) — Restoration
6. Studio2026-Szenario (e2e_jazz_studio2026) — studio2026

Der lokale Builder ist ein **technischer Pilot**, kein Freigabebeleg:
`test_audio/` enthält beschädigte Eingänge, nicht verifizierte saubere
Referenzen. Er erzeugt Mono-Stimuli (standardmäßig 10 s) am selben Sampleoffset:
Eingang, 3,5- und 7-kHz-Anker sowie – wenn vorhanden und lang genug – Aurik.
Die Anker sind auf die Referenzlautheit abgeglichen; kein verräterischer
−6-LU-Pegelabstand. Für die Hauptstudie fehlen gegenüber dem Piloten die
saubere, zeitalignierte Referenz (offen und verdeckt präsentiert), Vorversion,
externer Vergleich und ein für Stereo-Fragen geeignetes Wiedergabelayout.
Ohne saubere Referenz Verbesserung als verblindetes Präferenzpaar prüfen;
ein ABX-Nachweis der Unterscheidbarkeit ist kein Präferenzurteil.

**Ablauf:**

- Lautheitsabgleich und Kontrolle der erreichten Pegel (Pilot: ±0,5 LU);
  Hörpegel vor der formalen Studie mit geschulten Hörern kontrollieren.
- Training-Block (2 Szenarien) vor dem Testblock; Reihenfolge Latin-Square.
- Pilot n=12 (intern) → Hauptstudie n≥30; Ausschlusskriterien nach §3.

**Tooling (lokal vorhanden):**

- `tests/test_blindtest_metrics.py` — Auswertemetriken (MUSHRA-konforme
  Differenz-/CI-Statistik) bereits im Repo und per Hook verdrahtet.
- [Pilot-Builder](../../scripts/build_mushra_stimuli.py) vorhanden. Für die
  formale Sitzung fehlen validierte Stimuli und die verblindete Präsentation.

**Meilensteine:** Stimuli-Builder → Pilot (n=12) → Auswertung + ggf.
Design-Fixes → Hauptstudie (n≥30) → Studienreport nach §8.
