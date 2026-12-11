# Phasen-Invarianten-Taxonomie — ENTWURF (2026-12-08)

> **Status: ENTWURF — noch nicht normativ.** Dieser Text bindet bis zur
> Ratifizierung nichts und ersetzt keine bestehende Norm. Nach Ratifizierung
> sind die einschlägigen Abschnitte von `.github/instructions/dsp.instructions.md`,
> `.github/specs/04_dsp_standards.md` und die Zielformel in
> `.github/copilot-instructions.md` nachzuziehen — plus das zugehörige
> Pre-Commit-Skript (AGENTS.md §2: „Regeländerung ⇒ Skript nachziehen“).
> Arbeitssprache Deutsch.

## 0. Geltungsbereich und Methode

Die Zielformel (`.github/copilot-instructions.md`: Defekte unter die
Maskierungsschwelle − 6 dB, Musik/Gesang/Naturklang **unangetastet**,
„Maximum innerhalb der Schranken“) wird je Phasen-Klasse durch **genau eine
messbare Invariante** operationalisiert. Eine pauschale Regel für alle
Phasen ist falsch: Ein Bass-Booster soll Energie hinzufügen, ein Denoiser
soll sie entfernen — nur *welche* Energie jeweils, ist die Frage der Klasse.

**Verfahren der kontinuierlichen Verbesserung (bewährt, 2026-12-08):**
Sonde (Energie/Breite/Balance/Selektivität auf Real-Material, DSP-lokal)
→ Beleg → klassenspezifischer §V7-Fix (copilot-instructions.md: Ursache statt
Symptom) → Ratchet-Pin (Muster `tests/normative/test_perzeptive_schranke_norm.py`)
→ System-Abnahme (§G15 (copilot-instructions.md), Volltitel-Evidenz,
Wohlklang-System-Gate).

## 1. Klasse A — Verhältnis-Korrekturen — **[FORMULIERT, belegt]**

**Phasen:** 13 (Enhancement-Breite), 15 (Balance), 25 (Azimut), 33
(Width-Limiter), 34 (M/S), 48 (Breiten-Enhancer), 62 (Crosstalk); 14
(Phasenkorrektur) teilweise.

**Invariante A — Energie-Erhalt:**
> Eine Verhältnis-Korrektur verändert das Ziel-Verhältnis (L/R-Balance,
> Side/Mid-Breite), **nicht** die Bandenergie. Der durch die Korrektur
> entstehende Energie-Verlust wird vollständig als gemeinsamer Makeup-Gain
> zurückgegeben (beide Kanäle identisch ⇒ Verhältnis bleibt unverändert);
> nur wenn Peaks sonst clippen, wird der Makeup begrenzt (Soft-Knee,
> §III (copilot-instructions.md)).

**Beleg (Sweep-Befund 2026-12-08, Doppler stereo_imbalance, −5,8 dB**
**Imbalance):** phase_15 −17 %/−20 %/−30 % (Bass/Mid/High), phase_13
−7,7 %/+9,6 % (Bass→Höhen-Verschiebung = „brillanz auf Kosten von wärme“),
phase_33 −4…−8 % gleichmäßig, phase_34 −27 %/+25 %/+24 % (feste Makeup-
Tabellenwerte ohne Abgleich mit der tatsächlichen Gain-Reduktion). Fixe
verifiziert: Energie-Delta ≤ ±2 % (34: +0,01/+1,27/−0,42 %), Ziel-
Verhältnis unverändert, Unit-Tests grün (71 + 17). Ursache je: Halb-Halb-
bzw. Band-Faktor-Skalierung ohne Makeup bzw. Fest-Makeup ohne Abgleich.

**Geschlossen:** phase_15, phase_13, phase_33, phase_34. **Offen:** keine
weiteren Klasse-A-Fälle gemessen (phase_14 mild, phase_25/62 No-Op,
phase_48 = Klasse-C-Design, siehe dort).

## 2. Klasse B — Defekt-Entferner — **[FORMULIERUNG OFFEN]**

**Phasen:** 01/09/27/67 (Clicks/Crackle), 02/29/59 (Hum/Hiss/Modulation),
03/68 (Denoise), 07 (Declip), 19/43 (De-Esser), 23/50/56 (Spectral/Gap),
24 (Dropout), 55 (Inpainting), 63/64 (Intermodulation/Splice) u. a.

**Invariante B — Selektivität (Entwurfs-Wortlaut, noch zu schärfen):**
> Ein Defekt-Entferner entfernt **exakt die Defekt-Energie** und lässt die
> Musik-Energie unangetastet — in Fenstern ohne Defekt darf die
> Musik-Energie um höchstens die JND (0,05) weichen; in Fenstern mit Defekt
> muss die Defekt-Energie um mindestens die festzulegende Schwelle sinken.
> Ein Energie-Sprung zwischen benachbarten 100-ms-Fenstern über dem
> Schwellwert (Zeuge: `temporal_consistency_guard.py`) ist ein
> Über-Reparatur-Befund, kein Reparatur-Erfolg.

Energie-Erhalt (Klasse A) wäre hier **falsch** — der Auftrag ist Entfernung.
Teilnormen existieren (Never-worsen, DRT-10-Zwei-Metrik mit
Überrestaurations-Erkennung, Audibility-Gates); die **messbare**
Selektivitäts-Invariante fehlt.

**Erkenntnis-Lücke (für die Ratifizierung nötig):**
1. Pipeline-kontextuelle Reproduktion der 5 Energie-Sprünge >6 dB
   (Phase-01-Befund im Sweep-Log 2026-12-07; isoliert 0 Sprünge — kontext-
   abhängig); daraus der exakte Fenster-Schwellwert-Satz.
2. DRT-13-Attribution des Jets-vinyl-Falls (defektlast −0,203 bei
   musik_mos −0,551, Spec 26 DRT-10) — welche Stufe über-restauriert;
   daraus die Musik-Energie-Schwelle (≤ JND) in Defekt-Fenstern.

**Erster messbarer Beleg (Arbiter-Forensik 2026-12-08, Zeno clicks, 12 s):**
Der Restoration-Erstlauf kollabiert die **HF-Präsenz 90,0 → 76,8**
(Margin 12 verletzt: „hf 76.8 < 90.0−12.0“) und die Noise-Floor-Kontinuität
93,6 → 90,0; der balanced-Retry erholt auf overall 90,7 (hf 84,5, akzeptiert).
Damit ist die Selektivitäts-Lücke konkret: **der aggressive Erstlauf
entfernt mit den Clicks/Knacksern die HF-Musikenergie** — erster
Kandidaten-Schwellwert der Invariante B: hf_presence-Delta je Phase ≤
Arbiter-Margin. Verantwortliche Phasen sind per-Phase-HF-Attribution zu
bestimmen (Kandidaten: 01/27/67-Click-Kette, 03 Denoise, 19/43 De-Esser).
Der Retry ist dabei **kein Verschwender**: er rettet das Ergebnis
(90,7 statt Revert auf 73,1) — die Kosten-Optimierung muss ihn erhalten
(phasen-lokal statt Voll-Wiederholung).

**Ground-Truth-Beleg + Teil-Fix (2026-12-08, Zeno clicks, 12 s, gegen das
saubere MUSDB-Original):** SDR 7,57 dB (Eingang) → 6,37 dB (Phase-01-
Ausgang vor Fix, −1,20 dB — die Phase entfernt mehr Musik als Clicks).
Zwei Selektivitäts-Kriterien in `_classify_clicks`, je Ground-Truth-
verifiziert: (a) Breitband-Kriterium (HF-dominierte |Δ|-Ausreißer ohne
LF-Anteil = musikalischer Transient → bewahrt): SDR 6,74 dB (+0,37 dB);
(b) Abkling-Kriterium (Nutzer-Korrektur 2026-12-08: Drums sind NICHT
verlässlich periodisch — Fills, Synkopen, menschliches Timing; echte
Vinyl-Scratches sind ihrerseits periodisch, Periodizität wirkte verkehrt;
physikalische Signatur = Abkling-Schwanz: post-RMS > 1,5× pre-RMS ⇒
Musik → bewahrt): SDR 7,0 dB (+0,26 dB; 24 Unit-Tests grün).
**Verbleibende Lücke (−0,57 dB):** Clicks in lauten Passagen, wo pre/post-
RMS ohnehin erhöht ist — weitere lokale Kriterien haben abnehmenden
Grenznutzen und steigendes False-Negative-Risiko (echte Clicks verpassen
= ebenfalls Defekt); der nächste Hebel ist der ML-Pfad (BANQUET-Severity)
bzw. der Volltitel-Kontext, zu bewerten in der finalen Messkampagne.

## 3. Klasse C — Enhancer/Booster — **[FORMULIERUNG OFFEN]**

**Phasen:** 16 (Final-EQ), 21/35/42 (§0a-verboten, copilot-instructions.md),
37 (Bass), 38 (Presence), 39 (Air), 44/45/51 (Instrument-Enhancer), 46
(Spatial) u. a. — **plus phase_04 (EQ/RIAA)** als Grenzfall (Härtung,
Defense-in-depth): Isoliert (ohne Auswahl-Mandat) wendet phase_04 die
RIAA-Basiskurve auf `material_type=vinyl` an — gemessen 2026-12-08:
−49 %/−52 %/−35 % Bass/Mid/High auf einer bereits entzerrten Flachdatei.
**Im Produktionspfad ist die Phase jedoch defekt-mandatiert:**
`_select_phases` wählt sie nur bei `RIAA_CURVE_ERROR > 0,12` (Disc-Medien),
`BIAS_ERROR > 0,12` oder `DOLBY_NR_MISMATCH > 0,10`. Der Doppler-Titel
(stereo_imbalance, kein RIAA-/Bias-/Dolby-Defekt) erfüllt das nicht ⇒
kein Pipeline-Befund. Empfehlung: internes „kein Mandat → keine Basis-
Kurve“-Gate als Fail-Safe gegen Fehl-Aufrufe; niedrige Priorität.

**Invariante C — Mandat (Entwurfs-Wortlaut, noch zu schärfen):**
> Ein Enhancer verändert die Spektral-Bilanz nur mit **Mandat**:
> - **Restoration-Modus:** Stärke Default **0**; Eingriff nur bei hörbarem
>   Defekt-Bedarf (Audibility-Trigger, „Standard-Eingriff = 0“ —
>   Zielformel-Verdrahtungs-Vertrag 2026-12-08, Prinzip 3).
> - **Studio-Modus:** nur innerhalb der lexikografischen Wohlklang-Ordnung
>   (Hörordnung): niemals Tier-4-Gewinn (brillanz/groove/listening_fatigue)
>   auf Kosten von Tier-1/2 (authentizitaet/natuerlichkeit/waerme).

Energie-Erhalt wäre hier Selbst-Aufhebung (der Zweck ist Bilanz-Änderung).
§0a bannt heute nur 21/35/42 — die Mandats-Regel generalisiert das Prinzip
auf alle Enhancer **und auf Mandats-Korrekturen wie phase_04**. **Befund
2026-12-08 zur Mandats-Lage:** Die Booster sind auf Auswahl-Ebene bereits
**material-mandatiert** (Vinyl-Liste: nur crackle/wow/rumble — KEINE
Booster; mp3_low → presence+air, mp3_high → air, aac → presence,
jeweils §6.2/§8.5A (Spec 07)). Die isolierten Voll-Stärke-Messungen
(phase_39 Air +52 %, phase_37 Bass +31 %, phase_38 Presence +13 %) sind
damit kein Pipeline-Befund, sondern das **Phasen-Ceiling**. Die Lücke ist
feiner: Das Mandat ist material-grob statt defekt-/audibility-fein —
innerhalb eines mandatierten Materials läuft der Booster immer mit Profil-
Stärke, unabhängig vom gemessenen Bedarf dieses Files („mehr Bearbeitung
als nötig“-Risiko bleibt).

**Erkenntnis-Lücke (für die Ratifizierung nötig):**
1. Exakte Mandats-Definition: welcher Defekt-Befund rechtfertigt welche
   Enhancer-Stärke (Verknüpfung mit dem Defekt-Scanner + Audibility-Gate).
2. Nachweis, dass die Drosselung die Never-worsen-Retries reduziert
   (cProfile-Befund 2026-12-08: 909 s Retry-Last).
3. (erledigt 2026-12-08) Pipeline-Kontext-Check phase_04: die Phase ist auf
   Auswahl-Ebene defekt-mandatiert (`RIAA_CURVE_ERROR`/`BIAS_ERROR`/
   `DOLBY_NR_MISMATCH`), der isolierte −50 %-Befund ist kein Pipeline-Pfad —
   verbleibt nur als Härtungs-Empfehlung (s. Phasen-Aufzählung).

## 4. Klasse D — Dynamik — **[TEILWEISE FORMULIERT]**

**Phasen:** 10 (Kompression), 11 (Limiting), 18 (Gate), 26 (Expansion),
36 (Transient-Shaper), 47 (TruePeak).

**Invariante D — Transparenz:**
> Soft-Knee 6 dB/200 ms Hanning statt Hard-Clamp (§III (copilot-instructions.md));
> Zeitkonstanten material-adaptiv ohne Pumpen; Zeuge:
> `temporal_consistency_guard.py`.

**Schärfung offen:** harter Energie-Sprung-Deckel je Fenster (gemeinsam mit
Klasse B festzulegen).

## 5. Klasse E — Pegel/Normalisierung — **[FORMULIERT]**

**Phasen:** 30 (DC), 40 (Loudness), 41 (Output-Format).

**Invariante E:** ITU-R BS.1770-4 / EBU R128 + TruePeak-Guards. Keine Lücke.

## 6. Klasse F — Orchestrierung — **[FORMULIERT, belegt]**

**Betrifft:** Never-worsen-Retries, Thread-Modell, Budget-Instrumentierung
(`unified_restorer_v3`, `autonomous_quality_arbiter`, Denker).

**Invariante F — Attribution-first:**
> 1. Never-worsen-Abweichungen werden **attribuiert** (DRT-13), und nur die
>    verletzende Phase/Region wird erneut gefahren — nie eine
>    Voll-Titel-Wiederholung.
> 2. Budget-Timings müssen die dominante Wandzeit erklären; Retry-/Lock-Zeit
>    wird als eigener Bucket ausgewiesen.

**Beleg (cProfile 2026-12-08, 12-s-Mono-Fenster Zeno, 1395,8 s):**
1381,7 s Lock-Warten (52 Erwerbe; davon 1367,6 s über 4 Thread-Joins à
~342 s) — 4 Threads je Orchestrierungs-Pass dominieren die Wandzeit.
`resolve_never_worsen` 489,5 s inkl. Retry 485,3 s. **Präzisierung
(2026-12-08):** `bridge.normalize_user_mode("balanced")` → fail-safe
**"Restoration"** (kanonischer Vertrag) — der Sweep läuft im Restoration-
Modus; der balanced-Retry ist dort eine **echte, weniger aggressive
Parameter-Stufe** (§v10.26-Leiter), KEIN bit-identischer Zweitlauf. Der
Retry-Skip (Taxonomie §7, erledigt) greift nur bei balanced-Erstläufen.
Der Zeno-Retry feuert weiterhin, weil **Mono-Titel nach den Klasse-A-
Fixes weiter Never-worsen verletzen** — die Klasse-B-Lücke
(Selektivität der Mono-Defekt-Entferner) ist damit die nächste Wurzel für
Wohlklang UND Laufzeit. Die Energie-Fixes (Klasse A) beseitigen die
Verletzungen an der Stereo-Wurzel („Safety by correctness statt safety by
compute“); die Retry-Lokalität bleibt der zweite, unabhängige Hebel.

## 7. Ratchet-Plan

| Klasse | Pin | Zeitpunkt |
|---|---|---|
| A | Text-Pin (Makeup-Gain-Invariante) + Verhaltens-Test je Korrektur-Phase | **erledigt**: `tests/normative/test_energie_erhalt_invariante_norm.py` (5/5 grün) |
| F | Pin auf `_nw_retry_fn` (Phasen-Lokalität) + Budget-Erklärungsquote | **Teil erledigt**: Retry-Skip bei balanced-Erstlauf (wirkungsloser Zweitlauf entfernt, cProfile-Beleg); Attributions-Pin + Erklärungsquote offen |
| B, C | erst nach Schließung der Erkenntnis-Lücken (Abschnitte 2/3) | nach Ratifizierung |
| D | Fenster-Deckel gemeinsam mit B | nach B |

## 8. Verbindlichkeit und Anschluss

Dieser Entwurf bindet nichts. Nach Ratifizierung: normative Dokumente
nachziehen (Abschnitt 0) und das zugehörige Pre-Commit-Skript. Bis dahin
gilt für die gefundenen Invarianten der Status: Klasse A/F formuliert und
belegt (Fixes im Arbeitsbaum, System-Abnahme über die Volltitel-Neumessung
ausstehend), Klasse B/C als markierte Lücken für die nächste
Erkenntnis-Runde.
