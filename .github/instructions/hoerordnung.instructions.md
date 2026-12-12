# Hörordnung — Psychoakustische Wahrheits-Ordnung (normativ)

> **Status:** Normative Spitze für Hör-Entscheidungen. Diese Datei steht in der
> normativen Kette (AGENTS.md §1) **über** `musical_goals.instructions.md`,
> `dsp.instructions.md` und den Goal-Specs — aber **nur** für die Frage, welche
> Größe bei Konflikt den Ausschlag gibt. Die Berechnung der Messgrößen bleibt
> unverändert dort normativ, wo sie definiert ist.
>
> **Grundsatz (vgl. 01_musical_goals.md, Einleitung):** „Der CausalDefectReasoner
> kann irren — das Ohr nicht." Diese Datei operationalisiert diesen Satz.

Arbeitssprache: Deutsch. Alle §-Zitate mit Quelle.

---

## 1. Die Rolle der Messwerte: Zeugen, nicht Richter

Technische Metriken (MUSHRA/NSIM/MCD, HPI, die 15 Musical Goals, VQI,
Goosebumps, HPE) sind **Evidenz**. Kein einzelner Messwert darf allein eine
Entscheidung mit destruktiver Wirkung tragen (Re-Run, Veto, Rollback, Phase-
Strip). Solche Entscheidungen laufen immer über die Ebenen in §2.

Ausnahme: Die Härte-Invarianten der Ebene 1 (§3) sind selbst die oberste
Entscheidungsinstanz — sie sind die operationalisierte Form dessen, was das
Ohr niemals akzeptiert.

**GPU-Backends sind Zeugen-Träger (2026-09-18, §III.9 (copilot-instructions.md)):**
Ein Beschleuniger (ROCm/MIGraphX/CUDA) darf Messwerte nur liefern, wenn er
numerisch gegen den kanonischen ONNX-CPU-Zeugen paritätsverifiziert ist
(rel ≤ 1e-3 auf strukturierten Feeds). Numerisch abweichende Kernels
(6 dokumentierte ORT-ROCm-Defekte, rel 0,19–0,98) hätten sonst als
„Evidenz“ entschieden — das verletzt die Zeugen-Rolle. Deshalb: Torch-ROCm-
Kerne mit Paritäts- und Determinismus-Nachweis (§G5 (copilot-instructions.md)),
ONNX als reiner CPU-Fallback (§V6 (copilot-instructions.md)).

**Gesangs-Gate (2026-09-18):** Gesangsgeführte Bearbeitung (Phonem-DSP,
LyricsGuidedEnhancement) ist eine Never-worsen-Ausnahme: Sie darf nur auf
bestätigtem Gesang wirken. Sprachmodelle halluzinieren auf Instrumental-
Musik (gemessen: 24 Wörter/s — physiologisch unmöglich) — deshalb gilt:
`vocal_presence` (p(no_speech), Token-Konfidenz, Wortdichte ≤ 12 W/s) unter
0,15 → Signal bleibt bit-identisch; schwache Wörter (confidence < 0,30)
werden übersprungen; unsichere Präsenz skaliert die Stärke linear. Das Ohr
entscheidet nie auf der Grundlage halluzinierter „Evidenz“.

**Referenz-Disziplin der Ziel-Messung (2026-11-29):** Jede
Ordnungs-/Qualitäts-Delta-Messung misst Eingang und Ausgang mit
**identischer Mess-Konfiguration** (Referenz, Material-Kontext,
Zusatz-Zeugen). Der **degradierte Eingang ist als Qualitäts-Referenz
unzulässig** — Referenz-basierte Authentizitäts-/Timbre-Metriken vergleichen
dann gegen den SCHADEN, und jede Reparatur senkt diese Ziele per
Konstruktion (Phantom-Delta-Befund 29.11.; Literatur: Torcoli et al. TASLP
2021, NORESQA, NOMAD — siehe
`docs/reports/current/2026-11-29_literatur_referenz_anker_und_metriken.md`).
Saubere Referenz oder referenzfrei (`reference=None`). Die Ebenen (§2),
Schwellen und die Prioritätsfolge bleiben unverändert — die Regel korrigiert
nur die Mess-BASIS. Maschineller Spiegel: §III-`[RELEASE_MUST]` in
copilot-instructions.md + Pin `tests/unit/test_wo_delta_basis_gleichmessung.py`.

## 2. Die vier Ebenen

Jede Ebene dominiert die darunterliegende. Eine Entscheidung auf Ebene n darf
niemals eine Invariante der Ebene < n verletzen.

1. **Hör-Invarianten** — unverhandelbar (siehe §3)
2. **Audibility-Schicht** — nur Hörbares wird repariert (§4)
3. **Wohlklang-Ordnung** — lexikografische Ziel-Hierarchie (§5)
4. **Einladungs-Gate** — positiver Wohlklang-Nachweis (§6)

## 3. Ebene 1 — Hör-Invarianten (Veto-Bereich)

Verletzt eine Phase eine dieser Invarianten, wird die **verursachende Phase
zurückgenommen oder geblendet** — nicht erst am Pipeline-Ende „wiederhergestellt".

| Invariante | Messung (bestehend, normativ dort) | Schwelle |
|---|---|---|
| Stimm-Identität | `singer_identity_cosine` (Spec 01 §2.35c/d) | ≥ 0.92 (kein Unterschreiten durch irgendeine Phase) |
| Konsonanten-/Atem-Energie | `consonant_clarity` (Spec 01 §2.35d-ii) | ≥ 0.85 |
| Vibrato-Erhalt | `vibrato_precision` (Spec 01 §2.35d-i) | Rate-Fehler ≤ 0.3 Hz, Tiefen-Erhalt ≥ 0.85 |
| Dynamikbogen | EmotionalArc (Spec 01 §2.35e) | Arc-Korrelation ≥ Schwelle aus §2.35e-ii |
| Atem-Zeitstruktur | BreathEmotionClassifier-Segmente | Anzahl/Position der Atemer dürfen sich durch NR nicht um > 10 % ändern |
| Stereo-Abbildung (binaural) | ITD/ILD/IACC gegen den Input (delta-basiert) — Messgrößen + JNDs in §8b | Warn ab JND 1 (Log), **Hard-Fail ab JND 2 → Rollback** der verursachenden Phase auf Input/HPI-Best (`STEREO_SAFETY_HARD_FAIL`) |
| Sprach-/Gesangsverständlichkeit (SII-Proxy, L1 aus dem Spec-SOTA-Audit 2026-11-09) | `sii_delta` gegen den Input (delta-basiert, ANSI-S3.5-**angelehnte** Band-Wichtung, 18 Bänder 160 Hz–8 kHz; relativer Proxy, kein ANSI-S3.5-SII — Rauschen ohne Stimme liegt bei 0,75; über den ganzen Titel in 2-s-Abschnitten, `delta` = schlechtester Abschnitt, `delta_gesamt` zusätzlich — D-K3-168), Träger `UnifiedRestorerV3._sii_zeuge_meta` → `metadata["sii_zeuge"]` in Einzel-, Chunked- und Options-Pfad | Verschlechterung > 0.05 SII (Panel-Vorbelegung `vorbelegung_hoerpanel_offen`) ⇒ **Befund (Report-Only, `hoer_instanz=vorzulegen`)**; die Rücknahme-Schwelle (Blend) bleibt Panel-Entscheidung — Harness-Invariante 20 |

**Verboten:** Eine Ebene-1-Verletzung durch „Recovery-Kaskade" zu kaschieren,
wenn die Ursache eine identifizierbare Einzelphase ist (Ursache statt Symptom —
§V7 (copilot-instructions.md)).

**Umsetzung (kanonisch):** `backend/core/dsp/level_1_invariants_guard.py`
(`check_level_1_invariants`/`Level1Result`) misst alle fünf Invarianten nach
jeder Phase; der zentrale Phasen-Hook (`unified_restorer_v3.py`) blendet die
verursachende Phase bei Verletzung Richtung Phasen-Eingang zurück
(`blend_factor < 1.0`). Für die definierenden Härte-Fälle greift dieselbe
Stelle mit harter Phasen-Rücknahme: §SCK-R (Spektralfarben-Korrelation < 0.60)
und §WBG-R (Einzelphasen-Wärmeband-Verlust > 3 dB, Restoration) — Metadatum
`hearing_invariant_retreat`, kumulativer Wärme-Tracker wird zurückgedreht
(Ursache statt Symptom — §V7 (copilot-instructions.md); keine
End-Gate-Kompensation). Die sechste Invariante (Stereo-Abbildung) ist über
`_evaluate_stereo_safety_guard` verdrahtet (Verankerung 2026-11-08):
Warnstufe loggt (`itd_drift_gt_30us` u. a.), Hard-Fail
(`STEREO_SAFETY_HARD_FAIL`) rollt auf `_hpi_best_rollback_audio` bzw. das
Original zurück — delta-basiert gegen den Input (§8b-Regel 1: nur eine
Verschlechterung ist ein Befund; analoge Träger tragen inhärenten
L/R-Versatz).

## 4. Ebene 2 — Audibility: Reparaturziel ist die Maskierungsschwelle

Reparatur gilt als **abgeschlossen**, wenn ein Defekt **unter der psychoakustischen
Maskierungsschwelle** liegt — nicht wenn sein Messwert Null ist.

**Reparatur-Auftrag (§G13 (copilot-instructions.md), Verbesserungs-Pflicht):**
Never-worsen ist der Boden, nicht das Ziel. Für JEDE der 65 DefectTypes gilt
messbar: (a) Rest ≤ Maskierungsschwelle − 6 dB Marge (`objective_met`),
(b) Reparaturquote Q ≥ 0,5 (defekt_delta, `REPARATURQUOTE_ZIEL`),
(c) Kontrollregionen Δ ≈ 0, (d) Frage B „kein hörbares Musikmaterial
entfernt" NIE OK — die Hör-Invarianten (Ebene 1) dominieren jede
Verbesserung. Konsistente Erreichbarkeit über das kanonische Messprotokoll
(Seed 42, ≥ 6 Paare, p25-Pegelmatching, JND 0,05) und die Coverage-Gates
(`scripts/defect_coverage_check.py`): ohne Messung ist eine Klasse offen,
nie „bestanden". Physikalisch irreduzible Reste werden klassifiziert (§G10
(copilot-instructions.md)). Stärke-Änderungen aus Q-Befunden nur über §4.

- **Erzwingbare Instanz (kanonisch):** `backend/core/dsp/audibility_targets.py`
  — `residual_audibility` (Nutzung als `is_audible`) misst mit EINER Messung in
  der `masking_model`-Domäne Hörbarkeit (`audible`), Zielabnahme
  (`objective_met` = `delta_db <= threshold_db − margin_db`, Default-Marge 6 dB)
  und liefert die Dosierung über `repair_strength_for` (Stärke ∝
  Hörbarkeits-Überschuss, geclippt [0.25, 1.0], zentral
  §V7 (copilot-instructions.md)-skaliert). Nachgangsprüfung jeder Reparatur:
  `repair_objective_met`/`verify_declick_repair` — Frage A „kein hörbarer
  Restdefekt?" (Rest unter Ziel), Frage B „kein hörbares Musikmaterial
  entfernt?" (**NIE OK**); Golden-Ear-Referenzkette (`witness_chain`,
  `golden_ear_corpus.reference_pair`); hartes Gate vor Export
  (§0c (copilot-instructions.md): „degraded" statt stiller Verschlechterung).
- **Ohren-Kalibrierung statt Modell-Autorität:** Hörbarkeitsgrenzen werden pro
  Defektklasse am Hörpanel gemessen (Golden-Ear-Korpus
  `backend/core/golden_ear_corpus.py` — `inject_at_margin`-Rückführung,
  `calibration_report`; 2AFC-Hörpanel-Kette `scripts/mushra_harness.py` und
  `scripts/hoerpanel_player.py`) und kalibrieren die Instanz —
  Literatur-Vorbelegungen tragen Status `vorbelegung_hoerpanel_offen`.

- Maßgeblich: Masking-Modell nach ISO 11172-3 (Bark) für den NR-Masking-Guard
  (§2.62 (dsp.instructions.md)); für Residuum-Salience und P1-3-Masking-JND gilt
  seit v10.0.8 die Moore-&-Glasberg-Spreizung auf ERB-Distanz (§2.69d
  (dsp.instructions.md)) — asymmetrisch (Aufwärts-Masking > Abwärts) und
  level-abhängig (SOTA-Upgrade, Kalibrierung §8a: Checks 13/14). Beide zeitlich
  **und** spektral lokal.
- **Temporal-Masking-Integration (2026-11-08):** Die erzwingbare Instanz
  `audibility_targets.residual_audibility` misst jetzt auch die ZEIT-Dimension:
  Liegt der Residual-Schwerpunkt in einer Forward-Masking-Zone des Kontexts
  (`temporal_masking.compute_zones`, Zwicker & Fastl §4.2), wird die effektive
  Schwelle um bis zu **6 dB** angehoben (konservativ unter den Literaturwerten
  ≈10–20 dB, Moore 2003; die bestehende 6-dB-Marge bleibt zusätzlich).
  Vertrag: `residual` und `context` müssen zeitaligniert sein (voll-längige
  Arrays; der Schwerpunkt des Rests trägt die Song-Position). Fail-closed:
  Messfehler ⇒ boost=0 (keine Aufweichung). Ergebnis-Transparenz:
  `threshold_db_eff`/`temporal_boost_db`/`in_forward_mask_zone` im Report.
  Harness-Invariante 19; Wirkungs-Test `test_temporal_masking_kippt_audible_konservativ`.
- **Cross-Ear/BMLD-Freisetzung (L3; Modell korrigiert 2026-12-12, D-K3-169 C5):**
  `residual_audibility` akzeptiert optional ein `stereo_pair` (Rest, Kontext). Die
  binaurale Verarbeitung kann einen Defekt nur **hörbarer** machen als die monaurale/
  diotische Schätzung: BMLD ist eine Schwellen-**Senkung**, wenn sich die interaurale
  Konfiguration von Ziel (Rest) und Maskierer (Kontext) unterscheidet (N0S0 = 0 dB,
  NuS0 ≈ 3 dB, NπS0/N0Sπ ≈ 15 dB bei ~500 Hz; Durlach 1963 Equalization-Cancellation,
  Culling et al. 2001). Umsetzung: `interaural_cues.bmld_release_db(ρ_Kontext, ρ_Rest)`
  aus den signierten Lowband-Korrelationen (250 Hz–1 kHz), Breitband-Obergrenze **6 dB**
  (der Effekt fällt oberhalb ~1,5 kHz auf wenige dB). Die effektive Schwelle sinkt um
  `binaural_release_db`; `binaural_boost_db` = −Freisetzung (≤ 0). (Die frühere Fassung hob
  die Schwelle für kohärente Reste an — physikalisch umgekehrt, N0S0 und NπS0 lieferten
  identisch 6 dB.) Fail-closed: Messfehler ⇒ 0. Ohne `stereo_pair` unverändert.
  Ergebnis-Transparenz: `binaural_release_db`/`binaural_boost_db`/`bmld_rest_corr`/
  `bmld_ctx_corr`. Harness-Invariante 21; Wirkungs-Test `test_cross_ear_bmld_release`.
  **Träger-Status (ehrlich, 2026-11-09):** die Fähigkeit ist kalibriert und
  testgedeckt, aber **noch von keinem Produktionspfad übergeben** —
  `repair_objective_met`/`verify_declick_repair` (die einzigen Audibility-
  Verbraucher) arbeiten mono. Eine Aktivierung im Entscheidungspfad ist
  klangwirksam und läuft deshalb ausschließlich über §4/Flag; bis dahin bleibt
  die effektive Schwelle bit-identisch. Kein Phantom-Anspruch einer Wirkung.
- Jede Reparatur-Entscheidung (Phase an/aus, Stärke, Re-Scan) fragt zuerst:
  **„Ist dieser Defekt über der Maskierungsschwelle hörbar?"** Nur dann wird
  repariert.
- Berichte (z. B. §v10.703 Defekt-Countdown, §B2 Per-Defekt-Reduktion) müssen
  „hörbar" als **„über Maskierungsschwelle"** ausweisen. Ein Re-Scan, der nach
  erfolgreicher Reparatur neue „Defekte" unterhalb der Schwelle meldet, darf
  nicht als Misserfolg gezählt werden.
- **Mindestanforderung an PerceptualSalience:** Der Salience-Filter muss real
  maskieren. Läuft er über einen Abschnitt mit einem Anteil `salient ≥ 0.99`
  bei breitbandigem Musikmaterial, ist er als Pass-Through zu behandeln und
  darf keine Audibility-Entscheidung tragen (Befund 2026-08-23: 12969/12969
  salient, mean=1.000).
- **Vollständigkeits-Pflicht (universell, §G10 (copilot-instructions.md)):** Das
  Ziel „unter der Schwelle" gilt für ALLE DefectTypes über den GESAMTEN Song
  jedes beliebigen Imports (§G12 (copilot-instructions.md)) — kein Typ gilt ohne
  Messung als unhörbar (unbewiesen ≠ bestanden). Der Export trägt den
  per-Typ-Audibility-Report (`defect_residual_audibility` ≤ 0 dB je Typ);
  physikalisch irreduzible Reste werden als solche klassifiziert und begründet.
  Erfolgs-/„vollständig"-Meldungen ohne diesen Nachweis sind unzulässig.

## 5. Ebene 3 — Lexikografische Wohlklang-Ordnung

Bei Zielkonflikt gilt die Reihenfolge strikt — ein höherrangiges Ziel darf für
kein niederrangiges gesenkt werden. Der Pareto-Tie-Break nach Hörpriorität
(Spec 01 §2.36) wird von der End-Gate-Ausnahme zur Regel für **alle** Phasen
und für die FeedbackChain-Boosts.

1. **Natürlichkeit** (P1: DNSMOS/SingMOS, HNR, Mikrodynamik — Spec 01 §2.34, §MKK (dsp.instructions.md))
2. **Wärme** (§WBG 200–800 Hz-Balance — §V25 (dsp.instructions.md), waerme P4)
3. **Klarheit / Durchhörbarkeit** (Maskierungs-SMR — transparenz, sep_fidelity)
4. **Brillanz** (bounded durch Material-BW-Ceiling — §6.2c, §2.46a Chain-End-Ceiling)

**Verboten:** Ein Brillanz-/Transparenz-Boost, der Wärme oder Natürlichkeit
senkt — unabhängig davon, ob der Einzel-Score des Boost-Ziels steigt
(Teamwork- statt Dominanz-Prinzip, Spec 01 §1.2c).

Seit v10.1.0 wird Ebene 3 zusätzlich maschinell auditiert: `WohlklangOrdnungGate`
(`backend/core/wohlklang_ordnung_gate.py`) verifiziert die Dominanz-Konformität
von Kandidaten-Entscheidungen auf Basis von `goal_priority_protocol.py` und meldet
Verstöße an die GUI-Ampel (`hearing_gates_summary.py`). Kein neuer Schwellwert,
keine Regeländerung — vgl. §8, Zeile „3“.

**§5a Konstruktive Ordnungs-Konformität (2026-11-25, Muster-Befund):**

Muster-Befund (Beleg `docs/reports/current/2026-11-25_muster_wohlklang_ordnung_rollback.md`):
die Standard-Verarbeitung kaufte auf bestimmtem Material Brillanz-/Wärme-/
Transparenz-Gewinne mit **Stufe-1-Verlusten** (Authentizität, Emotionalität,
Timbre-Authentizität) — 1.797 Verstöße in einem Beleg-Log — und korrigierte
dann mit vollständigem Rollback (blend_factor 0.0): **die gesamte
Restaurations-Arbeit wurde verworfen, Eingang = Ausgang.** Daraus gilt:

1. **Konstruktiv statt korrektiv:** Die zentrale Stärke-Logik (§V7
   (copilot-instructions.md): zentral, keine phasen-individuellen
   Schwellwerte) begrenzt die Anreicherungs-Phasen so, dass der Ausgang die
   lexikografische Ordnung **nativ** erfüllt. Der korrektive Voll-Rollback
   ist nur als **Notfall** zulässig, kein akzeptierter Normalzustand.
2. **Restauration-Verlust zählen:** Jeder Voll-Rollback wird maschinell
   gezählt (Verletzungs- und Rollback-Zähler je Lauf, report-only in
   `result.metadata.wohlklang_ordnung(_enforcement)`).
3. **Maschinelles Erfolgskriterium (delta-basiert):** Auf dem
   Schadens-Korpus (`scripts/wohlklang_ordnungs_sweep.py`) gehen Verletzungs-
   und Voll-Rollback-Zähler gegen **0**, ohne dass die Stufe-1-Deltas sinken
   (Never-worsen). Die Hör-Instanz validiert anschließend (§4).
4. **Blend-Hygiene:** Der korrektive Blend (verarbeitet ↔ unverarbeitet)
   mischt zwei spektral/phasen-verschiedene Signale — wo er unvermeidbar ist,
   gilt der kleinste blend_factor, der die Ordnung wiederherstellt, niemals
   0.0 als Default-Lösung.

**§5b Chirurgische Dosierung — Feed-Forward-Schutz (2026-11-25):**

Die Reparatur-Stärke wird je Bark×Frame-Kachel **VOR der Aktion** dosiert,
nicht nachher korrigiert (Vorrang der konstruktiven vor der korrektiven
Konformität, §5a):

1. **Maskiert ⇒ kein Eingriff:** SMR ≤ 0 (Defekt-Energie unter der
   Maskierungsschwelle) ⇒ Erlaubnis 0 — ein unhörbarer Defekt ist erledigt
   (Ebene 2), die Musik bleibt unberührt.
2. **Musik-/Gesangs-Schutz:** Intentionale Musik und Gesang (§AID-1
   intentionality, phoneme_timeline, panns_singing) drosseln die Erlaubnis
   multiplikativ — voll geschützte Kacheln erhalten keine Reparatur.
3. **Ziel:** Rest ≤ Maskierungsschwelle − 6 dB Marge (§G13
   (copilot-instructions.md)); volle Stärke nur auf klar hörbaren Defekten
   (SMR > Marge).
4. **Kanonische Entscheidungs-Funktionen (reine Funktionen, §G5):**
   `backend/core/psychoacoustic_masking_model.py::reparatur_erlaubnis_aus_smr`
   (skalar) und `reparatur_erlaubnis_karte` ([n_frames × 24]). Die
   Dosierungs-Kurve ist eine Konvention; ihre Kalibrierung gegen
   Hör-Befunde läuft über den Ordnungs-Sweep und das §4-Verfahren.

## 6. Ebene 4 — Einladungs-Gate (positiver Nachweis)

„Wohlklang, in den sich das Ohr hineinlegt" ist ein **positives** Kriterium und
wird als Fenster-Gate gemessen, nicht als Einzelwert:

- **Zeitverlauf-Gate:** Rauigkeit (Daniel-Weber, asper), Schärfe
  (DIN 45692, acum), Lautheit (Zwicker/Bark, ISO 532-1) über Fenster
  (z. B. 5 s, überlappend). Das Gate ist erfüllt,
  wenn keine Roughness-Spitze `asper > 0.5` in Stimmen-/Klimax-Zonen liegt und
  der Sharpness-Verlauf keine Sprünge > 0.2 acum zwischen benachbarten Fenstern
  aufweist. (Die Größen sind bereits als Gewichtungs-Input in Spec 01 §2.56
  Stufe 3 definiert — hier werden sie zum eigenständigen Gate.)
  Die physikalisch benannten Helfer und HPE verwenden gemeinsame Kerne:
  `zwicker_metrics` (Daniel-Weber, zahlenparitätsgeprüft gegen MoSQITo 1.2.1)
  und `zwicker_loudness` (MoSQITo 1.2.1, spezifische Norm-Lautheit und
  DIN-Schärfe). Messfehler, nichtendliche Werte bzw. zu kurze Eingaben oder
  ausdrücklich übergebene, nicht messbare Referenzen sind unbewiesen, kein
  bestandenes Einladungs-Gate. Ein fehlgeschlagener Messkern darf keinen
  Nullwert als erfolgreichen Messwert zurückgeben. Dimensionslose Proxys sind separat zu
  kennzeichnen; ECMA-418-2 ist nicht durch Daniel-Weber implementiert.
- **Loudness-Sprünge (Zwicker/ISO 532-1, phon) — delta-basiert (2026-11-08):**
  Die Loudness wird je Fenster gemessen (`compute_loudness_phon` je 5-s-Fenster);
  **Zeitvariable Lautheit (ISO 532-1:2017 / DIN-45631/A1-Struktur, Zwicker; Moore-Glasberg-Variante: ISO 532-3:2023; ISO 532-2 ist nur stationär):**
  `compute_time_varying_loudness` (`zwicker_loudness.py`) — MoSQITo-Zeitmodell
  mit nichtlinearer Zeitbewertung + N5/N10 im nativen 2-ms-Raster —
  ist die normative Referenz für Pegel-Zeitverläufe, wo Fenster-Mittelwerte
  nicht genügen; dokumentierte Abweichungen (deterministisch, keine ad-hoc-
  Steigungs-Interpolation) gelten analog zum stationären Modell.
  `hop_ms` beeinflusst nur das Ausgaberaster, nicht N5/N10. Der einheitliche
  Pegelbezug lautet: Peak-1-Sinus = angenommene 100 dB SPL (keine
  Schallpegelmessung am Ohr). Referenzpegel und Dauerinvarianz werden durch
  Kalibrierungs-Invariante 22 geprüft.
  Der Zeitkern startet kausal im Ruhezustand; ein nichtstummes Titelende
  darf keine Lautheit in vorausgehender digitaler Stille erzeugen. Das
  korrigiert den nachgewiesenen zirkulären Startfehler von MoSQITo 1.2.1,
  ohne Zeitkonstanten oder Abnahmeschwellen zu verändern.
  Befund ist nur eine **Regression der Sprunggröße gegenüber dem Input**
  (`loudness_jump_max > loudness_jump_max_input + 1.0 phon`, JND-Marge) —
  natürliche Musik-Dynamik erzeugt große Sprünge, die kein Artefakt sind
  (Guard-Kalibrierungs-Grundsatz). Ohne Input-Referenz rein diagnostisch.
  Träger: `inviting_sound_gate.py` (`loudness_jump_max`/`loudness_jump_regression`);
  Harness-Invariante 18 (`scripts/horordnung_calibration.py`).
- **Fluktuationsstärke (Zwicker, vacil) — Pumpen-Gate (2026-11-08):**
  NR-Pumpen/Kompressor-Atmen ist ein langsamer (≈4 Hz), global wahrnehmbarer
  Effekt und wird seit 2026-12-12 über den **ganzen Titel** in 60-s-Abschnitten gemessen
  (`_vacil_slices_60s`; der letzte Abschnitt endet am Titelende, vacil = Maximum über
  Abschnitte, bei gleicher Abschnittszahl abschnittsweise gepaarte Regression — D-K3-168;
  vorher nur ein 60-s-Zentrum, ein Pumpen am Titelende blieb unsichtbar)
  (Welch nutzt bis zu 2-s-Segmente, entsprechend 0,5 Hz Bin-Abstand).
  Auch 5 s können 4-Hz-Modulation auflösen; 60 s sind eine
  Aggregationskonvention, keine spektrale Mindestdauer. Der eingesetzte
  Hüllkurven-PSD-Ansatz ist ein empirischer Fluktuations-Proxy, kein
  normiertes vacil-Modell. **Das Kriterium
  ist delta-basiert** (Guard-Kalibrierungs-Grundsatz: absolute Normalwerte
  sind kein Hard-Fail — der musikalische Grundpuls 2–4 Hz liegt im
  Fluktuationsband und treibt echte Musik bis zum Mess-Clip; Messbefund
  2026-11-08 auf der Elke-1977-Referenz: Input und Output beide 10.0 vacil):
  Pumpen-Befund nur wenn `max_vacil > max_vacil_input × 1.20` UND
  `max_vacil > 0.25` (absoluter Boden; V42-Logik auf Song-Ebene). Ohne
  Input-Referenz ist der vacil-Wert rein diagnostisch. Schwelle = Panel-
  Vorbelegung `vorbelegung_hoerpanel_offen` (Golden-Ear-Konvention §4;
  1 vacil = 100 % AM bei 4 Hz; gemessen: 15 % Pump-Tiefe auf
  Rauschhintergrund = 0.27 vacil, ungepumpt < 0.01). Träger:
  `inviting_sound_gate.py` (`max_vacil`/`fluctuation_regression`,
  `reference_audio`-Parameter); Harness-Invariante 15
  (`scripts/horordnung_calibration.py`).
- **Ermüdungs-Abbruch:** Fatigue (experience_runtime) > 0.40 beendet die
  Optimierung (gilt schon in OneTakeExport; hier generell für End-Gate/FC).
  Die audio-basierte Listening-Fatigue (Spektralbalance/Crest/Mikrodynamik,
  `listening_fatigue_metric.py`) wird seit v10.1.0 komponenten-getrieben
  präventiert: `anti_fatigue_pass.py` korrigiert High-Shelf und
  Mikrodynamik-Expansion mit Do-No-Harm; OneTakeExport nutzt denselben Plan
  statt blindem High-Shelf. Kein neuer Schwellwert, keine Regeländerung.
- **Bezugspunkt:** Die Goosebumps-/HPE-Bewertung bleibt erhalten, aber ein
  „EXZELLENT" ersetzt das Einladungs-Gate nicht — beide müssen unabhängig halten.
- **Mess-Material-Konsistenz (2026-11-17):** §4-Sign-off-Entscheidungen MÜSSEN
  auf den drei Vertrags-Referenz-Songs gemessen sein (nicht auf Korpus-Clips).
  B3-Messungen auf Korpus-Clips sind Vor-Filter, kein Beschluss-Material; ein
  Beschluss auf anderem Material ist ungültig und verlangt die Neumessung
  (Konsistenz mit Spec 26 DRT-15: Ablehnung nur mit belegter Komposition).
- **§4-Skalierung (2026-11-17):** Bei mehreren aktivierungsreifen Kandidaten
  werden Sessions gepoolt und priorisiert geführt: (1) Reihenfolge nach
  objektiver Stärke (Regionen-Q/never-worsen), (2) pro Session mehrere
  Kandidaten in getrennten Blöcken mit eigenen Schlüsseln, (3) die MUSHRA-
  n≥30-Beschaffung (Panel) ist Teil jeder Aktivierungs-Planung — kein
  aktivierungsreifer Kandidat bleibt ohne geplanten Hörweg offen. Die
  Proben-Erzeugung liegt bei `scripts/erstelle_hoerproben.py`/
  `erstelle_aspade_hoerpaare.py` (deterministisch, A≠B-verifiziert).

## 7. Konfliktregel — die Hör-Instanz entscheidet

Wenn zwei Messgrößen einander widersprechen, gilt:

1. Hält Ebene 1 (alle Hör-Invarianten erfüllt)?
2. Hält eine **Hör-Instanz** (GoosebumpsQualityChecker oder HPE) auf hohem
   Niveau (Goosebumps ≥ 0.75 bzw. HPE stabil hoch)?

Wenn beides ja: Die widersprechende automatische Metrik wird als
**Messartefakt-Verdacht** behandelt. Sie darf dann **keinen** Re-Run, kein
Veto, keinen Rollback und keinen Phase-Strip auslösen; stattdessen wird eine
Warnung geloggt und die Messung ggf. auf einem korrekten Fenster wiederholt
(Bezug: Alignment-Artefakt-Guard der Wohlklang-Garantie, 2026-08-23).

**Metrik-Ohr-Diskrepanz-Regel (2026-12-08):** Widerspricht eine Defekt-Energie-
Metrik dem Blind-Paar-Hörbefund, dominiert die Hör-Entscheidung und die
Metrik wird hörgestützt **neu kalibriert** — nie das Ohr. Ein Annahme-Gate,
das allein auf Defekt-Energie-Metriken entscheidet, verletzt §1
(Zeugen, nicht Richter); die maschinelle Schranke ist
`scripts/perzeptive_schranke.py::pruefe_hoerbeleg`.

Wenn Ebene 1 verletzt ist, hat die Hör-Instanz **keinen** Vorrang — die
Invariante dominiert.

**Zwei-Ebenen-Zeugen-Pflicht für Aktivierungs-Entscheidungen (2026-11-15,
DRT-5/8/12-Verankerung):** Eine Hör-Entscheidung über die Aktivierung eines
Reparatur-Kanals ist nur entscheidungsreif, wenn BEIDE Zeugen-Ebenen belegt
sind — (a) die Regions-Ebene (Witness-Q je Defektklasse, leak-frei) UND
(b) die Ganz-Titel-Ebene mit beiden Metriken inkl. Kontroll-Lauf ohne den
Kandidaten (musical_goals.instructions.md „Ganz-Titel-Zwei-Metrik-Never-worsen").
Fehlt eine Ebene, ist die Messung nicht entscheidungsreif — die Hör-Instanz
kann die Lücke benennen, aber nicht durch Hören ersetzen (Beleg 2026-11-15:
Jets-vinyl bestand die Regions-Ebene, kollabierte aber auf Ganz-Titel-Ebene
musik_mos −0,551 — erst die zweite Ebene machte die Überrestauration sichtbar).

**Sub-JND-Sperre für Kompositions-Kandidaten (2026-11-17):** Ein
Kompositions-Kandidat der B3-Suche (`scripts/b3_komposition_suche.py`) wird
nur dann für eine Hör-Session empfohlen (`kandidat_empfohlen=true`), wenn die
beste Komposition gegen die Baseline eine **Mindest-JND-Marge auf BEIDEN
Metriken** zeigt — musik_mos ≥ +JND UND defektlast ≤ −JND (JND =
`JND_TOLERANZ` aus `backend/core/dsp/wohlklang_zeuge.py`, EINE Quelle).
Sub-JND-Kandidaten verbrauchen keine Hör-Sitzung der menschlichen Instanz
(Befund 2026-11-11: beste Komposition W-3,W-8 lag sub-JND); stattdessen
Ursachen-Analyse (§V7 (copilot-instructions.md)).

**Zeugen (Report-Only):** `musik_mos` und `defektlast` (zertifiziert,
Spearman 0,95) sowie der **Defekt-Delta-Witness** (`aurik.defektdelta/3`,
§G191 (GEBOTE.md); /3 trägt zusätzlich den gain-invarianten
Sättigungskanal 1/Crest, D-K3-95/97) sind Zeugen, keine Richter: Sie
dokumentieren, wo und wie Reparatur wirkt (Regionen-Deltas,
Reparaturquote Q), lösen aber **keinen**
Re-Run, kein Veto, keinen Rollback und keinen Phase-Strip aus. **Ausnahme
(DRT-10/M1, 2026-11-17):** Der Ganz-Titel-Produktions-Verdikt hat keine reine
Zeugen-Rolle — Überrestauration (defektlast-Gewinn ≥ JND bei musik_mos-Verlust
≥ JND) degradiert **jeden** Lauf (§0c) und löst, sofern die Hör-Instanz nicht
hoch hält (HPI < 0,75 — die §7-Schutzbedingung „Ebene 1 + hohe Hör-Instanz"
greift nur bei HPI ≥ 0,75), den **Identitäts-Rollback** auf den Eingang aus;
bei hoher Hör-Instanz gilt der Messartefakt-Verdacht (kein Rollback). Der
Defekt-Delta-Witness trägt **kein** Richtungszertifikat, solange seine
Regionen-Urteile nicht gegen Hör-Labels kalibriert sind (D-K4-9); bis dahin
darf er B3-Beschlüsse nur **begleiten**, nie eine Bedingung ersetzen.

## 8. Maschinen-Wahrheit — wo die Ebenen leben

Die Ebenen binden Komponenten an ihre Rolle (Berechnung bleibt bei den
jeweiligen Mess-Definitionen; hier zählt nur der Entscheidungsfluss):

| Ebene | Träger |
|---|---|
| 1 | VQI-Gate + singer_identity-Rollback + EmotionalArc (UV3, Spec 01 §2.35c–e), ConsonantClarity; **§SCK-R/§WBG-R** Phasen-Rücknahme im zentralen Phasen-Call (`unified_restorer_v3.py`, Konkretisierung zu V24/V25 in dsp.instructions.md), **Level-1-Guard-Blend** (`level_1_invariants_guard.check_level_1_invariants` → `blend_factor < 1.0`), **Witness-Veto** (`witness_correction_loop.py`: `compute_witness_veto`/`apply_witness_veto` → `global_scalar`/`family_scalars`) |
| 2 | `compute_masking_threshold_iso11172` (dsp §2.62), PerceptualSalience (Pass-Through-Guard), `residuum_masking.py` (3. Blend-Term), `_should_skip_masked_phase` (Stufe B), §v10.703-Countdown (Stufe A: ERB-maskierte Events), **`audibility_targets.residual_audibility`/`repair_objective_met`/`repair_strength_for`** (erzwingbare Hörbarkeits-Instanz, Ziel „Maske − Marge", Default 6 dB; Alias `is_audible`; **Temporal-Masking-Integration 2026-11-08: Forward-Masking-Zonen heben die effektive Schwelle um bis zu 6 dB — Harness-Invariante 19**; **Cross-Ear/BMLD-Freisetzung (EC-Modell, korrigiert 2026-12-12): unterschiedliche interaurale Konfiguration von Rest und Kontext SENKT die effektive Schwelle um bis zu 6 dB — Harness-Invariante 21**), **`golden_ear_corpus.py`** (Ohren-Kalibrierung: `inject_at_margin`/`calibration_report`; Hörpanel-Status `vorbelegung_hoerpanel_offen`), **`temporal_masking.py`** (Forward-Masking-Zonen, Zwicker & Fastl 1999 §4.2; NR-Stärke-Boost nur in maskierten Nachklang-Fenstern — Harness-Invariante 17), **`pre_echo_detector.py`/`pre_echo_model.py`** (Pre-/Post-Masking-Artefakt-Schutz), **`tonality_gate.py`** (§23-TONALITY: tonales/sauberes Signal ⇒ spectral_denoiser-Passthrough; Harness-Invariante 16) |
| 3 | GoalPriorityProtocol (Spec 01 §2.34) + `HEARING_TIER_MAP`/`hearing_tier()` (Hörordnungs-Dominanzstufe), `goal_weights` (§2.56), PhaseConductor/PMGG; Guards in FeedbackChain (intern + UV3-Callback) und End-Gate-Ranking; `wohlklang_ordnung_gate.py` (`WohlklangOrdnungGate`, maschineller Audit der Dominanz-Konformität, meldet Verstöße an die GUI-Ampel) |
| 4 | `inviting_sound_gate.py` (Fenster-Gate: Roughness/Sharpness + **Fluktuationsstärke `max_vacil` — Pumpen-Gate 2026-11-08** (Harness-Invariante 15) + **Lautheits-Sprünge `loudness_jump_max` — delta-basiert, 1-phon-JND-Marge, Harness-Invariante 18**), experience_runtime (fatigue_index), GoosebumpsQualityChecker, OneTakeExport |
| §7 Konfliktregel | Wohlklang-Garantie-Alignment-Guard, af-false-positive-Handling, MQA-Verdict-Kennzeichnung („Messartefakt-Verdacht“) |

Änderungen an diesen Trägern bleiben der jeweiligen Spec unterworfen; diese
Datei regelt nur den Entscheidungsfluss zwischen ihnen.

## 8a. Kalibrierungs-Wächter

`scripts/horordnung_calibration.py` prüft die psychoakustischen Invarianten der
Hörordnungs-Module gegen synthetische Referenz-Signale mit bekannten
Eigenschaften (Roughness-/Sharpness-/Residuum-Monotonie, Maskierungs-Richtung,
Hörstufen-Konsistenz). Verletzung ⇒ Exit 1.

- Verdrahtet als Pre-Commit-Hook `aurik-horordnung-calibration`
  (läuft bei Änderungen an den psychoakustischen Trägern).
- Neue Schwellwerte oder Modell-Änderungen an Ebene 2/4 MÜSSEN im Harness
  eine Invariante ergänzen — sonst verschiebt sich die Kalibrierung still.
- Das Harness ist die maschinelle Vorstufe der Panel-Kalibrierung (§7, Abschluss
  der echten Hörertests bleibt menschliche Prozessarbeit).

## 8b. Hörfähigkeits-SOTA — interaurale Fähigkeiten des menschlichen Gehörs

„Lückenlos aufs Gehör zugeschnitten“ ist nur ehrlich, wenn die
binauralen Fähigkeiten des Hörsystems maschinell bewertet und geschützt
werden. Kanonische Implementierung: `backend/core/dsp/interaural_cues.py`
(§HRTF/interaural, verdrahtet in `_evaluate_stereo_safety_guard` der UV3).

| Fähigkeit | Messgröße | Hör-JND (Warn-/Hard-Fail) | Modell |
|---|---|---|---|
| Zeitliche Lokalisation | ITD (Kreuzkorrelation, parabolische Sub-Sample-Interpolation, Fenster-Median) | ~30 µs / 60 µs (Ton 500 Hz–1 kHz) | Woodworth (1938)/Kuhn (1977) |
| Pegel-Lokalisation | ILD (mittelbandig, 1/3-Oktaven 315–3150 Hz) | ~1 dB / 2 dB (Mills 1960) | Kopfschatten, Duda & Martens (1998) |
| Räumliche Bündelung | IACC (Maximum der normierten Kreuzkorrelation, ±1 ms) | Δ 0.08 / 0.15 | Standard-IACC-Definition |
| Maskierungs-Freisetzung | BMLD-Proxy (Lowband-Korrelation 250 Hz–1 kHz) | ≥15 dB Freisetzung NπS0 vs. N0S0 | Levitt (1971), Durlach (1972) |
| Richtungs-Ortsgedächtnis | `apply_interaural_cues` (Kopfmodell: Woodworth-ITD + Sphären-ILD + 1/r-Distanz) | deterministische Mono→Stereo-Cue-Platzierung | First-Order-HRTF |

Regeln:

1. **Delta-Guard:** Nur eine Verschlechterung der Cues GEGENÜBER dem Input ist
ein Befund (analoge Träger tragen inhärenten L/R-Versatz).
2. **Layout-Invariante (§V7):** Alle Cue-Messungen normalisieren über
`backend.core.audio_layout` — kein hartes (N,2)/(2,N)-Annehmen; Mono-Kollaps
⇒ maximaler Befund (itd_drift=1e6 µs).
3. **Ehrlichkeits-Klausel:** Das sphärische Kopfmodell ist die deterministische
First-Order-HRTF-Näherung. Personalisierte HRIR-Datensätze (z. B. CIPIC)
sind dokumentierte, aber nicht erzwungene Erweiterung — keine Messdaten-
Behauptung ohne Messdaten.
4. Neue Träger auf Ebene 1/2 MÜSSEN ihre interauralen Invarianten im
`aurik-horordnung-calibration`-Harness ergänzen (§8a).

## 8c. Sechs Klang-Muster — Natürlichkeits-Kalibrierung (2026-11-24, normativ)

Diese Muster sind die operationale Verdichtung der Ebenen 1–4 für die
Reparatur-Arbeit. Sie ändern KEINE Ebene, KEINE Schwelle und KEIN Gate —
sie sagen, WIE die Ziele der Ebenen erreicht werden. Beleg-Basis:
Trennung 2026-11-24 (17/17 Witness-Kanäle), Belege
`docs/reports/current/2026-11-24_witness_kopf_gate_*.json` und
`docs/reports/current/2026-11-24_spreu_weizen_trennung.json`.

1. **Clean-Referenz-Kalibrierung (q ≈ 1,0).** Reparatur kalibriert auf die
   Clean-Referenz, nicht auf maximale Wirkung: Q = (schaden−restauriert) /
   (schaden−clean); q = 1,0 ist das Ziel, q > 1,0 ist Überrestauration und
   wird wie ein Defekt behandelt (DRT-10, §G13 (copilot-instructions.md)).
   Instrumente: `--lambda-nor` (bestraft nur Überschreitung), `--q-ziel 1.0`
   (Epochen-Auswahl min|q−1,0|). Belege: ts 2,0→1,0893, jitter 0,78→1,0063.
2. **Zurückhaltung durch Detektor-Präzision.** Ein Kanal feuert NUR auf
   sicherem Witness-Trigger; wo der Detektor sauber erkennt (P ≤ Schwelle),
   wird durchgereicht. Der Detektor ist der Engpass der Natürlichkeit — jede
   Verbesserung der Schaden/Clean-Diskrimination (hoAUC, p_clean) verbessert
   den Klang mehr als jede stärkere Reparatur (DRT-11, Ebene 1, tdhl-Region-4-
   Befund P=0,0015 ⇒ Pass-Through; dropouts-Witness hoAUC 1,000).
3. **Wahrnehmungs-Lehrer im Loss.** Wo objektive Metrik und wahrgenommene
   Qualität streiten, entscheidet der zertifizierte musik_mos-Teacher im
   Training mit (`--lambda-mos`), nie gegen Ebene 1. Der Gate-/§4-Weg bleibt
   unverändert — der Lehrer kalibriert, die Hör-Instanz entscheidet (DRT-8/10,
   §7). Beleg: dropouts mos_anteil 0,965→1,0 bei q 1,0027.
4. **Audibility statt Mess-Null.** Reparaturziel ist die Maskierungsschwelle:
   ein Defekt unter der Hörschwelle ist erledigt, auch wenn er messbar bleibt
   (§G13 (copilot-instructions.md), Ebene 2). Messkanäle (Sättigung, jitter,
   defekt_delta) bleiben Zeugen; Ziele werden an der Hörschwelle formuliert.
5. **Determinismus als Klang-Stabilität.** Gleicher Song, gleiche Version ⇒
   bit-identischer Klang (§G5 (copilot-instructions.md)). Verboten ist jede
   last-/speicherabhängige Pfad-Wahl, die den Klang kippt — Implementierung:
   PLM-Pin (Modelle des Song-Phasenplans werden während des Songs nicht
   evakuiert; §V8-Reset am Song-Ende). Keine Schwellenänderung (DRT-5).
6. **Daten-Authentizität.** Trainings-Daten kommen aus realen Quellen;
   synthetische Rezepte, die die physikalische Defekt-Signatur nicht
   reproduzieren, sind kein Ersatz (DRT-1/2 leak-frei, autarke
   Daten-Beschaffung). Beleg: dhc — synthetische vinyl/dropout-Rezepte liefern
   0 Scanner-Treffer; die 112 realen Regionen + clean-gewicht-Witness trugen
   den Kanal (q 0,5849→1,0732).

## 9. Verhältnis zur normativen Kette

- Kein Widerspruch zu den Mess-Definitionen in `musical_goals.instructions.md`,
  `dsp.instructions.md` oder Spec 01 — diese bleiben für die **Berechnung**
  normativ.
- Bei Konflikt zwischen einer Rollen-Regel dieser Datei und einer
  Mess-Definition gilt: Die Messung bleibt wie definiert, die
  **Entscheidungsnutzung** folgt dieser Datei. Der Konflikt ist im
  PR-Evidenzblock zu dokumentieren (AGENTS.md §4).
- Regeländerungen hier ⇒ betroffene Gates/Verifier in Skripten nachziehen
  (AGENTS.md §2, Absatz „Regeländerung ⇒ Skript nachziehen").
