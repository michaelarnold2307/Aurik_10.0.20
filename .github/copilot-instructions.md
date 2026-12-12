# Aurik 10 — Copilot Instructions & Eiserne Regeln

> Normativer Ist-Stand. Jede Code-Änderung MUSS diese Regeln einhalten.
> Bei Widerspruch zwischen Specs und Code gilt: Spec > Code > Kommentar.

---

## Zielformel — oberste Leitlinie (unmissverständlich, bindet §G1–§G14)

Aurik restauriert so, dass **jeder hörbare Defekt unter die
Maskierungsschwelle − 6 dB gedrückt wird** (§G13), dabei **Musik, Gesang und
der natürliche Klang unangetastet bleiben** (Hörordnung Ebene 1–3,
Never-worsen-Boden) — und **genau dadurch** der maximale Wohlklang entsteht,
nicht durch zusätzliche Verarbeitung.

**Prioritätsfolge (unumkehrbar):**
1. **Schadensfreiheit** — Hörordnung Ebene 1 + Never-worsen-Boden
2. **Hörbarkeits-Reduktion** — Ebene 2, §G13 (Rest ≤ Schwelle − 6 dB)
3. **Ordnungs-Konformität** — Ebene 3, lexikografische Ordnung
4. **Wohlklang-Steigerung** — Ebene 4

„Maximum" meint das Maximum **innerhalb** dieser Schranken: mehr
Bearbeitung als zur Hörbarkeits-Reduktion nötig ist, ist ein **Verstoß**,
kein Optimum. Ein unhörbarer Defekt ist erledigt — dort ist **kein**
Eingriff der maximale Wohlklang.

**Maschinen-Verdrahtungs-Vertrag der Zielformel (6 Punkte):** Die Zielformel
wird nicht nur in Prosa, sondern in jedem Annahme-Gate maschinell erzwungen
(Quelle: `scripts/perzeptive_schranke.py::pruefe_hoerbeleg`, Beleg-Schema
`aurik.hoerbeleg/1`; Bericht
`docs/reports/spec_evidence/2026-12-08_perzeptive_schranken_zielformel.md`):

1. **Zeugen, nie Entscheider:** Defekt-Energie-Metriken sind notwendig, nie
   hinreichend für eine Annahme.
2. **Perzeptiver Never-worsen:** Im Blind-Paar-Hörbefund muss Restauriert ≥
   Schaden gelten (n ≥ 6, signifikant, Richtung = Kandidat).
3. **Audibility-Trigger:** Eingriff nur bei hörbarem Defekt; Standard-Eingriff = 0.
4. **Volltitel-gepaarte Messung** (DRT-8), keine Feuer-Regionen-Stichproben.
5. **Gegenprobe** (Materialunabhängigkeit, Verfahren D-K3-151/D-K3-161): Pflichtfeld
   des Hörbelegs; fehlt sie, ist der Beleg nicht entscheidungsreif.
6. **Diskrepanz-Regel:** Widerspricht eine Metrik dem Ohr, wird die Metrik
   hörgestützt neu kalibriert — nie das Ohr (Hörordnung §7).

---

## §I  GEBOTE (Muss-Vorschriften)

Jedes GEBOT ist eine nicht verhandelbare Vorschrift. Verstöße sind Build-Fehler.

### §G1 — Kategorie I: Individuelle Song-Maximierung
**Jeder importierte Song wird individuell optimal im Sinne der Zielformel restauriert — Hörbarkeits-Reduktion bis zur Maskierungsschwelle − 6 dB, ohne Musik, Gesang oder natürlichen Klang anzutasten.**
- „Maximierung" meint das Maximum INNERHALB der Zielformel-Schranken, nie zusätzliche Bearbeitung (mehr Bearbeitung als nötig = Verstoß).
- Kein Song beeinflusst die Verarbeitung eines anderen Songs.
- Alle Stateful-Module (Circuit-Breaker, Caches, Learned Parameters) werden pro Song zurückgesetzt.
- Die Verarbeitungsintensität wird aus den spezifischen Defekten DIESES Songs abgeleitet, nicht aus globalen Statistiken.

### §G2 — Kategorie I: Vollständige Defektbehebung
**Defekte werden über den gesamten Song präzise und vollständig behoben.**
- Keine "Checkpoint"-Strategie – jeder Frame, jedes Sample wird geprüft.
- Defekterkennung läuft auf dem gesamten Signal, nicht nur an Stichproben.
- Per-Chunk-Verarbeitung mit Overlap für nahtlose Übergänge.

### §G3 — Kategorie I: Natürlicher Wohlklang
**Die bearbeitete Aufnahme klingt für das menschliche Ohr natürlich und unverfälscht.**
- Keine Verzerrungen des Gesangs (Formanten, Vibrato, Phrasierung bleiben erhalten).
- Keine "Ghost-Echos" durch Phasenverschiebungen oder harte Schnittkanten.
- Crossfades: 200 ms Hanning (Minimum) an **Segment-/Chunk-/Phasen-Nähten** (Überblendung langer Signalabschnitte), Cosine-Interpolation für Parameter. **Ereignis-lokale Reparaturen** (Klick-/Dropout-/Kanalreparatur, Lücken von wenigen ms) überblenden mit kurzen Fades (Ist: 2–15 ms, `cross_channel_repair.py`) — 200 ms würden die Reparatur über das Ereignis hinaus verschmieren und intakte Musik verändern (Ebene 1, §G13 (copilot-instructions.md) Kontrollregionen Δ ≈ 0); der Fade darf nie länger als das umgebende Kontextfenster sein.

### §G4 — CD-Rauschprofil-Pflicht
**Jeder Export (Restoration + Studio 2026) MUSS ein CD-charakteristisches Rauschprofil enthalten, unabhängig vom Quellmaterial.**
- Das Rauschprofil wird psychoakustisch maskiert: Nur dort appliziert, wo das menschliche Ohr es wahrnimmt.
- In lauten Passagen (Signal > Maskierungsschwelle) wird KEIN Rauschprofil hinzugefügt.
- In stillen Passagen, Pausen und Ausklängen wird das CD-Rauschprofil mit dem natürlichen CD-Rauschspektrum eingebracht.
- Das Rauschprofil simuliert das thermische Rauschen eines CD-Wandlers (~−96 dBFS, spektral flach bis 20 kHz).
- **Ist-Zustand (Audit 2026-12-12, D-K3-169 C6):** Die Injektion läuft im Exporter ohne Flag-Abfrage (der frühere Schalter `enable_cd_noise_profile` ohne Verbraucher wurde 2026-12-12 entfernt — §G4 kennt keinen Opt-out); rein digitale Stille (Pegel < −140 dBFS) bleibt unverändert — „Jeder Export“ gilt damit für hörbare Material-Anteile, nicht für digitales Schwarz. Eine Änderung wäre klangwirksam und läuft über das §4-Verfahren.

### §G5 — Kategorie II: Deterministische Reproduzierbarkeit
**Derselbe Input + dieselbe Aurik-Version = derselbe Output (Bit-identisch).**
- Alle Zufallsgeneratoren mit fixem Seed (pro Session, nicht global).
- Keine zeitabhängigen Entscheidungen (kein `time.time()` in Entscheidungslogik).
- Export-Dither verwendet deterministischen Seed pro Export.
- **Last-Unabhängigkeit (2026-11-25, Drift-Bisektions-Befund):**
  Phasen-Teilnahme- und Speicher-Entscheidungen dürfen im Normalpfad NICHT
  vom Live-System-Zustand abhängen (kein Live-`available`-RAM, kein
  Live-Swap) — nur Maschinen-Konstanten (total RAM) + Input. Deterministische
  RAM-Planung: `backend/core/ml_memory_budget.py::ram_deferral_projektion`
  (Beleg: `docs/reports/current/2026-11-25_d_k3_gonogo_drt12_bericht.md` §4b).
  Live-Notbremsen (z. B. available < 4.0 GB) sind als **Notfall** gekennzeichnet
  und nur im Überlebensbereich zulässig.
- **Lauf-Unabhängigkeit (2026-11-25, D-K3-112):** Wiederholte Läufe desselben
  Inputs sind voneinander unabhängig — kein Analyse-/Cache-Leak zwischen
  Läufen (content-adressierter Pre-Analyse-Cache liefert jedem Lauf eine
  private Kopie, `backend/core/pre_analysis.py`). Der zweite Lauf desselben
  Songs MUSS identisch restaurieren wie der erste.

### §G6 — Kategorie II: Psychoakustische Präzision
**Alle Signaländerungen werden gegen das menschliche Gehör validiert.**
- Frequenzgang-Änderungen >0.5 dB nur mit ERB-bandbewerteter Metrik.
- Dynamik-Änderungen >1 dB nur mit Zwicker-Lautheitsmodell (Referenz: ISO 532-1:2017; für zeitveränderliche Musik das zeitvariable Verfahren). Ein Projekt-Proxy ist kein Normkonformitätsnachweis.
- Rauschprofil-Injektion folgt einem Ruhehörschwellen-Modell (ISO 389-7 / ISO 226:2023 als Referenz für Normal-Hörende; keine individuelle Hörbarkeit, und dBFS ist ohne akustische Kalibrierung kein SPL — Absolutpegel gelten relativ zur Vollaussteuerung).
- Lautheits-/Sone-Ausgaben nennen ihre Kalibrier-Annahme (dBFS→dB-SPL-Bezug) explizit; uneinheitliche Annahmen (z. B. 90 vs. 100 dB) in einem Bericht sind unzulässig.

### §G7 — Kategorie III: Chirurgische Defektbehandlung
**Jeder Defekt wird mit dem exakt richtigen Werkzeug in der exakt richtigen Intensität behandelt.**
- 65 DefectTypes mit individuellem Phase-Mapping.
- Material-Sensitivity pro Defekttyp.
- Kein "One-Size-Fits-All" — die Stärke wird pro Defektinstanz kalibriert.

### §G8 — Kategorie III: Transparenz
**Jede Entscheidung ist nachvollziehbar.**
- Alle ML→DSP-Fallbacks werden mit `logger.warning()` protokolliert.
- Jede Parameteränderung wird im Audit-Log vermerkt.
- Export-Metadaten enthalten Aurik-Version + Verarbeitungskette.

### §G9 — Projektweite Konsistenz
**Alle Maßnahmen müssen im gesamten Projekt konsistent sein.**
- Änderungen an Shared Contracts (Bridge-API, Enums) → alle Consumer aktualisieren.
- Spec-Referenzen (§G1, §V1 etc.) sind in Code-Kommentaren zu verwenden.
- Keine Ad-hoc-Parameter — alle Konstanten über Config oder Enum.
- **Canonical Contract Drift Gate**: GUI, CLI, REST und Batch MÜSSEN denselben
  Pfad durchlaufen (Import → Pre-Analysis → `AurikDenker.denke()` → Bridge-/
  Exporter-Export) und dieselben Bridge-Resolver (z. B. `normalize_user_mode()`)
  verwenden. Kein Parallelpfad darf eigene Mode-/Alias-Mappings definieren, die
  vom kanonischen Bridge-Vertrag abweichen (vgl. `tests/normative/test_canonical_contract_drift_gate.py`).

### §G10 — Kategorie I: Defekt-Freiheit unter der Hörbarkeitsschwelle (universell)
**Jeder Import-Song wird so restauriert, dass sämtliche Restdefekte unter der
individuellen Hörbarkeitsschwelle des menschlichen Gehörs liegen.**
- Das Abnahmekriterium ist die **Audibility**, NICHT der Mess-Null: Ein Defekt gilt als
  behoben, wenn seine Restenergie in JEDER Zeit-Frequenz-Zelle unter der ERB-/Bark-
  Maskierungsschwelle liegt (Ruhehörschwelle als Referenz, ISO 389-7/ISO 226:2023, + simultane/zeitliche Maskierung
  nach Moore & Glasberg; Hörordnung Ebene 2).
- Das gilt für **ALLE 65 DefectTypes über den GESAMTEN Song**: kein Typ darf ohne
  Messung als „unhörbar“ gelten — fehlende Messgrößen sind „unbewiesen“, nicht „bestanden“.
- Export-Metadaten MÜSSEN den per-Defekttyp-Audibility-Report tragen
  (`defect_residual_audibility`, Zielwert ≤ 0 dB je Typ = kein Defekt über Schwelle).
- Physikalisch unwiderrufliche Reste (z. B. zerstörtes Air-Band analoger Träger) werden
  als „physikalisch irreduzibel“ klassifiziert und begründet (§G8) — nie still.
- Kanonische Instanz: `backend/core/dsp/audibility_targets.py` (§G9 — eine Messung,
  eine Quelle).
- **VERBOTEN:** Eine Reparatur als abgeschlossen zu melden, deren Restdefekt über der
  Schwelle liegt, während der Messwert „Null“ suggeriert wird. **VERBOTEN:** Reports/
  Scorings, die Defekte UNTERHALB der Schwelle als offene Punkte zählen (§V7 — erzeugt
  Workaround-Reparaturen gegen Unhörbares).

### §G11 — Kategorie I: Weltklasse-Wohlklang-Abnahme (Hörerlebnis-Pflicht)
**Jeder Export belegt für das menschliche Gehör Weltklasse — und hält die
lexikografische Wohlklang-Ordnung (Hörordnung Ebene 3) kompromisslos ein.**
- Pflicht-Nachweise je Export: Hörerlebnis ≥ 90/100 (Panel-Simulation des
  Export-Narrativs — **Zeuge**, nicht gegen echte Panels kalibriert,
  `vorbelegung_hoerpanel_offen`, D-K3-169; entscheidet nie allein, Hörordnung §1/§7),
  timbral-Treue ≥ 0,98 (HPI-Komponente), Einladungs-Gate bestanden
  (Hörordnung Ebene 4), KEINE Violation höherrangiger Ziele (authentizitaet,
  emotionalitaet, natuerlichkeit).
- Der Abstand zur Weltspitze ist ein Zielpool-Nachweis (kalibrierte Referenzkette,
  MUSHRA-Proxy — Metriken sind Zeugen, Hörordnung §7), keine Selbsteinschätzung.
- Verfehlte Weltklasse ⇒ bestmöglicher sicherer Export mit Status + Hör-Instanz-
  Begründung (§0c); Erfolgsmeldungen ohne diese Nachweise sind unzulässig.

### §G12 — Kategorie I: Universeller Import-Vertrag
**§G10 und §G11 gelten für beliebige Importsongs ohne Vorbedingungen.**
- Jedes Material (Vinyl/Shellac/Band/Kassette/MP3/Digital/…), jede Kette, jedes Genre,
  jede Sprache, jede Ära, Mono+Stereo, beliebige Abtastrate und Länge — kein manueller
  Eingriff und kein Sonderpfad ist Voraussetzung.
- Verfahren sind generisch: material-spezifische Kalibrierungen werden aus dem Song
  selbst abgeleitet (§G1) und dokumentiert (§G8).
- Chunked- und Voll-Pfad liefern das identische Ergebnis (§G5; §G9 Canonical Contract
  Drift Gate). Chunk-Grenzen dürfen keine hörbaren Spuren hinterlassen (Hörordnung
  Ebene 1).

### §G13 — Kategorie I: Hörbarkeits-Dominanz (Verbesserungs-Pflicht über alle Defektklassen)
**Restaurierung heißt: jeder hörbare Defekt wird unter die Maskierungsschwelle gedrückt — „nur nicht schlechter" verfehlt den Auftrag.**
- Never-worsen ist der **Boden**, nicht das Ziel: Eine Restaurierung, die hörbare
  Defekte lediglich unverändert lässt, ist unvollständig. Für JEDE der 65
  DefectTypes gilt die Verbesserungs-Pflicht (§G10-Ziel + §G191-Methode).
- Ziel je Defektklasse (messbar, deterministisch):
  (a) Rest ≤ Maskierungsschwelle − **6 dB Marge** (`objective_met`, Hörordnung Ebene 2);
  (b) Reparaturquote **Q ≥ 0,5** (defekt_delta: mindestens die Hälfte des
  Schaden→Clean-Deltas zurückgewonnen, `REPARATURQUOTE_ZIEL`);
  (c) Kontrollregionen Δ ≈ 0 (kein Eingriff in unversehrte Musik);
  (d) Musik-Schutz: Frage B „kein hörbares Musikmaterial entfernt" (NIE OK) +
  Hör-Invarianten (Ebene 1) dominieren jede Verbesserung.
- **Konsistente Erreichbarkeit (kanonisches Messprotokoll je DefectType):**
  Seed 42 (§G5), ≥ 6 degradierte Paare, pegel-gematcht (Body-Perzentil p25,
  §G191), JND 0,05 (eine Wahrheit `wohlklang_zeuge.JND_TOLERANZ`), Aggregat je
  DefectType, richtungszertifizierte Metriken (musik_mos/defektlast).
- **Coverage-Pflicht:** Jede DefectType MUSS Harness-Fall + Phase-Mapping +
  Audibility-Nachprüfung tragen (Gate `scripts/defect_coverage_check.py`,
  fail-closed). Ohne Messung ist eine Klasse „offen/unbewiesen" — nie
  „bestanden" (§V6). Physikalisch irreduzible Reste werden als „physikalisch
  irreduzibel" klassifiziert und begründet (§G10/§G8), nie still.

### [RELEASE_MUST] Hoerbarkeits-Dominanz ueber alle 65 Defektklassen (§G13)
**Hoerbarkeits-Dominanz: Jede der 65 Defektklassen ist auf das Ziel „Rest unter
Maskierungsschwelle − 6 dB Marge" verpflichtet, mit Reparaturquote Q ≥ 0,5
(defekt_delta), Kontrollregionen Δ ≈ 0 und Musik-Schutz (Frage B + Ebene 1).**
- Der Nachweis ist je Defektklasse über das kanonische Messprotokoll zu führen
  (Seed 42, ≥ 6 Paare, p25-Pegelmatching, JND 0,05); fehlender Beleg = offen.
- Stärke-/Schwellen-Änderungen aus Q-Befunden laufen ausschließlich über das
  §4-Verfahren (`flag_freigabe.py`) — never-worsen bleibt die harte Leitplanke.

### §G14 — Kategorie I: Wohlklang-Maximierungs-Pflicht (alle Module, jede Programmier-KI)
**Jede Programmier-KI holt bei jeder Änderung das Maximum des Wohlklangs für
das menschliche Gehör aus ALLEN Modulen von Aurik heraus — der angefragte
Eingriff ist das Minimum, nicht das Ziel.**
- **Wohlklang-Verlust negieren:** Erkannter Wohlklang-Verlust wird nicht
  akzeptiert — insbesondere der §P1-1-Voll-Rollback (blend_factor 0.0 =
  Eingang = Ausgang, Muster-Befund 2026-11-25: 1.797 Verstöße / 24
  Voll-Rollbacks in einem Beleg-Log). Er wird behoben (konstruktive
  Ordnungs-Konformität, Hörordnung §5a), bis die Verletzungs-/Rollback-Zähler
  gegen 0 gehen (maschinelles Erfolgskriterium,
  `scripts/wohlklang_ordnungs_sweep.py`).
- **Reserven heben:** Jede berührte Stelle wird auf ungenutzte
  Wohlklang-Reserven geprüft (Ordnungs-Verstöße, maskierte Defekte, verwaiste
  Verstärkungs-Pfade, metrik-blinde Klassen D-K3-95/97) — Befund
  dokumentieren, Muster melden, schließen.
- **Alle Module:** Die Pflicht gilt für den gesamten Signalpfad (DSP, ML,
  Phasen, Denker, Export) — nicht nur für den angefragten Defekt. Widerspricht
  ein Modul dem Maximum, wird es im SOTA-Defizit-Register als Defizit geführt
  (D-K3-109-Klasse) und der Fix geplant.
- **Audit-Pflicht (einzeln UND in Kombination):** Alle DSP-/ML-Module werden
  einzeln auf ihren Wohlklang-Beitrag geprüft (per-Phasen-Goal-Deltas,
  `scripts/wohlklang_modul_audit.py`) und in Kombination miteinander — die
  Gesamt-Kettenmessung (WohlklangOrdnungGate, `scripts/wohlklang_ordnungs_sweep.py`)
  ist der Kombinations-Nachweis der obersten Ebene; die Ablations-Ebene
  (Einzel-Phase weg = marginaler Beitrag) ist als D-K3-110 geführt. Fehlender
  Nachweis = offen, nie „bestanden“ (§V6).
- **Kein Schaden:** Das Maximum gilt unter den harten Leitplanken (§G5
  Deterministische Reproduzierbarkeit, §G10/§G13 Never-worsen-Boden,
  Hörordnung Ebene 1–3, §4-Verfahren für Flag-Flips).

### §G15 — Kategorie II: System-Kohärenz-Pflicht bei jeder Fehlerbehebung
**Jede Fehlerbehebung stellt das harmonische Zusammenspiel ALLER Module im
Sinne der Zielformel her — das Ziel ist ein korrektes Gesamtsystem aus
korrekten Modulen, nie einzelne korrekte Module.**
- **Wurzel vor Symptom (§V7):** Behoben wird die Ursache im Zusammenspiel —
  nie wird ein Modul isoliert zurechtgebogen.
- **Zielformel-Präzision:** Der Fix dient nachweislich einer
  Zielformel-Priorität und verletzt keine höhere (Prioritätsfolge unumkehrbar).
- **Reibungs-Check (Zahnrad-Audit):** Jeder Fix wird gegen das
  Reibungs-Inventar geprüft (`docs/reports/current/2026-11-25_zahnrad_audit.md`)
  und darf keine neue Friktion erzeugen (Rollback-Zähler, Stabilität B1≡B2,
  Kanal-Deltas ≥ 0 oder begründet deaktiviert, Last-Unabhängigkeit §G5,
  Lauf-Unabhängigkeit §G5). Der durchgeführte Reibungs-Check wird im
  Commit dokumentiert (welche Kriterien geprüft, mit welchem Beleg).
- **System-Abnahme vor Modul-Abnahme:** Modul-Tests sind notwendig, aber
  nicht hinreichend — ein Fix gilt erst als erledigt, wenn die System-Kriterien
  am Gesamtpfad belegt sind (Verletzungs-/Rollback-Zähler, Stabilität,
  Never-worsen).
- **Ehrlichkeit (§V6/§G8):** Ein am System-Kriterium gescheiterter Fix bleibt
  im SOTA-Defizit-Register als offen geführt — er wird nicht durch
  Modul-Test-Erfolge kaschiert.

---

## §II VERBOTE (Muss-Nicht-Vorschriften)

Jedes VERBOT definiert eine unzulässige Handlung. Verstöße sind Build-Fehler.

### §V1 — Vocal-Distortion-Verbot
**VERBOTEN: Jegliche Verzerrung des Gesangs.**
- Keine Formanten-Verschiebung >5%.
- Keine Vibrato-Unterdrückung oder -Modifikation.
- Keine hörbare Änderung der Stimmcharakteristik.
- Phase 42 (Vocal Enhancement) arbeitet ausschließlich additiv (keine subtraktiven Eingriffe in existierende Frequenzanteile).

### §V2 — Ghost-Echo-Verbot
**VERBOTEN: Künstliche Echos oder Nachhall-Fahnen.**
- Keine harten Schnittkanten ohne Crossfade (Minimum an Segment-/Chunk-/Phasen-Nähten: 200 ms Hanning; ereignis-lokale Reparaturen: kurze Fades gemäß §G3 (copilot-instructions.md), nie ohne Fade).
- STCG (Stereo Temporal Coherence Guard) verhindert L/R-Phasenverschiebungen.
- Feedback-Chain Phasen laufen mit identischem Crossfade wie Haupt-Pipeline.

### §V3 — Rauschprofil-Full-Song-Verbot
**VERBOTEN: Das CD-Rauschprofil über den kompletten Song zu legen.**
- Das Rauschprofil wird psychoakustisch maskiert appliziert (§G4).
- In hörbaren Passagen (Musik, Gesang) wird das Rauschprofil NICHT hinzugefügt.
- Nur in Lücken, Pausen, Ausklängen und unterhalb der Maskierungsschwelle.
- Verstoß führt zu hörbarem "Rauschteppich" über dem gesamten Signal — das ist unzulässig.

### §V4 — Bridge-Bypass-Verbot
**VERBOTEN: Direkter Import von `backend/core/` aus UI-/Frontend-Code.**
- Aurik10, CLI, GUI: nur über `backend/api/bridge.py`.
- Denker-Schicht (`denker/`) ist von diesem Verbot ausgenommen.

### §V5 — Truncation-ohne-Dither-Verbot
**VERBOTEN: Integer-Quantisierung ohne Dithering.**
- Bei bit_depth < 32 MUSS noise-geformter TPDF-Dither (primär, Kern `powr_dither.py`: TPDF in der Fehlerrückführung, §III.8) oder flaches TPDF (Fallback) angewandt werden.
- Kein einfaches `astype(np.int16)` ohne vorheriges Dither.

### §V6 — Silent-Failure-Verbot
**VERBOTEN: ML→DSP-Fallbacks ohne `logger.warning()`.**
- Jeder Fallback MUSS mit Begründung protokolliert werden.
- Kein stilles Degradieren der Qualität.

**§V6-Pegel-Klassen (D-K3-139, Norm-Vorschlag N5):**
- `logger.warning()`: ML→DSP-Fallback, Modell-Load-Fehler, Ersatzpfad-aktivierung — jeder Qualitätsabfall.
- `logger.info()`: Verfügbarkeits-Meldung eines Kerns (einmalig je Prozess), erfolgreicher Fallback-Wechsel.
- `logger.debug()`: Detail-Informationen ohne Qualitätsrelevanz.
- Verfügbarkeits-Meldungen der fünf Torch-ROCm-Kerne (`fcpe_torch_rocm`, `banquet_torch_rocm`, `bsr317_torch_rocm`, `whisper_torch_rocm`, `muq_mulan_torch_rocm`) MÜSSEN `logger.info()` mit Hardware-Kontext sein.

### §V7 — Workaround-Verbot
**VERBOTEN: Symptombehandlung statt Ursachenbehebung.**
- Keine phasen-individuellen Schwellwerte als Workaround.
- Alle Stärke-Entscheidungen fließen zentral über `global_scalar`.

### §V8 — Song-Cross-Contamination-Verbot
**VERBOTEN: Zustand eines Songs beeinflusst die Verarbeitung eines anderen.**
- Alle global/module-level Zustände MÜSSEN pro Song zurückgesetzt werden.
- Circuit-Breaker, Caches, Lernparameter: Reset bei neuem Song (§G1).

### §V9 — Rauschprofil-Quellmaterial-Kopie-Verbot
**VERBOTEN: Das Rauschprofil aus dem Quellmaterial zu extrahieren und wieder einzufügen.**
- Das CD-Rauschprofil MUSS generiert werden, nicht kopiert.
- Das Quellrauschen (z.B. Bandrauschen, Vinyl-Knistern) ist ein DEFEKT und wird entfernt.
- Nach der Defektentfernung wird das saubere CD-Rauschprofil frisch generiert und psychoakustisch maskiert appliziert.

---

## §III DSP-Spezialregeln

1. **Soft-Knee-Gate**: `apply_musical_gain_envelope()` mit Sigmoid-Soft-Knee (6 dB), 200 ms Hanning-Crossfade (Gain-Hüllkurve über Abschnitte). KEIN Hard-Clamp.
2. **PIM-first**: Vor jedem Phasen-Loop PIM-Intensitäts-Map berechnen und in `restoration_context` speichern.
3. **RLP-last**: Nach jedem Phasen-Loop RLP ausführen. Korrekturen nur bei objektiver Verbesserung übernehmen.
4. **Glue Stage**: Läuft in ALLEN Modi als vorletzte Phase.
5. **65 DefectTypes**: Keine willkürlichen neuen DefectTypes ohne Phase-Mapping und Material-Sensitivity.
6. **NaN/Inf-Schutz**: Jede Phase MUSS `np.nan_to_num()` oder `np.isfinite()` auf Ausgabe-Audio anwenden (§0a).
7. **Logger-Pflicht**: Jede Python-Datei mit `logger` MUSS `import logging` und `logger = logging.getLogger(__name__)` definieren.
8. **Noise-geformter TPDF-Dither (Kernname `powr_dither.py`)**: Primäres Dithering-Verfahren: TPDF (±1 LSB) **innerhalb** einer Fehlerrückführungs-Schleife mit minimalphasigem NTF-FIR 8. Ordnung (LPC auf der Ruhehörschwellen-Empfindlichkeit, Terhardt-Näherung, Dynamikumfang 30 dB; je Abtastrate aus `noise_shaping_taps`). Der Gesamtfehler ist durch den Dither in der Schleife signalunabhängig (Lipshitz/Wannamaker/Vanderkooy, JAES 1992; Wannamaker et al., IEEE TSP 2000). Quantisiert wird auf das Raster k/2^(bit−1) (×32768 bei 16 bit, ×8388608 bei 24 bit, Wertebereich [−2^(bit−1), 2^(bit−1)−1]) — das ist die Skalierung, auf der libsndfile float→PCM per `floor(x·2^(bit−1))` abbildet (gemessen, 1.2.2); ein Raster ×(2^(bit−1)−1) verschöbe negative Werte um 1 LSB (vorzeichenabhängiger Fehler = Klirr). Round-Trip `sf.write`→`sf.read` ist verlustfrei (Test). 24 bit liefert float64. „POW-r“ ist ein proprietärer Markenname und **nicht** implementiert — er bleibt nur Dateiname.
   **Ist-Zustand (D-K3-171, am Code gemessen, 48 kHz, 16 bit):** Rauschdichte 2–5 kHz −16,9 dB gegenüber TPDF (Band-Tabelle `compute_noise_floor_reduction`: 20–200 Hz −10,0 dB, 200–2000 Hz −11,3 dB, 5–10 kHz −8,9 dB, 10–20 kHz **+9,4 dB**, absolut unter ca. −100 dBFS); Klirr bei −70 dBFS −64,3 dB (TPDF −54,6 dB), bei −90 dBFS −44,3 dB (TPDF −36,0 dB); Gesamt-Fehler 1,18 LSB RMS (TPDF 0,50 LSB); ATH-gewichtet −13 dB gegenüber TPDF (16 und 24 bit). Durchsetzung: `scripts/dither_abnahme_messung.py --fail-on` (Gain ≥ 0,9, ATH-gewichtet ≥ 6 dB unter TPDF; Exit 3) und `tests/unit/test_powr_dither_noise_shaping.py`. Die Absolut-Aussage gilt relativ zur Vollaussteuerung; eine Hörstudie zum geformten Spektrum steht aus (`vorbelegung_hoerpanel_offen`).
9. **ML-GPU-Numerik-Parität (2026-09-18)**: Ein ONNX-EP außer CPU (ROCm/MIGraphX/CUDA)
   darf nur aktiv sein, wenn die Parität gegen die ONNX-CPU-Referenz mit
   strukturierten Feeds nachgewiesen ist (rel ≤ 1e-3; scripts/onnx_gpu_compat_scan.py
   mit normal/sane/const05, sonst täuscht weißes Rauschen OK vor — Befund basicpitch).
   Bekannte numerisch defekte ORT-ROCm-Kernels (bs_roformer-Softmax, BANQUET-LSTM,
   FCPE/Whisper/MuQ-MuLan-Attention, basicpitch-Conv; rel 0,19–0,98) sind durch
   paritätsverifizierte, GPU-deterministische Torch-ROCm-Kerne ersetzt
   (backend/core/dsp/*_torch_rocm.py, §SOTA-ML-V5–V9); deren ONNX-Sessions bleiben
   reiner Qualitäts-Fallback auf CPU (§V6).
10. **Gesangs-Gate (2026-09-18)**: Gesangsgeführte Bearbeitung (Phonem-DSP) nur
   auf bestätigtem Gesang — `vocal_presence` (p(no_speech), Token-Konfidenz,
   physiologische Wortdichte ≤ 12 W/s) < 0.15 → Signal bleibt bit-identisch;
   Wörter mit confidence < 0.30 werden übersprungen; unsichere Präsenz
   skaliert die Stärke linear. Schutz gegen Sprachmodell-Halluzinationen
   auf Instrumental-Passagen (Never-worsen, Hörordnung §1).
   **§v10.303.52:** Die Phonem-Detektions-Schwellen sind sprachadaptiv
   (Sibilanten-/Plosiv-Inventar; de permissiver, es/it/pt konservativer,
   unbekannte Sprachen = Defaults).
11. **Domänen-Konsistenz Musik/Gesang (Rev. v10.3.11)**: Auf **Sprache**
   trainierte Modelle (SGMSE+ aus WSJ0/CHiME3, Whisper, UTMOSv2/BVCC,
   resemblyzer/LibriSpeech) dürfen auf Musik/Gesang nur dann als **Signalpfad**
   laufen, wenn derselbe Core ein Musik-Fine-Tune besitzt und die Verbesserung
   per A/B belegt ist. Ohne Musik-Fine-Tune ist der Sprach-Core als Signalpfad
   VERBOTEN (§V7) — es greifen musik-trainierte Kerne oder DSP.
   - SGMSE+: `use_sgmse_musik` (`backend/core/music_model_flags.py`) schaltet
     ALLE Signalpfade — `phase_03_denoise._sgmse_eligible`, `HybridDereverb`
     (`_init_dccrn`), `phase_49_advanced_dereverb`, `sota_vocal_model_router`,
     RepairPlanner (`coordinated_repair.py`). Pfadwahl über
     `resolve_model_path("sgmse")` → `sgmse_musik_core.onnx`; der
     sprachtrainierte `sgmse_plus_core.onnx` bleibt ausschließlich in
     `LEGACY_MODEL_PATHS` (nie Default).
   - Jeder gesperrte/umgeleitete Pfad MUSS mit `logger.warning()` oder
     `logger.info()` samt Begründung protokolliert werden (§V6).
   - Metrische oder transkriptive Nebenrollen (UTMOS als Zeuge, Whisper für
     Wortgrenzen, resemblyzer für Sprecher-Ähnlichkeit) sind zulässig, solange
     sie das Ausgangssignal selbst nicht verändern.
12. **Stem-Rekombinations-Vertrag (Rev. v10.3.11)**: Musik und Gesang werden
   getrennt restauriert und an **genau einem** Punkt wieder vereint
   (`StemLevelRestorer` → `recombine_stems_with_gates()`,
   `backend/core/dsp/stem_recombination_gates.py`, §SLR-1f). Ein zweiter
   Zusammenführungspunkt ist VERBOTEN (§V2 Geister-Echos).
   - Pflicht-Gates vor der Summe, in der Reihenfolge **C2 → C1 → C3**:
     **C2** sample-exaktes Zeit-Alignment (W2, Kammfilter-Präkursor),
     **C1** perzeptuelles Residuum unter der Bark-Maskierungsschwelle (W1),
     **C3** Stereo-Kohärenz am Nahtpunkt gegen die Hör-JNDs (W3; ITD/ILD/IACC).
   - Gate-Ergebnisse MÜSSEN als Zeugen in
     `StemContext.witness_reports["recombination"]` erscheinen (Berichtspflicht,
     §G8).
   - Offene Pflicht-Witnesses (nicht implementiert = nachzuweisen, nicht
     anzunehmen): — seit Rev. v10.3.11 **implementiert** (report-only in
     `RecombinationGateResult.build_witness()`): **C4**
     `double_processed_bands` (Bark-Bänder mit Veränderung in BEIDEN Stems),
     **C5** `level_step_db` (max. Pegel-Sprung Mix→Remix über 20-ms-Frames),
     **W4** `ripple_depth_db` (Kammfilter-Ripple-Tiefe), **W5** `leakage_corr`
     (Stem-Leakage/Geister-Anteile), **W6** `lag_step_us` (max. Laufzeit-Sprung
     zwischen Nachbarfenstern).
   - **W6 und C5** sind ehrlich als *Zeit-Kontinuität* gemessen: Die
     Rekombination ist eine sample-genaue Summe ohne Segment-Naht (kein
     Concat/Crossfade) — eine „Naht"-Größe im engeren Sinn existiert nicht und
     wird nicht vorgetäuscht (`continuity_note` im Zeugenbericht).
   - Die Witnesses sind **report-only**: Sie belegen Eigenschaften, sie
     verändern kein Signal. Harte Konsequenzen aus ihnen erfordern eine eigene
     Kalibrierung (Muster F14) — bis dahin ohne automatische Wirkung.
13. **ML-Domänen-Registry (2026-10-06)**: Die Trainings-Domäne jedes Modells in
   `models/` ist in **`.github/ML_MODEL_DOMAIN_REGISTRY.md`** kanonisch belegt
   (aus Trainings-Skripten, Modell-Karten, Export-Skripten, SHA-Vergleichen).
   **Der häufigste KI-Fehlschluss ist VERBOTEN:** „ein Großteil der lokal
   verfügbaren ML-Modelle sind Sprachmodelle" — belegt sind **37 von 61**
   Verzeichnissen **musik-trainiert** gegen **11 sprach-trainiert**. Aurik ist
   ein Musik-Restaurierungssystem; der Signalpfad-Kern (Separation, Pitch,
   Gesang, Inpainting, Deklipper) ist Musik.
   - **Kein Domänen-Urteil aus Namen** (Upstream-Namen sind irreführend:
     `miipher_dit` = auf MUSDB18-HQ-Vocals trainiert, `ear_vae` = offizielles
     Musik-Rekonstruktionsmodell, `deepfilternet_v3_ii/finetuned/` und
     `sgmse_plus/finetuned/` = Musik-Finetunes, `bigvgan` = Musik-Finetune F3).
   - **Evidenzpflicht:** Domäne nur mit Trainings-Skript-Korpus, Modell-Karte,
     SHA-Identität oder widerspruchsfreiem Plugin-Header; sonst gilt sie als
     **unbekannt**, nie als „Sprache".
   - **Zeugen ≠ Signalpfad:** Whisper/UTMOS/Silero/Resemblyzer sind Metriken,
     VAD und Embeddings und dürfen das Ausgangssignal nicht verändern.
   - **Sprach-Vocoder/SR als Musik-Pfad** (HiFi-GAN, Vocos, NVSR, AERO) ist ein
     Risiko und nur nach §V6 (Warnung + Grund) als Fallback zulässig.
   - **Aurik-Kriterium: Sprache muss Gesang sein.** Maßstab für Stimme ist die
     **Singstimme (Gesang)**, nicht Sprache — Sprach-Korpora ohne Gesang
     (Podcasts, VCTK, Expresso, LibriTTS …) belegen keine Gesangs-Tauglichkeit;
     ein sprach-trainierter Stimm-Pfad braucht einen belegten
     Gesangs-/Musik-Finetune + A/B (§III.11).
   - `nara_wpe` ist **unüberwacht** (kein Trainingskorpus) → domain-neutral.
   - Pflege: `python scripts/model_inventory.py --domains`;
     Registry im selben Commit aktualisieren (§G9).
14. **Process-Spawning / Fork-Safety (2026-11-17)**: Im Produktionspfad
    (`backend/`, `core/`, `plugins/`, `denker/`, `Aurik10/`) MUSS
    Prozess-Spawning über einen expliziten
    `multiprocessing.get_context("spawn")` erfolgen
    (Context-`.Process`/`.Pool`, `ProcessPoolExecutor(mp_context=…)`).
    Der Linux-Default **`fork`** — `mp.Process(…)`, `multiprocessing.Pool`,
    `Pool(processes=…)`, `ProcessPoolExecutor` ohne `mp_context`,
    `os.fork()`, `get_context("fork")` — ist im Produktionspfad **VERBOTEN**,
    sobald der Prozess multithreaded sein kann oder ML-Runtimes
    (torch/ORT/OpenBLAS) geladen hat: `fork()` eines multithreaded Prozesses
    vererbt verklemmte Locks an das Kind (v7-Deadlock-Befund 2026-11-17:
    Vater `do_wait`, Kind `futex_do_wait` mit 8+ Threads, CPU 0 %).
    E2E-Klärung 2026-11-17: `Aurik10/ipc/pipeline_process.py` (`mp.Process`)
    ist eine **tote GUI-Scaffolding-Klasse** (die reale GUI fährt `denke()` im
    QThread, in-process) — die live wirksamen Fork-Quellen waren sklearn/loky
    (`n_jobs=-1` ⇒ `n_jobs=1`, siehe unten) und Batch-`ProcessPoolExecutor`
    (⇒ `spawn`); die Klasse wurde dennoch auf `spawn` gehärtet und dabei
    repariert (D-K3-108: zwei getrennte Pipes, Bridge-Import über
    `backend/api/bridge.py`, Worker-E2E `completed`).
    - Ausnahme: `fork()` nachweislich **vor** jedem Thread-/ML-Import
      (single-threaded am Fork-Zeitpunkt), mit Begründung im Code-Kommentar.
    - sklearn/joblib: `n_jobs=-1` startet den loky-**Prozess**-Pool (fork);
      im Produktionspfad ist `n_jobs=-1` nur mit explizitem
      Threading-Backend (`joblib.parallel_backend("threading")`) zulässig,
      sonst `n_jobs=1` (so in `ml_era_detector.py`/`ml_medium_detector.py`).
    - Enforcement: `scripts/compliance_check.py` R19 (fail-closed,
      Pre-Commit `aurik-compliance`).
15. **Inter-Kanal-Imbalance-Reparatur / Stereo-Balance (2026-11-18)**: Eine
    Inter-Kanal-Pegel-Imbalance |20·log10(RMS_L/RMS_R)| ≥ JND **0,5 dB** ist ein
    reparierbarer Defekt (DefectType `stereo_imbalance` → `phase_15_stereo_balance`,
    GENTLE). Die Korrektur MUSS **richtungskorrekt** sein — Befund 2026-11-18
    (Stereo-Sinn-Beweis): vertauschte Gains im else-Zweig von
    `_apply_smooth_correction` verstärkten die Imbalance (−4,09 → −7,67 dB) statt
    sie zu beheben; Fix + dauerhafter Richtungs-Pin
    `tests/unit/test_phase_15_stereo_balance_direction.py` (links- UND
    rechts-lauter). Vorgaben: Soft-Knee/zeitgeglättet (§III.1), unterhalb der
    materialabhängigen Band-Schwelle keine Korrektur, kein Überschießen über die
    Balance-Mitte, Kanäle nie auf einen Kanal kollabieren (Stereo-Layout-Invariante
    channels-first (C, N)). **Nachweis:** Stereo-Sinn-Beweis (`stereo_imbalance`-Rezept,
    `balance_besser`-Kriterium, JND 0,5 dB) + Never-worsen — die
    Paritäts-Register-Zeile „Stereo-Imaging/Azimuth“ wird nur mit diesem Beleg bewegt.

## [RELEASE_MUST] Referenz-Disziplin der Ziel-Messung (WO-Delta-Basis) — saubere Referenz oder referenzfrei, nie der Schaden

Jede Ordnungs-/Qualitäts-Delta-Messung (Wohlklang-Ordnungs-Audit §P1-1,
D3-Grenzprüfungen, Enforcer-Proben) MUSS Eingang und Ausgang mit
**identischer Mess-Konfiguration** messen (Referenz, Material-Kontext,
Zusatz-Zeugen). Der **degradierte Eingang ist als Qualitäts-Referenz
unzulässig**: Referenz-basierte Authentizitäts-/Timbre-Metriken vergleichen
dann gegen den SCHADEN — jede Reparatur, die vom Schaden wegbewegt, senkt
die Ziele **per Konstruktion** (Befund 29.11.: Enforcer verwirft auf dieser
Phantom-Delta-Basis körper-tragende Stufen, Ausgang kollabiert rms
0,17→0,065; Literatur: Torcoli/Kastner/Herre TASLP 2021 arXiv:2110.11438,
NORESQA arXiv:2109.08125, NOMAD arXiv:2309.16284). Saubere Referenz oder
referenzfrei (`reference=None`). **Die Ebenen, Schwellen und die
Prioritätsfolge bleiben unverändert** — die Regel korrigiert nur die
Mess-BASIS, nicht die Ordnung. Pin:
tests/unit/test_wo_delta_basis_gleichmessung.py

---

## §IV Export-Pipeline-Reihenfolge

```
1. _export_guard()          — NaN/Inf-Bereinigung + True-Peak-Schutz
2. _export_nuance_guard()   — Subtile perzeptuelle Politur (non-destructive)
3. cd_noise_profile_inject() — CD-Rauschprofil psychoakustisch maskiert (§G4, §V3, §V9)
4. apply_dither()           — noise-geformter TPDF-Dither / TPDF (§V5)
5. Atomic write             — .tmp → os.replace
6. Metadata transfer        — Aurik Provenance + Carrier-Chain
```

---

## §V Modellierung des CD-Rauschprofils

Das CD-Rauschprofil simuliert das thermische Rauschen eines 16-bit CD-Wandlers:

- **Spektrum:** Flach von 20 Hz bis 20 kHz (weißes Rauschen)
- **Pegel:** −96 dBFS (16-bit theoretischer Noise Floor) mit Dither-Shaping Anhebung auf ~−90 dBFS oberhalb 10 kHz
- **Charakteristik:** Additives, unkorreliertes Rauschen pro Kanal
- **Psychoakustische Maske:** ERB-bandweise Berechnung der Maskierungsschwelle (Ruhehörschwelle nach ISO 389-7/ISO 226:2023 als Referenz, Maskierung nach Moore & Glasberg). Nur Zeit-Frequenz-Zellen unterhalb der Schwelle erhalten Rauschen.
- **Einblendung:** 500 ms Cosine-Fade-In/Out an Übergängen zwischen maskierten und unmaskierten Regionen.

---

## §VI Referenzen

- Spezifikationen: `.github/specs/`
- Instruktionen: `.github/instructions/`
- GEBOTE/VERBOTE: dieses Dokument (§I, §II)
- DSP-Spezialregeln: §III
- Export-Pipeline: §IV
- CD-Rauschprofil: §V
- **Startup & Kommunikation: §VI — §v10.305 Startup-Integrations-Vertrag**

### §VI — Startup-Integrations-Vertrag (§v10.305)

1. **GPU-Detection im Hauptthread**: `get_ml_device_manager()` VOR `ModernMainWindow` aufrufen. Kein `torch.zeros("cuda")`.
2. **Warmup ohne GPU**: `warmup_models_background()` darf `get_ml_device_manager()` NICHT aufrufen.
3. **Unified Progress**: `_sync_unified_progress()` ist die EINZIGE Quelle für beide Fortschrittsbalken.
4. **Kontextbewusste Kommunikation**: Jeder Song bekommt individuelle Statusmeldungen via `_build_context_status()`.
5. **i18n-Pflicht**: Jeder benutzersichtbare String MUSS `t()` verwenden.
6. **Cache-Safety**: `python3 -B` in allen Launch-Skripten.
7. **Lock-Disziplin**: Kein `import` während `with lock:`.
8. **Event-Garantie**: `threading.Event.set()` in `finally`.
9. **Plugin-Namen-Validierung**: `_failed > 0` nach Warmup → Warning.
10. **Startup-Smoke-Test**: `tests/test_startup_smoke.py` muss bestehen.

---

*Letzte Änderung: 2026-07-30 — v10.0.14: §v10.305 Startup-Integration, Unified Progress, Context-Aware Communication*

---

## Linter-Codes Referenz (normativ, aus VERBOTEN.md)

Jede Session MUSS diese Codes kennen (vollständige Liste der Linter-Referenz-Tabelle):

| V01 | V02 | V03 | V04 | V05 | V08 | V09 | V11 | V12 | V13 | V27 | V29 | V31 | V32 | V33 | V39 | V40 | V41 | V42 | V43 | V44 | V45 | V46 | V47 | V48 | V49 | V50 | V51 | V52 | V53 | V54 | V55 | V56 | V57 | V58 | V70 | V71 | V72 | V73 | V74 | V75 | V76 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

## [RELEASE_MUST] Autonomer Magic-Button-Betrieb

Der Magic-Button (One-Button-Restauration) MUSS im autonomen Betrieb folgende
Kette ohne Benutzer-Interaktion durchlaufen: Preflight → DefectScan → Phasen-Plan →
Restauration → MQA-Gate → Export-Gate → GUI-Narrativ. Jede Gate-Entscheidung MUSS
im Narrativ begründet werden (§G155).

## [RELEASE_MUST] Strength-Envelope-Nichtdegeneration (v10.0.x)

Der Strength-Envelope (§2.71) MUSS bei vorhandenen Defect-Locations eine reale
Ortsvarianz aufweisen (σ > 0 und μ deutlich über dem Floor). Ein degenerierter
Envelope (μ=0.060 σ=0.000 — Produktionsbefund 2026-09-07: B3-Phase-2 Early-Merge
überschrieb ENUM-Scores durch 0.06-Stubs und löschte alle Locations) erzeugt eine
No-Op-Kaskade über alle Phasen und ist ein RELEASE-BLOCKER. Die komplette Kette
Merge → Locations-Extraktion → compute_strength_envelope MUSS als Regressionstest
abgesichert sein; Phasen-Stärken unterhalb des Floors bei vorhandenem
Reparatur-Kontext sind ebenso zu behandeln.

## §0a Normativ verbotene Phasen (Restoration-Guard)

Folgende Phasen sind im Restoration-Modus normativ VERBOTEN (§0a/UV3-Forbidden-Set):

- `phase_21_exciter`
- `phase_35_multiband_compression`
- `phase_42_vocal_enhancement`

## §0b SOTA-Restaurations-Prinzipien R-1…R-7 (Literatur-Synthese 2026)

Literatur-Synthese: `docs/reports/current/2026-12-10_sota_restaurations_prinzipien.md`;
Spec-Evidenz: `docs/reports/spec_evidence/2026-12-10_s0b_sota_restaurations_prinzipien.md`.
Hör-Befund der balancierten Preference-Sitzung (2026-12-10, 6a312f03eb48, Anker 8/8):
24× Schaden, 7× Restaurierung über 31 Urteile — davon **nur 16** echte
Schaden-vs-Restauriert-Paare (15 gewinnt der Schaden), die übrigen 15 sind
Rezept-Kontraste (Auswertung `docs/reports/current/2026-12-11_rezept_aufschluesselung_schaden_siege.md`,
Register D-K3-167). Der p-Wert 0,003 gilt für die vermischte Klasse; belastbar ist
nur der **Richtungs-Hinweis** („rigide Ganz-Signal-Mappings entfernen subjektiv
wichtigen Klang“) — Basis: 3 Titel, 1 Hörer, je Rezept 1 Paar, daher **keine**
rezeptspezifische oder statistisch gesicherte Aussage. Die folgenden Prinzipien
sind als Leitlinien normativ (Ergänzung zu §0a; die Vorrangregel
Spec > Code > Kommentar bleibt); R-1…R-7 verallgemeinern teils aufgabenspezifische
Literatur (Restaurierung/Enhancement-Paper) und gelten als Arbeitshypothesen,
bis eine gepaarte Hörstudie mit mehr Titeln/Hörern sie stützt:

- **R-1 Minimal-Eingriff:** Bearbeitung nur in Regionen mit hörbarem Defekt der
  eigenen Klasse (Audibility-Trigger, Maskierungsschwelle statt Mess-Null);
  Standard-Eingriff = 0. Ganz-Signal-Mappings sind verboten, wo eine Zerlegung
  möglich ist (Zielformel §G14 (copilot-instructions.md): mehr Bearbeitung als
  nötig ist ein Verstoß, kein Optimum).
- **R-2 Trennen statt Entfernen:** Vor jeder Entfernung separieren; als Musik
  klassifizierte Anteile werden nie gedämpft, höchstens rekonstruiert
  (§III.11 (copilot-instructions.md)-Domänen-Registry).
- **R-3 Lücken aus intaktem musikalischem Kontext rekonstruieren:** Strukturierte
  Interpolation (z. B. bidirektionale AR-Vorhersage) ist ein regulärer Kandidat,
  nicht nur ein Ersatzpfad. Generative Verfahren benötigen einen Vorteil gegenüber
  einfachen Baselines **für die jeweilige Lückenklasse**; keine pauschale
  8-ms-Umschaltung. Clean-Samples innerhalb der Lücke bleiben jedem Kandidaten
  verborgen und dienen ausschließlich der Auswertung. Kontrollregionen und
  gepaarter Hörbefund bleiben unabhängig von der Regionsmetrik Pflicht.
  Musik-Evidenz: Mokrý et al. (arXiv:2609.18401, Hörtest 20/50/80 ms);
  Dror et al. (arXiv:2507.08333, MusicNet 50–300 ms, objektive Metriken).
  **Ist:** Phase 55 leitet die Detektionsgrenze aus Material, Modus,
  Restaurierbarkeit und Stärke ab (`min_gap_ms_eff`); CQTdiff+ ab 50 ms,
  375–1500 ms ist die Bedingung für GaCELA, nicht für die gesamte Kaskade.
  Komponentenmessung und Grenzen: D-K3-173; keine Produktionsumschaltung.
- **R-4 Hörgestützter Loss:** ML-Reparatur-Training trägt musik_mos bzw. das
  Preference-Orakel (D-K4-11) als Ziel (MetricGAN+-Muster, Fu et al. 2021);
  reiner L1/L2-Loss ist für Reparatur-Training unzulässig (DRT-8/10-Lehre,
  D-K3-154).
- **R-5 Simulation statt Größe:** Der Degradations-Simulator ist der Datenhebel
  (NPU-ASLP-Muster: 2,95 M Parameter + 1 572 h challenge-kalibrierte
  Degradations-Simulation); Parameterzahl ist kein Selbstzweck. Jede generative
  Stufe wird gegen die einfachste strukturierte Baseline (Wiener bzw.
  Latent-Vektor-Transport, Koops et al.) gemessen, bevor sie in Produktion darf
  (§V7 (copilot-instructions.md)-Workaround-Verbot).
- **R-6 Prior früh:** Strukturelle Prioren (Stems, Transkription) wirken als
  Netz-Konditionierung, nie als Post-Filter (MiDiff-Muster).
- **R-7 Zeugen-Kalibrierung:** Widerspricht eine Metrik der Hör-Instanz, wird
  die Metrik kalibriert — nie das Ohr (Hörordnung §7; D-K3-154-Verfahren).

Die klassischen Referenzen (Boll 1979; Ephraim & Malah 1984; Vaseghi & Rayner
1990; Zwicker & Fastl; ITU-R BS.1534) bleiben als Schranken und
Sicherheits-Boden gültig — §0b ersetzt sie nicht, sondern setzt die Moderne
darüber. Jede Umsetzung von R-1…R-7 läuft über die geltenden §4/Hör-Gates und
den Never-worsen-Boden (kein Flag-Flip ohne Abnahme).

## Performance-Budget (pro Minute Audio, synchron zu Spec 07 §9)

| Operation | Limit / Minute Audio |
| --- | --- |
| DefectScanner | <= **16 s** (Quality-ERB-Standard, gemessen 2026-11-07: 14,9 s/min warm; 4 s = Fast-Ziel nach Hör-Freigabe des Batch-Pfads §2.46h) |
| Phase-Pipeline gesamt | <= **240 s** |
| FeedbackChain (alle Iterationen) | <= **120 s** |
| ExcellenceOptimizer | <= **60 s** |
| RestorabilityEstimator | <= **5 s** |
| Export (FLAC 24-bit) | <= 10 s |

**Ressourcennutzung (synchron zu Spec 07 §9):** Für den gewählten
Qualitätsmodus werden alle verfügbaren, produktionsverdrahteten und
numerisch/deterministisch qualifizierten Pfade genutzt; bestehende Modelle,
Phasen und Caches werden vor einer parallelen Neuentwicklung auf ihre
Wiederverwendbarkeit geprüft. CPU/GPU-Parallelität wird innerhalb der
verfügbaren Hardware-, Speicher-, Temperatur- und System-Headroom-Grenzen
ausgeschöpft, aber nicht künstlich bis zur Überlast erzwungen. Ein bloß hoher
CPU-Auslastungswert ist kein Grund, eine qualitätsstärkere Phase oder einen
validierten ML-Pfad zu überspringen; ressourcenbedingte Fallbacks sind auf
konkrete Sicherheits-/Kapazitätsgründe zu begrenzen, zu protokollieren und als
solche im Laufbericht kenntlich zu machen. Es gelten weiterhin GPU-Parität,
Determinismus, Song-Isolation, Hör-Invarianten und Never-worsen — Ressourcen-
Auslastung ist kein Qualitätsnachweis und darf diese Grenzen nicht überstimmen.
Jeder Performance- oder Parallelitätsgewinn wird mit reproduzierbarer Messung
gegen den bisherigen Pfad belegt; Klangänderungen benötigen die geltenden
Hör-Gates. Budgetüberschreitungen werden gemessen und als offene Schuld
ausgewiesen, nicht durch unbelegte Zeitversprechen kaschiert.

Die Budget-Tabelle wird maschinell je Zelle von
`scripts/benchmark_effizienz_matrix.py --ci --enforce-budget` geprüft;
Verletzungen werden im Ergebnis-JSON unter dem Schlüssel `budget_violations`
gemeldet und führen im CI-Modus zu Exit 1. Die Pipeline reicht dazu seit
v10.1.0 reale Per-Operation-Timings als `metadata["pipeline_budget_timings"]`
nach außen; fehlende Timings werden als `null` dokumentiert (nicht geschätzt).
Mit `--repeats N` (deterministische Seed-Folge `AURIK_MASTER_SEED = 42+i`,
§G5) liefert der Harness echte Stichproben für `--bootstrap-ci`.

**Budget-Wahrheit (P0-3, 2026-09-08; Ist-Kalibrierung 2026-10-07):** Drei
Budget-Größen koexistieren und müssen in EINE Norm konvergieren: (1) diese Tabelle
(Per-Operation-Budgets, maschinell enforced), (2) der End-to-End-Guard
`performance_guard.py` (32× RT für BALANCED/QUALITY/MAXIMUM, **8× für FAST**;
§2.38 KMV normativ), (3) der **gemessene Ist-Stand** der Kalibrierungen vom
2026-10-07 (13:33 vorher, 15:11 nach der Teilbehebung D-K3-39), jeweils
30-s-Ausschnitt der realen Quelle, Zelle balanced,
`scripts/benchmark_effizienz_matrix.py`; Beleg-Dokument versioniert unter
`docs/reports/current/2026-10-07_leistungskalibrierung.md`, Ergebnis-JSON als
Arbeitskopie unter `output_audio/benchmark_effizienz/`):
**60,1× RT Wand-Zeit** / **52,5× RT Engine-Zeit** (vor der
Teilbehebung: 73,3× / 65,9×; Δ 399 s = 18,1 % schneller) —
und **4 Verletzungen** der Per-Operation-Tabelle: `phase_pipeline_total` 1334,9 s/min (Limit 240 s/min, 5,6× über); `defect_scanner` 140,4 s/min (Limit 4 s/min, 35,1× über); `feedback_chain` 165,0 s/min (Limit 120 s/min, 1,4× über); `restorability_estimator` 13,1 s/min (Limit 5 s/min, 2,6× über).
Schwerste Einzelphase: `phase_12_wow_flutter_fix` 250 s (14 % der Wand-Zeit). Der
Harness hat **keinen Warmup**; Wand- und Engine-Zahl werden deshalb getrennt geführt
(die frühere Angabe „53× RT (Matrix-Endlauf 2026-09-07/08)" hatte im Workspace
keinen Beleg und ist durch diese Messung ersetzt).
**Der 32×-Guard ist in den Standardpfaden nicht wirksam:**
`RestorationConfig.enforce_3x_rt` steht per Default auf `False` („opt-in only"), die
Kalibrierung lief mit `Enforce=False, Adaptive=False` und wurde nicht abgebrochen —
die 32×-Norm ist damit eine Anzeige, kein Ausstieg (offen, Register D-K3-37).
Die frühere Zuordnung „die Diskrepanz stammt aus per-Chunk statt per-Song laufender
Analytik/End-Gate" ist **überholt**: TODO-P0-1 ist umgesetzt — die song-globalen
Blöcke (GOAL_SCORECARD, End-Gate-Recovery-Kaskade, Einladungs-Gate, Reporting-
Analytik, B2-Post-Scan) laufen nach der Chunk-Assembly genau einmal. Dass der
Chunked-Pfad die Deferral-Flags wirklich setzt und den Tail im
`_restore_chunked`-Rumpf aufruft, pinnen ab 2026-10-07
`tests/unit/test_p0_1_end_gate_chunking.py::test_restore_chunked_wires_the_deferral_flags`
und `::test_song_level_tail_runs_in_the_chunked_assembly_path` — die Kalibrierung
zeigt, dass die Analytik nicht der Treiber war: die Zeit liegt in Defekt-Scanner,
Phase-Pipeline und Einzelphasen.
Bis zur Entscheidung über die Durchsetzung gilt: 32×-Guard bleibt die verbindliche
Zielnorm; diese Tabelle regelt die Per-Operation-Budgets, ihre Verletzung wird
gemeldet (Abschnitt oben) und ist als Performance-Schuld offen.
**Plan-Budget-Realismus (2026-10-07):** Das Budget des `StrategieDenker` ist auf die
harte Guard-Grenze **gedeckelt** — es konnte zuvor bis **73,6×** RT zusagen
(32 × Kettentiefe 2,0 × Restaurierbarkeit 1,5) und meldete damit Zeit, die der
Ausstieg nie gewährt; zusätzlich liest es die Modus-Grenzen jetzt **aus** dem Guard,
statt sie zu kopieren (§G9 (copilot-instructions.md)). Die Ist-Lage (73,3× RT Wand, 2026-10-07 gemessen)
bleibt als Performance-Schuld benannt und ist OFFEN — die Treiber sind gemessen
(Defekt-Scanner 157 s/min bei Limit 4, Phase-Pipeline 1753 s/min bei Limit 240,
`phase_12_wow_flutter_fix` 440 s); adressiert wird über das Phasen-Profil,
nicht durch eine höhere Zusage (Register D-K3-38).

**GPU-Pfade (Stand 2026-09-18, §SOTA-ML-V5–V9):** GPU-Inferenz läuft über
paritätsverifizierte Torch-ROCm-Kerne (alle deterministisch, §G5, fail-closed
auf ONNX-CPU, §V6): BANQUET-Vinyl (~160 ms je 1-s-Fenster, 11,8×/19,5×),
Whisper-Tiny-Encoder+Decoder (~6,9 ms je 30-s-Fenster), FCPE (~1,6 ms je
10-s-Mel), MuQ-MuLan (~29 ms je 10-s-Embedding), BS-RoFormer-317 (~46×).
Jeder Wechsel des GPU-Backends erfordert den Paritäts-Nachweis nach §III.9.
**ONNX-EP-Probe (normativ, Stand 2026-10-05):** Die ROCm-/MIGraphX-Probe läuft
**crash-isoliert in einem eigenen Interpreter** — native MIOpen-/HIP-Aborts
(z. B. `Hip error: 'out of memory'`, SIGSEGV) killen sonst den Host-Prozess
(Produktionsbefund: Unit-Smoke Exit 139 in `InferenceSession.__init__`).
Ein Nicht-CPU-EP wird nur mit bestandenem Paritätsnachweis gegen ONNX-CPU
(rel ≤ 1e-3 auf strukturiertem Feed) akzeptiert; MIGraphX zusätzlich nur mit
eigener Parität. Jeder Ersatzpfad wird mit `logger.warning` + Begründung
protokolliert (§V6), und das Probe-Ergebnis wird per Datei-IPC übergeben
(kein `print`/stdout — R01; ORT-eigener stdout-Lärm darf das Ergebnis nicht
verfälschen).
**Whisper-Turbo (Opt-in, §SOTA-ML-V10):** AURIK_WHISPER_TURBO=1 aktiviert
whisper-large-v3-turbo (fp16, 128 Mel-Bins) für bessere Wortgrenzen der
gesangsgeführten Bearbeitung. Gemessener fp16-Präzisionsboden des Modells
selbst: rel ≈ 0,14 (CPU-fp16 vs. CPU-fp32) — GPU-fp16 liegt darin
(rel ≈ 0,13 vs. fp32, deterministisch). Kein Paritäts-Defekt, sondern die
offizielle Turbo-fp16-Präzision; der fp32-Tiny-Kern bleibt der
paritätsbewiesene Default.

## Bug-Klassen (normativ, synchron zu Spec 10)

| Klasse | Bedeutung | Priorität |
| --- | --- | --- |
| R-BLOCKER | Korrektheit-kritisch: Export-Fehler, Crash, Daten-Verlust, Clipping-Artefakt | Sofort (P0) |
| AUDIO-QUALITY | Hörbar schlechteres Ergebnis als möglich | Nächster Commit (P1) |
| SPEC-GAP | Spec-Anforderung implementiert aber nicht getestet oder nur partiell | P2 |
| TYPE-SAFETY | mypy-Fehler (no-any-return, override, etc.) | P3 |
| TEST-DESIGN | Test-Assertion bricht durch nichtlineare Guards (deterministisch) | P2 |

## §v10.802 Versionierungs-Vertrag (Version-Sync)

`backend/core/version.py` ist die Single Source of Truth. Bump-Regeln:

- **Patch-Bump (x.y.z+1):** fix-/perf-Commits (qualitätsneutral, bit-identisch
  belegt) oder ein kumulierter Batch solcher Commits — im selben Merge wie die
  Änderungen, nie als Dauer-„Unreleased“-Zustand.
- **Minor-Bump (x.y+1.0):** feat-Commits (neue Fähigkeiten ohne Hörordnungs-
  Brüche). Release-Kriterien: alle A/B-Gates, Paritäts-Gates (rel ≤ 1e-3) und
  Witness-Belege der enthaltenen Features bestanden.
- **Major-Bump (x+1.0.0):** Hörordnungs-Brüche oder inkompatible Änderungen —
  nur mit Maintainer-Sign-off (PR-Vertrag §4).
- **Changelog-Pflicht:** Pro Bump ein `## x.y.z (Datum)`-Block in CHANGELOG.md;
  der „Unreleased“-Block darf höchstens einen Entwicklungszyklus überdauern.
- **GUI-Sync-Pflicht:** Die GUI-Versionsanzeige (`Aurik10/__init__.py`, Titel,
  `version_checker`) bezieht die Version ausschließlich über die Bridge
  (`backend.api.bridge.get_aurik_version`, §V4 (copilot-instructions.md)) —
  keine zweite hartkodierte Nummer im Frontend. Bei jedem Bump werden GUI-,
  CLI- und Doku-Referenzen im selben Merge synchronisiert.
- **Version-Sync-Sweep:** Vor jedem Release einmalig alle Dokument-Referenzen
  (`docs/`, `.github/`) auf die neue Version ziehen (Muster: v10.1.0-Sweep).
- **Determinismus-Kopplung:** §G5 (copilot-instructions.md) verlangt
  „gleiche Version ⇒ gleicher Output“ — Mess-Baselines (perf_session,
  A/B-Läufe) referenzieren die version.py-Nummer; ohne Bump wird die
  Reproduzierbarkeits-Kette gebrochen.

Prüfung: `scripts/version_guard.py` — warnt bei feat-Commits ohne Minor-Bump
bzw. fix/perf-Batches ohne Patch-Bump seit der letzten `version.py`-Änderung.
