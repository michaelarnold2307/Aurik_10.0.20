# Spec-Evidenzbericht: Norm- und Evidenzkorrekturen aus dem Audit 2026-12-12

**Datum:** 2026-12-12
**Geänderte Specs/Normen:** `.github/copilot-instructions.md` (§0b),
`.github/instructions/hoerordnung.instructions.md` (§6 Zeitvariable Lautheit),
`.github/specs/04_dsp_standards.md` (ISO 226), `.github/specs/13_human_ear_quality.md`
(ISO 226, MUSHRA-Beschreibung, §13.5.3 Onset-Guard), `.github/specs/16_phantom_rollout.md`
(§16.2 ComfortGuard), `.github/specs/11_decision_intelligence.md` (Onset-Guard),
`.github/specs/v10.306_per_defect_audibility.md` (65 DefectTypes, Einheiten-Brücke),
`.github/copilot-instructions.md` (zusätzlich §G3, §V2, §III.1, §G4, §G6, §G10, §G11, §V),
`.github/instructions/hoerordnung.instructions.md` (Pumpen-/SII-Messstrecken), `CLAUDE.md` (Onset-Guard),
`.github/specs/04_dsp_standards.md` (zusätzlich §4.11 ComfortGuard).
**Anlass:** Auftrag, Vorgaben und Specs auf Übereinstimmung mit dem aktuellen
wissenschaftlichen Stand zu prüfen und zu korrigieren. Es handelt sich um eine
Teilprüfung mit belegten Befunden, nicht um ein Gesamtaudit.

## Begründung

- **§0b-Headline „24:7“:** Die 31 Urteile mischen 16 Schaden-vs-Restauriert-Paare
  und 15 Rezept-Kontraste (`docs/reports/current/2026-12-11_rezept_aufschluesselung_schaden_siege.md`,
  Register D-K3-167). Der Text benennt jetzt die Zusammensetzung, die Basis
  (3 Titel, 1 Hörer, je Rezept 1 Paar) und stuft R-1…R-7 als Leitlinien/Arbeitshypothesen
  ein. Die Richtung der Prinzipien bleibt unverändert.
- **ISO 226:** ISO 226:2023 ersetzt ISO 226:2003.
- **Zeitvariable Lautheit:** ISO 532-1:2017 (Zwicker, stationär und zeitvariabel,
  DIN-45631/A1-Struktur) bzw. ISO 532-3:2023 (Moore-Glasberg-Schlittenlacher);
  ISO 532-2 ist die stationäre Moore-Glasberg-Variante. Implementierung
  (`compute_time_varying_loudness`) unverändert und entspricht der Zwicker-Struktur.
- **MUSHRA:** ITU-R BS.1534 misst mittlere Qualitätsunterschiede, keine
  Metrik-Ähnlichkeit; für Verbesserungsurteile sind gepaarte 2AFC/ABX- bzw.
  BS.1116-artige Protokolle mit verdeckter Referenz maßgeblich.

- **Spec v10.306 (B3/B4):** Die Spec verglich dimensionslose Severity (0–1) mit
  dB-Schwellen; normativ ist `audibility_targets.py`, die Spec ist Vorfilter-Heuristik
  mit expliziter Einheiten-Brücke (`defect_db = -50 + severity*50`). ISO 389-7 liefert
  Referenzschwellen, dBFS ist ohne Kalibrierung kein SPL (§G6 ergänzt). 46→65 DefectTypes.
- **ComfortGuard (B5/C7):** Der Code ist ein Energieanteil-Proxy (2–5 kHz) auf den ersten
  8192 Samples, keine Zwicker-Schärfe; Messbeleg: weißes Rauschen 0,087, dunkles Signal
  0,119, heller Anfang 0,087 (Fensterabhängigkeit). Specs 04/16 beschreiben jetzt den Ist-Zustand;
  Code-Änderung klangwirksam ⇒ §4/Flag, nur Docstrings geändert.
- **Onset-Guard (D2):** Spec 13/11 und CLAUDE.md nennen die Produktionsbedingungen
  (DTW < 0,05, Onset-Erhalt ≥ 95 % bzw. ≥ 65 % bei Kettentiefe ≥ 4, Score 0,60–0,75).
- **Crossfade (D1):** 200 ms gelten an Segment-/Chunk-/Phasen-Nähten; ereignislokale
  Reparaturen nutzen 2–15-ms-Fades (`cross_channel_repair.py`).
- **§G11 (A4):** „Panel-Simulation“ ist ein Zeuge, kein kalibriertes Panel.
- **§G4 (C6):** Ist-Zustand dokumentiert (kein Flag-Verbraucher, digitale Stille < −140 dBFS
  unverändert). **C5:** Modell-Vorbehalt als Kommentar in `audibility_targets.py`, keine Logikänderung.
- **Roadmap/Handover:** F8 (UTMOS-Finetune) und „MUSHRA n≥30" auf gepaarte Hörstudie
  umgestellt, BMLD-Verdrahtung zurückgestellt, Pfeiler-3-Archivierung am Register geschlossen.

## Statistik/Messung

- Keine Signal- oder Schwellenänderung durch die Textkorrekturen; kein neuer
  Hörbeleg erforderlich. Die Zahlen 16/15/15:1 stammen aus der bestehenden
  Auswertung (kein neuer Test, keine Schätzung).
- Zugehörige Code-Korrekturen (D-K3-168) mit Regressionstests: 43 Unit-Tests
  grün, Kalibrierungs-Harness `scripts/horordnung_calibration.py` Invarianten 1–21
  grün; die vier neuen Tests schlagen auf dem alten Code fehl.
- Offene Folgebefunde stehen in Register D-K3-169.

## Rekonstruktion verlorener, nie committeter Arbeit (2026-12-12)

20 Tests in `tests/normative` waren mit und ohne diese Änderungen rot (per `git stash` verglichen);
die Arbeit hinter den Pins existierte in keinem Commit, Branch, Worktree oder Stash. Rekonstruiert,
ohne Pins zu lockern:

- **Bridge-Familie:** `test_canonical_contract_drift_gate.py`/`test_lyrics_guided_enhancement_gate.py`
  lesen alle `backend/api/bridge*.py` (Bridge wurde in `bridge_audio.py` u. a. aufgeteilt).
- **R23 + NOTFALL-Marker (D-K3-152):** `scripts/compliance_check.py` R23, 5 Marker in
  `ml_memory_budget.py` (bit-identisch), Baseline `reports/notfall_inventar_baseline.json` = 57.
- **Beleg-Build-Ratchet (D-K3-153):** `reports/beleg_build_baseline.json` `ohne_build` = 257 (die
  alte Zahl 243 war unbelegt; historische Belege erhalten keinen erfundenen Build-Block);
  `.gitignore`-Ausnahmen für die drei Baselines.
- **Normtexte:** Zielformel-Verdrahtungsvertrag (6 Punkte) in copilot-instructions.md,
  Metrik-Ohr-Diskrepanz-Regel in Hörordnung §7. Reine Konkretisierung bestehender Prinzipien
  (Zeugen/Never-worsen), keine Schwellenänderung.
- **Perzeptive Schranke (D-K3-155/161):** `pruefe_hoerbeleg` verdrahtet in den fünf
  Verify-Gates, `pruefe_volltitel` (fail-closed), Hörbeleg-Schreiber in `hoersitzung.py`,
  Doc-Links-Ratchet (`reports/doc_links_baseline.json`, 17 tote Links).
- **Energie-Erhalt (D-K3-170):** neues `backend/core/dsp/energie_erhalt.py` in phase_13/15/33/34.
  Klangwirksam; Hör-Freigabe (§4) nicht neu erbracht ⇒ Register-Status offen.

Ergebnis: `tests/normative` 1071 passed, 4 failed. Die 4 verbleibenden Fehlschläge
(`test_real_audio_restoration_quality_gate.py`) messen echte Werte (Exportrate 0,137,
Laufzeitfaktor 38×, 0 externe Benchmark-Fälle, UAT 18 Tage alt) und sind nur durch frische
Real-Audio-/Benchmark-/UAT-Läufe lösbar (Register D-K3-169 E1); sie werden nicht gelockert.
Neue Tests: `tests/unit/test_energie_erhalt.py` (4), `test_hoersitzung.py` (+1).
Reibungs-Check §G15 (copilot-instructions.md): Determinismus (reine Funktionen), kein Live-RAM,
Kontrollregionen unberührt (Makeup vor Blend), keine neue Rollback-Quelle.

## Pflichtfelder

- Anwendbarkeit der Statistik: nicht anwendbar für die Textkorrekturen
  (Norm-/Zitat-Korrektur ohne Wirkungsmessung); die Hörstatistik bleibt in
  D-K3-167 geführt.
- Keine Platzhalter; Maintainer-Sign-off folgt mit dem Commit.
