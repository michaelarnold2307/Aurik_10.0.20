# Zahnrad-Audit: Greifen alle Module auf die Zielformel hin — ohne mechanische Beeinträchtigung? (2026-11-25)

**Frage des Auftraggebers:** „Arbeiten alle Module auf dieses Ziel hin als
ineinander greifende Zahnräder ohne mechanische Beeinträchtigungen?"

**Antwort:** Teils — die Ziel-Ausrichtung ist normativ verankert, und drei
„Zahnrad-Klemmer" sind heute behoben. Aber die **größte gemessene
Beeinträchtigung** ist noch offen: die Anreicherungs-Phasen schleifen gegen
die Stufe-1-Ziele, und die Korrektur verwirft dann die ganze Arbeit
(Rollback). Dieses Dokument ist das Inventar der Reibungsstellen mit Beleg,
Status und dem Meshing-Design, das sie auflöst.

## 1. Die Zahnrad-Gruppen und ihr Zielformel-Auftrag

| Gruppe | Module | Zielformel-Priorität | Aufgabe |
| --- | --- | --- | --- |
| Defekt-Removal | phase_02…phase_68 (Reparatur-Phasen) | 2 (Hörbarkeits-Reduktion) | Defekte bis Rest ≤ Schwelle − 6 dB |
| Schutz | Ebene-1-Gates, Melodie-/Vocal-Guards, §AID-1, PLM-Pin | 1 (Schadensfreiheit) | Musik/Gesang/Naturklang unantastbar |
| Dosierung | strength_envelope, masking_scalar, globale Stärke-Logik | 2 + 1 (Kopplung) | Stärke je Kachel aus SMR + Schutz |
| Audit | WohlklangOrdnungGate, §P1-1-Enforcer | 3 (Ordnungs-Konformität) | Ordnungs-Verstöße erkennen/korrigieren |
| Substrat | RAM-Planung, Pre-Analyse-Cache, Seed-Manager | alle (Grundlage) | Jeder Lauf wahr + reproduzierbar |

## 2. Reibungs-Inventar (gemessen, mit Beleg)

| # | Reibungsstelle | Beleg | Status |
| --- | --- | --- | --- |
| F1 | **Anreicherungs-Phasen schleifen gegen Stufe-1:** brillanz/waerme/transparenz gewinnen auf Kosten von authentizitaet/emotionalitaet/timbre_authentizitaet; Korrektur = Voll-Rollback (Eingang = Ausgang) | 1.797 §Ebene-3-Verstöße, 24 Voll-Rollbacks in einem Beleg-Log (`2026-11-25_muster_wohlklang_ordnung_rollback.md`, D-K3-109) | **OFFEN** — Werkzeuge bereit (Sweep → Rekalibrierung → Feed-Forward-Wiring), Messung nach Kampagne |
| F2 | Phasen-Teilnahme hing am Live-Speicher (Zahnräder sprangen lastabhängig) | Drift-Bisektion (27 vs. 33 Deferrals) | **BEHOBEN** — deterministische RAM-Planung (§G5, D-K3-112-Vorläufer) |
| F3 | Analyse-Zustand leakte zwischen Läufen (2. Lauf = Pass-Through) | Paare 7–9 B1≠B2, DL −0.48 vs. −0.001 | **BEHOBEN + VERIFIZIERT** — deepcopy-Isolation, Paar 1/2 B1≡B2 (D-K3-112) |
| F4 | `_resolved_defects_accumulator` — phase_03-Teilnahme variiert in Prozess-Wiederverwendung | Bisektions-Probe (nur Pass0: phase_03) | **REST** — dokumentiert; Child-pro-Pass umgangen; Fix nach Kampagne |
| F5 | Witness-Satz verschlechterte Clicks/Dropout-Material (Vor-Fix-Befund) | Paare 7/8 Vor-Fix: ΔMOS −0.399/−0.259, ΔDL +0.479/+0.466 | **OFFEN** — Neu-Messung mit Cache-Fix läuft; falls bestätigt: Kanal-Drosselung über §5b |
| F6 | Parallel-Merge (Mittelwert aller Phasen) = Ensemble, keine Zahnrad-Kette | Konstruktions-Entscheidung in `_execute_pipeline` | **NEUTRAL** — wird über Modul-Audit Modus A/B bewertet (D-K3-110) |

## 3. Das Meshing-Design (Zahnräder greifen statt zu schleifen)

Die heute gebaute Feed-Forward-Kette ist die konstruktive Antwort auf F1/F5:
`smr_karte` (Hörbarkeits-Lücke) → `schutz_karte_aus_signalen` (Musik-/Gesangs-
Schutz) → `reparatur_erlaubnis_karte` (Dosierung VOR der Aktion). Damit wird
die Schutz-Entscheidung **in** die Dosierung gelegt — Schutz und Reparatur
sind nicht mehr zwei Zahnräder, die nachträglich aufeinanderprallen, sondern
ein Eingriff mit eingebauter Freilauf-Kupplung (maskiert/geschützt ⇒ 0).

**Maschinelles Erfolgskriterium für „Zahnräder ohne Beeinträchtigung":**
1. Verletzungs-/Voll-Rollback-Zähler → 0 (F1 gelöst),
2. 0 instabile Paare in der Kampagne (F2/F3/F4 gelöst),
3. Kanal-Deltas ≥ 0 auf allen Rezepten oder begründet deaktiviert (F5 gelöst),
4. jede Phase mit Beitrags-Beleg aus Modus A/B (F6 bewertet).
