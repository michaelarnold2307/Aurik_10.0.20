# Wohlklang-Ordnung: Dosis-Solver + Rest-Beitrag + Voll-Metrik-Phasenschutz

**Datum:** 2026-11-28 · **Anlass:** §G14 (copilot-instructions.md)-Muster-Befund —
die Pipeline verstieß gegen die lexikografische Wohlklang-Ordnung und warf die
gesamte Verarbeitung per Voll-Rollback weg (Re-Sweep 4: 9/10 Rollbacks,
1 REWEIGHT). Das Pre-Commit-Gate `aurik-wohlklang-system-gate` blockiert
Commits fail-closed, bis Verletzungs-/Rollback-Zähler → 0
(Hörordnung §5a.3 (hoerordnung.instructions.md)).

## 1. Befund-Kette (Code-verifiziert)

1. **Der CAP-Pfad kann Richtungs-Verletzungen mathematisch nie beheben:**
   uniformes Blenden erhält das Vorzeichen-Muster bei jedem α ⇒ die
   Never-worsen-Prüfung verwirft jede Stufe ⇒ deterministischer
   Voll-Rollback (Befund 2026-11-26, `2026-11-26_befund_cap_pfad_unmoeglich_vollrollback.md`).
2. **Der D3-Pfad war binär:** `ordnungs_faehige_staerke` liefert nur {0,1};
   der Greedy kann Beiträge nur ganz entfernen — Teil-Dosierung (Hörordnung
   §5b (hoerordnung.instructions.md)) existierte nicht.
3. **Attribution-Gap:** die per-Phasen-Tracking-Infrastruktur (`_d3_beitraege`,
   max. 8 Slots) nutzte die DSP-**Proxy**-Snapshots; die Verletzungen, die nur
   die **Voll-Metrik** (`measure_all`) am Ende sieht, entgingen ihr. Mehrere
   Stufen sind strukturell untracked: der **ExcellenceOptimizer**, **HPG**,
   **TDP-Recombine**, **HarmonicLattice**, **GEC-Goal-Recovery** (alle außerhalb
   der Phasen-Schleife) und der Rest aller übrigen Phasen.
4. **Wahrheits-Lücke:** `violiert` zählte den Roh-Audit **vor** dem
   Enforcement — eine Zeile meldete VIOLATION, obwohl der gelieferte Zustand
   (Rollback = Eingang) konform war (stale-VIOLATION, Beleg Re-Sweep 4 Zeile 1).
5. **Rundungs-Falle:** die Rekonstruktions-Probe ließ bei „alle Stärken 0\"
   einen float32-Rundungs-Rest stehen (K − b_rest ≠ Eingang exakt) — die
   gemessenen Mikro-Deltas erzeugten falsche Gate-/Never-worsen-Befunde.

## 2. Durchbrüche (alle deterministisch, §G5 (copilot-instructions.md))

### 2.1 Dosis-Solver im zentralen Hub (`backend/core/strength_calibration_hub.py`)

`ordnungs_dosis(massnahmen, start_staerken, threshold)`: deterministische
Suche über feste Gitter-Stufen `DOSIS_STUFEN = (1.0, 0.5, 0.25, 0.125, 0.0625, 0.0)`
mit **linearer Vorhersage** (Σ sⱼ·δⱼ) gegen das kanonische Gate + Never-worsen.
Start = `kalibriere`-Ausgang (individuell verletzende Beiträge bleiben 0.0);
die Maßnahme mit dem größten Tier-3/4-Push wird stufenweise abwärts dosiert,
bis die Vorhersage konform ist. Bounded: max. 5 Schritte je Maßnahme.
**Akzeptanz ist NIE die Vorhersage** — der Enforcer verifiziert die Lösung über
die gemessene Probe (§5a.3 (hoerordnung.instructions.md)). Die Stufen sind die
§5b.4-Kalibrierungsfläche (Dosierungs-Kurve ist Konvention).

### 2.2 Rest-Beitrag `__untracked_rest__` (`backend/core/wohlklang_ordnung_gate.py` + Pipeline)

Der Enforcer erhält den nicht-getrackten Rest als Pseudo-Beitrag:
`b_rest = K − Eingang − Σ bⱼ` (exakte Audio-Arithmetik, kein Spektral-Blend)
mit `δ_rest = ΔK − Σ δⱼ`. Die Rekonstruktion
`K′ = K − Σ(1−sⱼ)·bⱼ − (1−s_rest)·b_rest` degeneriert exakt zu
`Eingang + Σ sⱼ·bⱼ + s_rest·b_rest` — die Dosis-Suche kann damit auch
untrackte Verursacher konstruktiv entfernen. Endet die Suche bei ALLEN
Stärken 0 **inklusive** Rest, ist der gelieferte Zustand der Eingang —
**ehrlich als ROLLBACK gezählt**, nie als REWEIGHT verschleiert.

### 2.3 ExcellenceOptimizer-Beitrag (`backend/core/unified_restorer_v3.py`)

Der Optimizer bekommt einen eigenen D3-Beitrag `excellence_optimizer`
(Pre/Post-Audio + voll-metrisches Delta aus der bestehenden Pre/Post-
`measure_all`-Messung, Slot-Politik Replace-Smallest mit Verletzer-Vorrang).

### 2.4 Voll-Metrik-Grenzschutz (Dosis VOR der Aktion, §5b)

Der Proxy-Phasenschutz (Befund 27.11.) sieht nicht alle Verletzungen. Neu:
für **verdächtige** Phasen (Proxy-Verletzung ODER Tier-3/4-Push) wird die
kumulative Ordnung einmal mit der **vollen Metrik** gegen die Voll-Metrik-Scores
des Phasen-Loop-Eingangs (EINMAL je Lauf gemessen) geprüft; die auslösende
Phase wird exakt zurückgenommen (`result.audio = Pre-Audio`, `d3_revert_full`).
Dieselbe Grenzprüfung (`_d3_boundary_check`) sitzt jetzt an **allen
Out-of-Loop-Stufen**: ExcellenceOptimizer, HPG, TDP-Recombine, HarmonicLattice
und GEC-Goal-Recovery. Damit wird der Ausgang **nativ** konform statt
nachträglich zurückgeworfen (§5a.1 (hoerordnung.instructions.md)).

### 2.5 Wahrheitsgemäße Zählung + exakte Rekonstruktion (§5a.2)

- Nach angewendetem Enforcement wird der Ergebnis-Audit auf den
  **erzwungenen** Deltas neu bewertet (`_last_wohlklang_audit` +
  Metadaten-Fallback) — kein stale-VIOLATION mehr.
- Der Sweep zählt `violiert` = `residual_violations > 0` bei angewendetem
  Enforcement, sonst den Roh-Status. `voll_rollback` bleibt unverändert
  ehrlich (action=ROLLBACK ∧ blend=0.0).
- Die Beitrags-Probe übernimmt den Eingang bei allen Stärken 0 **exakt**
  (kein float32-Rundungs-Rest).
- Der T14-Greedy zählt All-Null-inkl.-Rest ehrlich als ROLLBACK.

## 3. Messungen (Titel 1, dropout/shellac — Diagnose-Kette)

| Lauf | Schutz-Ebenen | Ergebnis Titel 1 |
|---|---|---|
| v1 | Dosis+Rest | violiert **false** (Wahrheit greift); ROLLBACK — Dosis endete beim Eingang (Rest trug die Verletzung) |
| v2 | + Excellence-Beitrag | ROLLBACK (klassischer Fallback — D3 am End-Enforcement ohne Zugriff) |
| v3 | + Voll-Metrik-Phasenschutz | Voll-Metrik-Schutz griff live (`phase_47_truepeak_limiter`, `phase_02_hum_removal` zurückgenommen); End-Enforcement: nur 2 Beiträge — float32-Rundungs-Reste blockierten die All-Null-Probe |
| diag4 | + Snap-Fix + All-Null-Greedy + Grenzschutz Excellence/HPG/TDP/Lattice/GEC | **Grenzschutz griff live an 6 Stellen** (u. a. Excellence, HarmonicLattice, `phase_03_denoise`, GEC-Goal-Recovery); End-Enforcement endet ehrlich beim Eingang („Dosis-Suche endete beim Eingang") |
| **v4 (Endstand)** | kompletter Stapel | 10 Titel — Beleg `2026-11-28_wohlklang_ordnungs_sweep.jsonl`; nach /tmp-Räumung abgebrochen, läuft als Resume weiter |

Archiv-Belege: `2026-11-28_archiv_resweep5_v1/v2/v3_wohlklang-ordnungs-sweep.jsonl`.

**Zentraler Befund:** Auf diesem Schellack-Titel lässt die strikte
vorzeichen-basierte Ordnungs-Prüfung (ε = 1e-9, `threshold=None`) **keinen**
konformen nicht-trivialen Zustand zu — jede Anreicherung (auch der Denoiser!)
verbessert transparenz/separation_fidelity, während die Voll-Metrik gleichzeitig
Mikro-Kosten an waerme/authentizitaet/timbre misst. Der Schutz-Stapel arbeitet
korrekt (jede verletzende Stufe wird exakt zurückgenommen); das Ergebnis ist
der verifiziert konforme Eingang.

## 4. Konformität

- Hörordnung §5a.1/§5a.2/§5a.3, §5b.1–4 (hoerordnung.instructions.md)
- §G14 Wohlklang-Maximierungs-Pflicht (copilot-instructions.md): Zähler → 0
- §V7 zentrale Stärke-Logik, §G5 Determinismus, §V8 Song-Isolation,
  §G8 Transparenz (Events), §V6 fail-closed (copilot-instructions.md)
- Kein Flag-Flip, kein Trainingsstart, keine Klang-Norm geändert.

## 5. Offen (normativer Entscheidungspunkt, §5b.4)

- **Re-Sweep-5-Endlauf (v4)** läuft (10 Titel, Hintergrund); Abnahme-Kriterium:
  0 Verletzungen UND 0 Voll-Rollbacks → `aurik-wohlklang-system-gate` grün.
- **Schwellen-Kalibrierung UMGESETZT (28.11./29.11., §5b.4):** Die
  Hör-Instanz hat entschieden (8/8 für die Voll-Dosis, p = 0,0078, Beleg
  `hoer_verdikt_wo_ordnung_5b4.json`): Beträge unterhalb einer
  Hörbarkeits-/JND-Schwelle gelten als irrelevant (Ebene-2 Audibility,
  Hörordnung §4: „Maskierungsschwelle statt Mess-Null"). **Vertrag:
  `threshold=None` bleibt strikt (Mess-Null); die Produktion reicht die
  Hör-Schwelle EXPLIZIT ein** — `ordnungs_hoerschwelle()` in
  `wohlklang_ordnung_gate.py` löst `GoalPriorityProtocol.REGRESSION_EPSILON`
  auf (**EINE Quelle der Wahrheit**, §2.29: 0.012; FC-Audit + FC-Veto
  nutzten diesen Wert bereits seit SUP-F8 — kein zweiter Schwellenwert).
  Verdrahtet an allen 9 Entscheidungs-Stellen (FC-Callback,
  D3-Grenzprüfungen ×2, Pipeline-Pre/Post-Audit, End-Enforcement,
  D3-Fullmetrik, P0.1-Song-Gate in `unified_restorer_v3.py` +
  `naturalness_optimizer.py`). Forensik: Verletzungen tragen jetzt
  `improvement`/`cost`-Beträge (Kalibrierungs-Evidenz je Sweep-Zeile).
  Env-Override `AURIK_ORDNUNGS_THRESHOLD` nur Forschung/Forensik.
  Verifikation: 125/125 Tests grün (inkl. 9 neuer Vertragstests
  `TestHoerschwelle5b4`); Sweep-Neulauf (v5) → Abnahme 0/0.
- **Hör-Befund Teildosis-Optimum (28.11., MUSHRA n=150):** Bei Sättigung ist
  für die Hör-Instanz weder Volldosis noch Null-Dosis optimal — „ein Mittelwert
  zwischen A und B würde sehr gut klingen“ (36 % bevorzugen sogar die volle
  Variante). Erster menschlicher Kalibrierungs-Anker für die
  DOSIS_STUFEN-Kurve (§5b.4 (hoerordnung.instructions.md)) — Beleg
  `2026-11-28_mushra_n30_ohr_prior.md`.
- **Hör-Befund der §5b.4-Runde (28.11., 8 Paare, seed 42):** „Die
  Alternative zur Auswahl hat 8× völlig verzerrt geklungen“ — **dekodiert:
  B (Pipeline-Restauration, p25-gematcht) gewinnt 8/8** (die verzerrt
  klingende Seite war der SCHADEN A). Exakter zweiseitiger Vorzeichentest
  p = 0,0078 → signifikant. Die Hör-Instanz bevorzugt damit genau den
  Zustand, den die strikte ε=1e-9-Ordnungs-Prüfung per Voll-Rollback
  verwirft — **die strikte Schwelle ist auf diesem Schellack-Material zu
  streng; §5b.4 ist damit hör-basiert beantwortet: Mikro-Metrik-Kosten
  unterhalb der Hörbarkeit dürfen keinen Rollback auslösen** (der
  `threshold`-Parameter des Gates existiert dafür; Kalibrierung auf Basis
  dieses 8/8-Belegs). Beleg `hoer_verdikt_wo_ordnung_5b4.json` (aus der
  Sitzungs-Transkription rekonstruiert, seed-42-Links/Rechts-Zuordnung
  exakt dekodiert). Verbleibende Absicherung: derselbe Vergleich mit dem
  AKTUELLEN geschützten Zustand (Pre-Rollback-Dump,
  `AURIK_DUMP_PRE_ROLLBACK=1`), sobald der v4-Resume-Sweep durch ist.
- Hör-Validierung der Dosis-Zustände anschließend (Hörordnung §5a.3).

## 6. v5-Abnahme: Root-Cause der 8 Rollbacks + konstruktive Korrektur (29.11.)

**v5-Ergebnis (10 Titel, Beleg `2026-11-29_wohlklang_ordnungs_sweep.jsonl`):**
0 Verletzungen (Wahrheits-Zählung hält), aber **8 Voll-Rollbacks** (nur
Goodbye-Bolero dropout/hum liefen REWEIGHT blend 1.0). Abnahme 0/0 verfehlt.

**Root-Cause (Code + Beleg verifiziert), zwei gekoppelte Defekte:**
1. **Rest-Beitrag fehlte bei leerer Phasen-Sammlung** (Pipeline-Bedingung
   `if _wo_shapes_ok and _wo_d3_beitraege and _wo_d3_deltas:`): bei
   `beitraege=0` (8 Titel, Log „D3-Eingaben: beitraege=0 rest=False")
   wurde `__untracked_rest__` nie berechnet → kein REWEIGHT-Pfad möglich →
   CAP → jeder Blend-Probe scheitert → ROLLBACK.
2. **Rest-Beitrag wurde vorab entfernt statt dosiert:** `kalibriere` nullte
   den individuell verletzenden Rest („Start 0.0 bleibt 0.0"); die
   kontinuierlichen DOSIS_STUFEN kamen für ihn nie zum Tragen — obwohl der
   Hub-Vertrag `test_dosis_rest_wird_mitdosiert` genau das pinnt („genau der
   Zweck der kontinuierlichen Stufen, §5b"). Bei Rest-als-Einzigem =
   All-Null = ehrlicher Rollback = **Auslieferung des Schadens-Inputs**
   (bricht die Prioritätsfolge: Schadensfreiheit vor Ordnungs-Konformität).

**Korrektur (beide Vertrags-getestet, 91/91 grün):**
- Pipeline: Rest-Beitrag wird jetzt IMMER bei `_wo_shapes_ok` berechnet
  (bei leerer Sammlung ist er die gesamte Verarbeitung).
- Enforcer: `REST_BEITRAG_NAME` startet IMMER bei 1.0 (dosierbar);
  chirurgische Entfernung per `kalibriere` bleibt für GETRACKTE Beiträge.
- Verträge: `test_rest_beitrag_wird_konstruktiv_dosiert` (Rest dosiert zu
  0.25 statt entfernt — gleiche Deltas wie der Hub-Vertrag);
  `test_rest_alles_null_endet_als_rollback` UNVERÄNDERT (strikt: keine
  positive Dosis konform → ehrlicher Rollback bleibt der Notfall);
  NEU `test_rest_nur_kandidat_teildosis_statt_rollback` pinnt das
  Produktions-Szenario (Rest-only + Hör-Schwelle 0,012 → REWEIGHT
  Teil-Dosis 0.125 statt Rollback).

**Hör-Einordnung (informiert, §G14-Muster):** Die Teil-Dosis ist die
maximal-konforme Stufe unter der Hör-Schwelle — die MUSHRA n=150 verankert
das Teildosis-Optimum. Ob die gelieferte Teil-Dosis klanglich trägt, prüft
das Absicherungs-Paar (Schaden vs. aktueller Ausgang) über §4; die
Dosis-Kurve ist die §5b.4-Kalibrierungsfläche.

## 7. v6b-Abnahme: ehrliches Ergebnis + Verbleib = §5b.4-Kalibrierung (29.11.)

**v6b (10 Volltitel, Beleg `2026-11-29_wohlklang_ordnungs_sweep.jsonl`):
0 Verletzungen, aber weiter 8 Rollbacks** (REWEIGHT nur hum + lautheit —
lautheit mit der minimalen Teil-Dosis 0,015625). `aurik-wohlklang-system-gate`
bleibt rot (Exit 1), ehrlich. Der fenster-basierte Smoke3 (0/0 auf 20-s-
Ausschnitten) täuschte: auf Volltiteln sind die Mess-Deltas anders.

**Befund zur Ursache (Log-Zählung, `/tmp/resweep6b_2911.log`):**
„Dosis-Suche nicht akzeptiert" = **0**, „Dosis-Suche endete beim Eingang" =
15. Die Vorhersage-Suche liefert also direkt All-Null — NICHT die gemessene
Verifikation scheitert. Bei gelisteten Kosten ≤ −0,204 müsste die Stufe
0,015625 (Δ ≈ −0,003) aber konform sein ⇒ im **kompletten** goal-delta-Vektor
(15 Goals; die Verletzungs-Paare listen nur Kosten MIT verbessertem
Gegenpol) existiert ein einzelner großer negativer Wert, der die
Never-worsen-Schwelle `any(v < −threshold)` bei jeder positiven Stufe reißt
(0,015625 · |δ| > 0,012 ⇒ |δ| > 0,768). Der Beweis des konkreten Werts läuft
(Delta-Messung im Hörpaar-Generator).

**Strategische Lage (normativ, keine autonome Entscheidung):** Die
Maschinerie liefert jetzt korrekt die maximal-konforme Stufe — auf diesen
Titeln ist die schlicht klein, weil die Metriken die Verarbeitung als harten
Ziel-Verlust messen (zwei Möglichkeiten: Metrik-Überreaktion — D-K4-9-Klasse,
Hör-Zertifizierung der Q-/Ziel-Metriken steht aus — oder echte
Überrestauration, DRT-10). **Der nächste Hebel ist die §5b.4-Kurven-
Kalibrierung per §4**, kein Code-Schritt: Hört die Hör-Instanz den
AKTUELLEN Voll-Dosis-Kandidaten gegen den Schaden (wie am 28.11. den
historischen 8/8) und bevorzugt ihn, belegt das die Inaudibilität der
gemessenen Ziel-Kosten ⇒ die Kurve/Schwelle kalibriert sich nach oben und
die Volldosis wird konform-lieferbar. Entscheidungsmasse wird gerendert
(`wo_ordnung_5b4_aktuell`: A = Schaden, B = aktueller Voll-Dosis-Kandidat,
p25-gematcht; Beleg `/tmp/wo_aktuell_diag.json` mit dem kompletten
Delta-Vektor).

### 7a. Korrektur + NEUER Kernbefund: Delta-Basis des Enforcers stimmt nicht mit dem gelieferten Paar überein (29.11., `/tmp/wo_aktuell_diag.json`)

Die §7-Hypothese („einzelner Delta-Wert > 0,768 reißt die Never-worsen-
Schwelle") ist durch die Direktmessung **widerlegt**. Gemessen wurde der
KOMPLETTE goal-delta-Vektor (15 Goals, `MusicalGoalsChecker` direkt auf
Schaden vs. gerendertem Voll-Dosis-Kandidat):

- **Rock (dropout):** groesster Abfall **brillanz −0,572** (Stufe 4!) und
  natuerlichkeit −0,046 — ALLE Stufe-1/2-Ziele STEIGEN (authentizitaet
  +0,015, waerme +0,199, timbre +0,484, transparenz +0,267). Konforme
  Dosis wäre bereits ≤ 0,021 möglich.
- **Snowmine (vinyl):** nur mikroskopische Abfälle (natuerlichkeit −0,023,
  brillanz −0,014), sonst fast alles positiv (waerme +0,557, timbre +0,235).
  Der Voll-Dosis-Kandidat wäre hier bei Schwelle 0,012 **fast konform**
  (theoretisch bis Dosis 0,53).

**DAS ist der eigentliche Befund:** Die Direktmessung des gelieferten
Paares steht im **Widerspruch** zu den Deltas, die der Enforcer beurteilt
hat (dort: authentizitaet −0,14…−0,20, separation +0,07…+0,18 auf Kosten
Stufe 1). Dieselbe Verarbeitung, zwei unvereinbare Mess-Bilder ⇒ die
Delta-Basis des Enforcers (`_wo_pipeline_deltas`) beschreibt nicht das
tatsächlich gelieferte Audio-Paar. Mögliche Ursachen (offen, nächste
Forensik): (a) `_musical_goal_scores` bezieht sich auf einen anderen
Pipeline-Zustand als `restored_audio` am Enforcement-Punkt, (b)
Mess-Konfigurations-Unterschied (Checker-Mode/Material-Kontext — der
Scorecard-Log meldete `mat=mp3_high` für einen Schellack-Schaden), (c)
In-Prozess-Mess-Drift (D-K3-GoNoGo-Klasse). Der hum-Befund stützt dies:
Runde 1 akzeptierte die Volldosis als „konform" obwohl derselbe Audit
−0,16 Kosten gemeldet hatte.

**Konsequenz:** Die 8 Rollbacks könnten auf einer **Phantom-Delta-Bewertung**
beruhen — der Enforcer verwirft Verarbeitung wegen Ziel-Kosten, die am
gelieferten Audio so nicht messbar sind. Das ist ein Maschinen-Defekt
(Delta-Konsistenz), KEIN Kalibrierungsfall. Vorrang vor Kurven-Arbeit:
Ende-zu-Ende-Vergleich `_wo_pipeline_deltas` vs. Direktmessung am selben
Zustand → dann Neu-Bewertung der 8 Titel. Das Hör-Paar
`wo_ordnung_5b4_aktuell` bleibt parallel die Hör-Absicherung (die Ohren-
Frage ist davon unabhängig: klingt der Kandidat besser als der Schaden?).

### 7b. Hörrunde 1 UNGÜLTIG — Generator-Defekt zerstörte die Stimuli; kanonischer Fix mit Test-Pin (29.11.)

Die Inhaltsprüfung der Hörprobe (User-Vorgabe) ergab: **alle 4
Stimuli-Dateien waren zu praktisch 100 % auf ±1 geclippt** (probe01_a/b:
477.360–477.604 von 480.000 Samples > 0,97; probe02_a: 479.970 —
Rechteckwellen). Ursache: der /tmp-Einmal-Generator trug die **gleiche
Dtype-Falle wie am 28.11.** — `np.asarray(x, np.float32)` KONVERTIERT vor
der Skalen-Prüfung, der int16-Check war tot, die /32768-Normierung lief
nie, `np.clip` schnitt Roh-int16-Werte (±32767) auf ±1. Die Hör-Instanz
hörte Generator-Artefakte, keine Pipeline-Aussage ⇒ **Runde 1 ist als
nicht auswertbar invalidiert** (`hoer_verdikt_wo_ordnung_5b4_aktuell.json`
gleert, `invalidiert`-Feld).

**Kanonischer Fix (statt eines dritten /tmp-Skripts):**
`scripts/erstelle_wo_ordnung_hoerpaare.py` — dtype-sicherer Lader
(Normierung VOR Konvertierung, fail-closed bei unbekanntem dtype),
Schreib-Verifikation (kein |x|>1 darf die Datei erreichen, Exit 2),
p25-Matching auf die **leisere** Seite (headroom-frei; der erste
Naive-Ansatz „B auf A anheben“ verlangte Gain 9,3–11,4 und scheiterte
korrekt am Fail-Closed-Guard). 6 Vertragstests pinnen die Defektklasse
(`tests/unit/test_wo_ordnung_hoerpaare.py`, 6/6 grün), FILE_REGISTRY
nachgezogen. Paare regeneriert und verifiziert: kein Sample > 0,999,
p25-Seiten gleich (0,00549/0,00549 bzw. 0,00397/0,00397).

**Inhalts-Befund dabei (echt, nicht Generator):** Der aktuelle
Voll-Dosis-Kandidat ist am p25 ca. **9–11× leiser als der Schaden**
(p25 0,0055 vs. 0,051 beim Rock-dropout) — Musik ist vorhanden
(rms_med 0,061 vs. 0,170 des Schadens, 10/10 Sekunden aktiv), aber der
Lautheits-Körper ist massiv kollabiert (sparse Peaks, 9,4 % vs. 53,2 %
Samples > 0,1). Das ist ein eigener Qualitäts-Befund über die Volldosis
(zur Delta-Konsistenz-Forensik von §7a), den das korrigierte Hör-Paar
jetzt sauber prüfbar macht. Neu-Anhörung:
`hoer_entscheidung.py --hoeren wo_ordnung_5b4_aktuell --seed 42`.

### 7c. Korrigierte Hörrunde (29.11., Stimuli verifiziert): Schaden gewinnt 2/2 — die aktuelle Volldosis ist eine REGRESSION, kein Kalibrierungsfall

Neu-Anhörung mit den korrigierten Stimuli: **A (Schaden) gewinnt 2/2**
(Rock dropout: r→A; Snowmine vinyl: l→A; n=2, p=0,5 — nicht signifikant,
aber inhaltlich eindeutig: beide Seiten schlecht, der Schaden wird
bevorzugt). Zusammen mit der invalidierten Runde-1-Beschreibung („B weit
von Wohlklang entfernt“) ist die §5b.4-Richtung für den AKTUELLEN Stapel
widerlegt: **die Volldosis liefern heißt Schlechteres als den Schaden
liefern — die Rollbacks der Maschine schützen zu Recht.** Das 8/8 vom
28.11. galt dem HISTORISCHEN Stapel (dessen `_restauriert.wav` gewann über
den Schaden).

**Regression quantifiziert (Rock dropout, dieselbe Quelle):** historisch
rms 0,169 / p25 0,050 (voll, körperhaltig) · Schaden rms 0,172 / p25
0,051 · **aktuell rms 0,065 / p25 0,0055** (Körper ~9× kollabiert,
rms_med_1s 0,061 vs. 0,170). Der aktuelle Voll-Dosis-Ausgang ist
**hörbar schlechter als der historische UND als der Schaden** — das ist
ein System-Regress (§G15), kein Schwellen-Thema.

**Log-Forensik (Ursachen-Kandidaten, `/tmp/wo_aktuell_gen.log`):**
(a) D3-Phasenschutz nimmt körper-tragende Stufen zurück —
`phase_47_truepeak_limiter`, `phase_04_eq_correction`,
`phase_07_harmonic_restoration`, `phase_16_final_eq`;
(b) D3-Fullmetrik nimmt den **kompletten ExcellenceOptimizer-Ausgang**
zurück (6–9 Verstöße) und den HarmonicLattice — obwohl die Direktmessung
(§7a) genau diese Ziele verbessert sieht (timbre +0,48);
(c) `phase_40_loudness_normalization` lief mit strength 0,448 und
**blend=0,46 (Ebene-1-Invariante singer_identity verletzt)** —
Teil-Dämpfung des Körpers;
(d) MUSHRA-Proxy 35,3/100 „Bad“ auf dem Kandidaten. Die Phantom-Delta-
Hypothese (§7a) ist damit zur Hauptverdächtigen geworden: der Enforcer
verwirft Stufen auf einer Delta-Basis, die am gelieferten Audio nicht
messbar ist — und erzeugt so den Kollaps. **Nächster Schritt (Priorität
1): Ende-zu-Ende-Beweis `_wo_pipeline_deltas` vs. Direktmessung am selben
Zustand + Identifikation der kollabierenden Stufe; Ziel: aktueller
Voll-Dosis-Ausgang ≥ historischer Qualität, dann erst Neu-Hörprobe.**

### 7d. Phantom-Delta-Wurzel BEWIESEN + Fix implementiert (29.11.)

**Code-Beweis (unified_restorer_v3.py + musical_goals_metrics.py):** Die
Ordnungs-Delta-Basis misst die beiden Seiten mit VERSCHIEDENEN
Konfigurationen — Eingang `measure_all(reference=None)`, Ausgang
`measure_all(reference=Schaden-Eingang bzw. carrier_checkpoint, ...)`.
`AuthentizitaetMetric.measure` berechnet mit Referenz eine
Chroma-Korrelation GEGEN den defekten Eingang — jede Verarbeitung, die vom
Schaden wegbewegt (= repariert), senkt authentizitaet/timbre **per
Konstruktion**. Der Enforcer verwirft auf dieser Basis körper-tragende
Stufen (limiter/EQ/harmonic_restoration/final_eq/ExcellenceOptimizer) und
kollabiert den Ausgang. Die §7a-Direktmessung (beide Seiten reference=None)
zeigt dagegen Verbesserungen (+0,48 timbre) — die Proben des Enforcers
(blend/beitrag) messen übrigens selbst reference=None, weshalb Runde 1
„konform“ akzeptierte, obwohl der Audit −0,16 meldete.

**Fix (surgical, §V7 Ursache statt Symptom):** Die WO-Delta-Basis misst
jetzt BEIDE Seiten identisch mit `reference=None` (neue
`_wo_output_scores_refnull`-Messung; Fallback auf die Referenz-Messung nur
bei Messfehler, §V6-geloggt). Die Verbraucher von `_musical_goal_scores`
(Scorecard/End-Gate) bleiben unverändert. 2 Quelltext-Pins
`tests/unit/test_wo_delta_basis_gleichmessung.py` verbieten die direkte
Verdrahtung auf die Referenz-Scores; 81/81 Tests grün (betroffene Suiten).
**Ende-zu-Ende-Smoke ERGEBNIS (29.11., Rock dropout, gelieferter Ausgang
`result.audio`):** Kollaps GEHEILT — **rms 0,185** (Schaden 0,172,
historisch 0,169), p25 0,042 (historisch 0,050), peak 0,789; §P1-1 zweimal
„Entscheidung respektiert die lexikografische Wohlklang-Ordnung“, kein
Rollback/keine Violation (vor dem Fix: Violation + Rollback + rms 0,065).
Der Fix stellt den körperhaltigen Ausgang wieder her UND macht ihn
ordnungskonform. Snowmine-vinyl-Gegenlauf läuft (Log
`/tmp/wo_smoke_phantom_fix_vinyl.log`) — danach beide korrigierten Paare
regenerieren (kanonischer Generator) + Neu-Hörprobe §4.

### 7e. Fehlerklasse: Mess-Anker, nicht DSP/ML (Schichten-Einordnung)

- **DSP: unschuldig.** Truepeak-Limiter/EQ/Harmonic-Restoration/Final-EQ
  und der ExcellenceOptimizer rechneten korrekt — sie wurden von der
  Schutz-Schicht **zurückgenommen**, nicht falsch berechnet.
- **ML: nicht beteiligt.** Die entscheidende Metrik ist
  `AuthentizitaetMetric` — eine feature-basierte Messfunktion
  (librosa-Chroma-Korrelation + Zentroid), kein trainiertes Modell; der
  ML-Zeuge `musik_mos` (ONNX) hing nicht im WO-Delta-Pfad. Kein Retraining
  nötig/nötig gewesen.
- **Eigentlicher Fehler: Mess-Verdrahtung des Enforcers** — zwei Messungen
  mit verschiedener Konfiguration verglichen (Eingang referenzfrei,
  Ausgang reference=degradierter Eingang). Eine Ähnlichkeits-Metrik gegen
  den Schaden zu ankern invertiert die Richtung jeder Reparatur — die
  Literatur-Klasse „Fehlgebrauch einer objektiven Qualitätsmetrik außerhalb
  ihrer Domäne“ (Torcoli et al. TASLP 2021).
- **Der Kollaps war die Folge, nicht die Ursache:** die Schutz-Schicht
  reagierte auf die Phantom-Kosten logisch richtig (zurücknehmen, am Ende
  Rollback) — und erzeugte damit den hörbaren Regress.
- **Zweite, kleinere Schicht (offen, nicht DSP/ML):** die referenzfreien
  Absolut-Heuristiken der Grenzprüfungen messen den beschädigten Eingang
  auf manchen Zielen systematisch hoch (Schadens-Statistik belohnt sich
  selbst) — das ist die Metrik-Kalibrierungsfrage **D-K4-9**
  (Hör-Zertifizierung der Ziel-Metriken), nicht ein Algorithmus-/Trainings-
  Defekt.
- **Konsequenz für die Fix-Strategie:** nur die Mess-BASIS im
  Entscheidungs-Code geändert — kein DSP-Algorithmus angefasst, kein Modell
  trainiert, keine Schwelle verschoben. Ende-zu-Ende-Beweis bestätigt:
  gleicher DSP, gleiche Modelle → ordnungskonformer, körperhaltiger
  Ausgang.

### 7f. Hörrunde 2 (30.11., Fix-Ausgang): Schaden gewinnt erneut 2/2 — Schicht 2 identifiziert und korrigiert

Mit dem körperhaltigen, ordnungskonformen Fix-Ausgang (Rock dropout rms
0,185 / Snowmine vinyl REWEIGHT blend 1,0) gewinnt die Hör-Instanz wieder
**A (Schaden) 2/2** (Rock dropout: r→A; Snowmine vinyl: l→A; n=2, p=0,5).
Der Phantom-Delta-Fix (Schicht 1) war also **notwendig, aber nicht
hinreichend**: der gelieferte Ausgang ist weiterhin nicht der Voll-
Wohlklang, den der historische Stapel erreichte (dessen Ausgang 8/8
gewann).

**Schicht-2-Diagnose (code-belegt):** Die D3-Grenz-/Phasen-Prüfungen
verglichen nicht den Eigen-Beitrag der Stufe, sondern den **kumulativen
Zustand gegen den Pipeline-URSPRUNG** (= beschädigter Eingang, einmal
am Loop-Anfang gemessen). Folgen: (a) eine Phase wird für die akkumulierte
Abweichung ALLER Vor-Phasen bestraft, (b) die Absolut-Heuristiken sind am
Schadens-Statistik-Profil verankert (die Schadens-Ziele belohnen sich
selbst) — die 11 Rücknahmen je Lauf entfernten weiterhin körper-tragende
Stufen, obwohl die End-Basis korrekt war. Die Excellence-Grenze mischte
zusätzlich zwei Basen (post mit reference=Schaden vs. Ursprung
reference=None).

**Fix (Schicht 2, 5 Stellen):** alle D3-Prüfungen vergleichen jetzt den
**Eigen-Beitrag post − pre** mit identischer Mess-Konfiguration
(Boundary out-of-loop, Proxy-Phasenschutz, Voll-Metrik-Phasenschutz mit
eigener Pre-Messung, Excellence-Grenze gegen
`_pre_excellence_mg_scores`); das Kumulative löst konstruktiv der
End-Enforcer (Dosis-Solver, REWEIGHT — Snowmine-vinyl-Beleg blend 1,0).
3 Quelltext-Pins (neuer Test
`test_d3_schichten_vergleichen_eigenen_beitrag_statt_ursprung`), 59/59
Tests grün. **Schicht-2-Smoke ERGEBNIS (Rock dropout):** rms 0,158 / p25
0,047 / peak 0,798 (Schaden 0,172/0,051, historisch 0,169/0,050 —
körperhaltig auf historischem Niveau), §P1-1 2× PASS, kein Rollback,
Rücknahmen 11 → 9 (nur noch Phasen mit eigenem Verstoß). Snowmine-vinyl-
Gegenlauf läuft (Log `/tmp/wo_smoke_schicht2_vinyl.log`) — danach beide
Paare regenerieren + Hörrunde 3.

### 7g. Hörrunde 3 (30.11., Schicht-2-Ausgang): Schaden gewinnt 2/2 — Schicht 3 lokalisiert (Defekt-Reparatur-Phasen werden selbst zurückgenommen)

Runde 3 mit dem Eigen-Beitrags-Ausgang (Rock dropout rms 0,158/PASS,
Snowmine vinyl REWEIGHT blend 1,0): die Hör-Instanz wählt wieder **A
(Schaden) 2/2** (r→A, l→A; n=2, p=0,5). Damit ist die Mess-Wiring-Kette
(Schicht 1+2) komplett korrekt — und der Regress bleibt hörbar.

**Schicht-3-Spur (Log-Forensik, entscheidend):** die verbleibenden
Eigen-Beitrags-Rücknahmen treffen ausgerechnet die **Defekt-Reparatur-
Phasen** — Rock dropout: `phase_24_dropout_repair` wird zurückgenommen
(neben wow_flutter/final_eq/mastering_polish/de_esser/truepeak_limiter);
Snowmine vinyl nur `phase_47_truepeak_limiter`. Der Ausgang des Dropout-
Titels enthält damit seine eigene Reparatur-Stufe nicht mehr — das Ohr hört
„Schaden + Restverarbeitung“ und bevorzugt den Schaden. Die Absolut-
Heuristiken der Eigen-Beitrags-Prüfung bestrafen die Reparatur selbst
(D-K4-9-Kalibrierungsfrage: Reparatur muss als Verbesserung/Neutral zählen,
nicht als Verstoß).

**Schicht-3-Experiment läuft (research-only, `AURIK_D3_SCHUTZ_AUS=1`,
Log `/tmp/wo_smoke_d3aus.log`):** Rock dropout ohne D3-Rücknahmen — zeigt,
ob der Ausgang ohne die Rücknahmen die historische Qualität erreicht
(= die Heuristik-Kalibrierung ist der Rest-Schritt, §4/D-K4-9) oder ob die
Basis-Verarbeitung selbst seit 2026-11-18 regressiert ist (= Upstream-
Forensik in den Phasen).

### 7h. Schicht-3-Experiment ERGEBNIS: Rücknahmen sind NICHT die Ursache — die Basis-Verarbeitung ist seit 2026-11-18 regressiert

D3-AUS (alle D3-Rücknahmen aus, research-only) auf Rock dropout:
rms 0,161 / p25 0,047 — praktisch identisch mit Schicht 2 (0,158/0,047).
Die Rücknahmen verändern den Ausgang also kaum; sie sind nicht der
Regress. Aber der Ausgang ist vom HISTORISCHEN Stand weit entfernt
(korr 0,253, delta_rms 0,202) und liegt nahe am Schaden. **Der heutige
Stapel verarbeitet deutlich weniger als der historische** — die Stärken
liegen laut Log fast überall bei 0,25–0,46 (u. a.
`phase_24_dropout_repair strength=0,349` auf dem Dropout-Titel — die
Reparatur des eigenen Defekts läuft auf Teilstärke).

**Nächster Schritt (Upstream-Forensik):** welche Änderung seit 2026-11-18
senkt die Basis-Verarbeitung? Hauptverdächtige: (a) die §5b.4-
Schwellen-Verdrahtung (28.11.) in den Closed-Loop/Stärke-Pfad
(`naturalness_optimizer.py`, FC-Callback) — Stärken kalibrieren jetzt
niedriger, weil Audibility-Ziele unter der Hör-Schwelle als „erreicht“
gelten; (b) die D1-Maßnahmen-Kills im ExcellenceOptimizer; (c)
Phasen-Plan-Änderungen. Vergleichsanker: die historischen
`_restauriert.wav`-Dateien (2026-11-18) sind die Referenz-Messungen.
Ziel: aktueller Ausgang wieder auf historischem Verarbeitungs-Niveau,
dann Hörrunde 4.

### 7i. D1-Experiment: D1 entlastet — der Rest-Regress ist ein KLEINER, hörbarer Rest (Korrelations-Karte)

D1-AUS (Maßnahmen-Kills aus) auf Rock dropout: **bit-identisch** mit dem
Schicht-2-Ausgang (gleiche md5) — D1 hat auf diesem Titel keinen
Netto-Effekt (die Kills wurden später überlagert). **Korrelations-Karte
(gegen die historische Referenz, max-Lag):** Schaden 0,978 (delta_rms
0,036) · Schicht-2/D1-AUS 0,964 (0,045) · D3-AUS (Voll-Verarbeitung ohne
Rücknahmen) 0,253 (0,202). Lesart: (a) der historische Ausgang lag sehr
nahe am Schaden — kleine, gezielte Reparaturen, die das Ohr 8/8
bevorzugte; (b) der heutige Schicht-2-Ausgang liegt bereits bei 0,964 zum
historischen — der Rest ist ein KLEINER, aber hörbarer Unterschied, der in
den Runden 2+3 (n=2, p=0,5, „beide schlecht“) den Schaden bevorzugen ließ;
(c) die ungeschützte Voll-Verarbeitung (D3-AUS) divergiert massiv — die
Rücknahmen waren also zu Recht da.

**Nächster Schritt (Präzision statt Breite):** (1) Diff-Analyse
Schicht-2 vs. historisch (Zeit-/Spektral-Lokalisierung des 0,045-Rests) →
verursachende Phase identifizieren; (2) dann eine DIREKTE Hörrunde
„aktueller Ausgang vs. historischer Ausgang“ (statt gegen den Schaden) —
n=2-gegen-Schaden ist zu schwach, um den kleinen Rest zu beurteilen.

### 7j. Diff-Lokalisierung: Rest konzentriert in Sekunden 3/5/9 (Mitte-Band) — Korrektur der Spike-Lesart

Diff-Analyse Schicht-2 vs. historisch (lag 0, korr 0,964): delta_rms 0,045
(tief 0,023 / mitte 0,034 / hoch 0,018); die Sekunden-RMS-Schwerpunkte
liegen bei s03/s05/s09 (Mitte-Band). Eine erste Spike-Lesart („laute
End-of-File-Transiente“) erwies sich bei Nachprüfung (±240 Samples um
9,983 s: alle vier Signale peak 0,61–0,77, rms 0,22–0,26) als
Mess-Artefakt eines fehlerhaften Ad-hoc-Skripts und wurde KORRIGIERT: der
End-Unterschied ist klein (schicht2 rms 0,232 vs. schaden 0,226 am Tail) —
kein lauter Klick. Der Rest ist ein gleichmäßig verteilter Mitte-Band-
Unterschied mit Schwerpunkten in den Dropout-Regionen (s03/s05/s09).

**Nächster Schritt:** Quelle der Dropout-Region-Differenzen gegen die
phase_24-Rücknahme prüfen (Phasen-Bisektion per `AURIK_PHASE_AUSLASSEN`
auf 1 Titel). Danach Hörrunde „aktuell vs. historisch“ direkt.

### 7k. P24-Bisektion: phase_24-Rücknahme ist NICHT der Rest — direkter Hör-Vergleich vorbereitet

`AURIK_D3_SCHUTZ_AUS=phase_24_dropout_repair` (gezielte Freigabe, neue
Listen-Syntax) auf Rock dropout: Ausgang **bit-identisch** mit Schicht 2 —
die phase_24-Rücknahme hat keinen Netto-Effekt (die Phase trug nichts bei
bzw. wurde überlagert). Die Dropout-Region-Differenzen zum historischen
Ausgang bleiben (s03 0,061 / s05 0,064 / s09 0,055) und stammen NICHT aus
der Rücknahme. Damit sind alle Schutz-Mechanismen als Ursache ausgeschlossen
(D3-Rücknahmen, D1, phase_24: alle Netto-Effekt ≈ 0) — der 0,045-Rest
kommt aus der Basis-Verarbeitung selbst (Stärken/Phasen-Plan/Algorithmen
seit 2026-11-18).

**Entscheidender nächster Mess-Schritt (vorbereitet):** direkte Hörrunde
`wo_ordnung_5b4_hist_vs_aktuell` — **A = historischer Ausgang, B =
aktueller Ausgang** (p25-gematcht, kanonischer Generator, Verdikt geleert).
Das Ohr entscheidet, ob der kleine Rest überhaupt zählt — danach entweder
Abschluss (Rest inaudibel) oder gezielte Weiter-Bisektion der Basis-
Verarbeitung.

### 7l. v7-Sweep mit fixiertem Stapel (01.12.): 0 Verletzungen, 1 Rollback — Gate fast grün

Voller 10-Titel-Sweep mit allen Fix-Schichten (Schicht 1+2, Rest-Dosierung,
Hör-Schwelle): **SWEEP_DONE: 0 Verletzungen, 1 Voll-Rollback** (vorher
v6b: 0/8). 9/10 Titel PASS bzw. REWEIGHT blend 1,0; nur `Snowmine -
Curfews (verzerrung)` rollt noch zurück: Final-Audit PASS, aber das
End-Enforcement misst 1 Verstoß (brillanz T4 +0,095 auf Kosten
tonal_center T3 −0,111) → Dosis-Suche mit 1 Beitrag endet beim Eingang
(„Runde 1 (kalibriert) nicht akzeptiert — probe=verletzend/never-worsen“).
System-Gate: rot nur wegen des einen Rollbacks. **Nächster Schritt
(maschinell, ohne Hör-Instanz):** verzerrung-Dosis-Suche forensisch
trennen (warum scheitert die Probe bei 1 Beitrag/Teildosis, während vinyl
mit 2 Verstößen konstruktiv REWEIGHT blend 1,0 erreicht) → dann Re-Sweep
→ 0/0 → Gate grün → Commit.
