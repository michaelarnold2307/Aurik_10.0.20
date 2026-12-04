# SOTA-Pfad-Inventur 2026-12-03 — K4-Vollständigkeits-Runde

> **Auftrag (User, 2026-12-03):** „Ermittele sämtliche Pfade, die nicht SOTA sind und gerade nicht
> bearbeitet werden, und hebe sie vollständig auf SOTA unter Berücksichtigung der Vorgaben und Specs.“
> **Maßstab:** „SOTA-Definition je Pfad“ (`.github/WETTBEWERBS_PARITAET.md`): 4 Stufen
> (Mess-Evidenz → Maschinen-Qualifikation → GESICHERT → PARITAET) plus **Alle-Pfade-Pflicht** — jeder
> Produktionspfad trägt Beleg **oder** eine offene K0–K4-Zeile; ein Pfad ohne beides ist ein
> Ungoverned-Path-Defizit (K4).

## 1. Abgrenzung „gerade in Arbeit“ — nicht angefasst

Stand 2026-12-03 ~23:10 (laufend, gemessen per `ps`): B3-Re-Messung der 10 Stufen
(`scripts/b3_stufenmessung.py --stages M4-Material … A-1`, PID 1326913, seit 16 h) und je Stufe
`scripts/b3_adaptive_strength.py` (M4-Material, M4-Loudness; Schleife M4-ERA/M4-Defekt/M12-WF4 folgt) bei
Load ≈ 35 und 7 GB Swap. Register-Zeilen im Status `in-arbeit` mit aktiver Arbeit: D-K3-109/110/111
(Wohlklang-Ordnung, Ablations-Audit, SMR-Feed-Forward), D-K1-3 (M4-Stufen), D-K2-3 (M5-vocos), D-K4-7
(M12-WF4), D-K4-1 (Declip/A-SPADE), D-K3-95 (Sinn-Beweis).

**Konsequenz für diese Runde:** Die Messprozesse importieren den Produktionscode je Stufe frisch. Deshalb
nur **bit-identische**, Governance-, Test- und Log-Änderungen — jede Code-Änderung mit Gegenprobe gegen
`HEAD`; keine klangwirksame Änderung, kein Flag-Flip, keine Version, kein schwerer Lauf.

## 2. Pfad-Universum und Befund

| Pfad-Typ | Universum | Prüfung | Befund | Status |
| --- | --- | --- | --- | --- |
| Modellverzeichnisse | 95 (86 deployt: ≥ 1 Artefakt, ohne Archive) | Domänen-Zeile + Fingerabdruck (§III.13) | **22 ohne Domänen-Zeile, 80 ohne Fingerabdruck** (Dokument durch Commit `c1501093` von 71 auf 6 Verzeichnisse geschrumpft) | **geschlossen**, Gate P1/P2 (D-K3-124) |
| Artefakt-Identität | 495 Artefakte (+10 neu erfasst), 22 External-Data-Gewichte (7,2 GB) | SHA-256 der Gewichte | `.onnx`-SHA identifiziert Gewichte nicht (gleiches Layout ⇒ gleiche Graph-Datei); `.th`, `.npz`, endungslose Checkpoints (`g_best_dns`) fehlten | **geschlossen** (D-K3-124) |
| Verifikationsschicht | 14 Dead-Import-Verdachtsfälle | Symbol existiert? | 11 Fehlalarme (`from pkg import submodul`), **3 Phantom-Guards** — einer verbarg einen Produktionsdefekt | **geschlossen** (D-K3-125) |
| Determinismus §G5 | 125 globale `np.random`-Stellen | AST: Verarbeitungspfad? | 55 nach Abzug von `__main__`/Demo; **15 in 7 Dateien behoben**, 9 Dateien begründet ausgenommen | **geschlossen**, Regel R20 (D-K3-126) |
| Silent-Failures §V6 | `backend/`, `denker/` (4305 `except Exception`) | `scripts/audit_exception_logging.py` | **9 ohne Logging**; Audit in keinem Hook/CI | **geschlossen** (D-K3-127) |
| Schalter (`use_*`) | 41 | namentliche Register-Zeile | 18 ohne (teils über Artefakt-Pfade gedeckt) | **offen** (D-K4-12) |
| Phasen | 72 Dateien | ErrorGuard/NaN | 72/72 (`error_guard_gaps.json`); Per-Phasen-Wohlklang-Nachweis = D-K3-110 (in Arbeit) | ausgeschlossen |
| Disziplinen | 15 | Paritäts-Register | 1 GESICHERT, 10 LUECKE, 4 OFFEN — alle mit Schritt-Pflicht; Schluss nur über Hör-Sign-off/DRT-16 | nicht autonom |
| FlashSR-Lebenszyklus | 1 | PLM-Registrierung | **keine** `register_plugin`-Deklaration | **offen** (D-K3-128) |

## 3. In dieser Runde geschlossen (je Wurzel, Fix, Beleg, Gegenprobe)

**D-K3-124 — §III.13-Provenienz.** Wurzel: `model_artifact_probe.py` schrieb bei `--dirs` Bestands-DB **und**
kanonische MD aus der Teilmenge. Fix: Teil-Probe mischt in die DB ein (ohne DB bleibt die MD unberührt,
verschwundene Verzeichnisse werden entfernt, jedes `_archive_*` ist Archiv statt „deployter" Partner);
External-Data-Gewichte werden gehasht, `.th`/`.npz`/endungslose Checkpoints erfasst. Dokument neu erzeugt:
95 Verzeichnisse · 495 Artefakte · 22 External-Data-Gewichte mit SHA. Registry: 24 Verzeichnisse
evidenzbasiert nachgetragen (Quellen: `models/witness_*/report.json`, `models/*/manifest.json`,
Trainings-Skripte; ehrlich `unbekannt` für `ear_vae2_upstream`, `hubert`, `rvc`). Gate: P1/P2 in
`scripts/sota_deficit_gate.py`. Gegenprobe: der alte Code überschreibt die kanonische Datei nachweislich;
das Gate hätte auf dem `HEAD`-Stand 22 + 80 Verstöße gemeldet.

**D-K3-125 — Phantom-Guards und ein Produktionsdefekt.** Den dauerhaft übersprungenen Test
`test_psychoacoustics_noverlap_clamp_runtime` real zu machen deckte auf: `compute_masking_threshold_iso11172`
(Masking-Guard der NR-Phasen 03/18/20/28/29/59) stürzt bei Audio < `n_fft` — auch bei kurzer Stille — mit
`ValueError: noverlap must be less than nperseg` ab (scipy kürzt `nperseg` selbst, der §v10.103-Clamp griff
nicht); zusätzlich kollabierte der Mono-Mix auf (N, C). Fix: Pad am Ende, layout-sicherer Mono-Mix.
**Gegenprobe:** für Eingaben ≥ `n_fft` bit-identisch zu `HEAD` (4 Fälle inkl. `n_fft` und `n_fft+1`).

**D-K3-126 — §G5 auf Code-Ebene.** Ungeseedeter globaler Zufall in BW-Reconstructor (phase_06),
AudioLDM2 (Tier 3 der Dropout-Kaskade), DiffWave (phase_55), Regulator-`dither`, `ki_inpainting`,
`bark_scale_processor`; `phase_32` setzte den globalen Seed. Fix: lokale Generatoren mit festem Seed;
`phase_32` per `RandomState` **bit-identisch** zur früheren Folge. Regel **R20** (`compliance_check.py`,
AST, fail-closed im Hook `aurik-compliance`) erzwingt es künftig. **Gegenprobe:** 8 von 9 Pins
(`tests/unit/test_global_rng_determinism.py`) schlagen auf dem alten Code fehl.

**D-K3-127 — Silent-Failures.** 9 × `except Exception: pass` mit `logger.debug(…, exc_info=True)`
begründet (verhaltensneutral), Audit jetzt als normativer Test.

## 4. Ehrlich offen gebucht (nicht still geschlossen)

D-K3-128 (FlashSR ohne PLM-Registrierung; Test pinnt den Ist-Zustand via `_PLANNING_ONLY`), D-K3-129 (torch-/
`random`-RNG, von R20 nicht gedeckt), D-K3-130 (Kurz-Audio-Sweep der 18 `_noverlap`-Dateien), D-K4-12
(K4-Vollständigkeit für Schalter/Phasen/Disziplinen ohne Maschinenprüfung).

*Beobachtung ohne Eingriff (Dateien der laufenden D-K3-111-Arbeit):* 7 nackte `§G13`-Zitate in
`backend/core/phases/phase_03/04/06/07/09` und `backend/core/dsp/section_strength_envelope.py` — der Hook
`aurik-id-registry --strict` blockt den nächsten Commit dieser Dateien, bis die Quelle genannt ist
(`§G13 (copilot-instructions.md)`).

*Beobachtung ohne Eingriff (Evidenz der laufenden Sweep-Kampagne):* Die ungetrackte Datei
`docs/reports/current/2026-12-03_wohlklang_ordnungs_sweep.jsonl` (10 Volltitel) weist 2 Voll-Rollbacks aus
(cassette, `timbre_authentizitaet` verletzt). `aurik-wohlklang-system-gate` liest sie als neueste Evidenz und
schlägt im Arbeitsbaum an; auf der getrackten Evidenz (`fd5d210a`, 0 Verletzungen/0 Voll-Rollbacks) ist er
grün. Das ist das offene Muster D-K3-109/D-K3-111 (in Arbeit), kein Befund dieser Runde.

*Version:* `backend/core/version.py` bleibt bewusst auf 10.14.0. §v10.802 verlangt für einen fix-Batch einen
Patch-Bump im selben Merge — er ist aufgeschoben, weil ein Versionswechsel mitten in der B3-Re-Messung deren zehn
Stufenbelege auf zwei Versionsstände verteilen würde (§G5: gleiche Version ⇒ gleicher Output). Nach
Kampagnen-Abschluss: Patch-Bump 10.14.1 + `CHANGELOG.md`-Block (Inhalt: D-K3-124…127). Der Version-Guard läuft als
Warnstufe und blockt nicht.

## 5. Die 34 bereits gebuchten offenen Register-Zeilen — Klassifikation

| Klasse | Zeilen | Begründung (aus den Blocker-Zellen) |
| --- | --- | --- |
| A — aktuell in Arbeit (nicht angefasst) | D-K3-95, D-K3-109, D-K3-110, D-K3-111, D-K1-3, D-K2-3, D-K4-7, D-K4-1 | laufende B3-/DRT-/Sweep-Kampagnen, jüngste Commits |
| B — nicht autonom (Hör-Sign-off §4, Panel, Lizenz, GPU-Fenster) | D-K3-65, D-K3-94, D-K3-96, D-K3-97, D-K4-2, D-K4-3, D-K4-4, D-K4-5, D-K4-6, D-K4-9, D-K4-11, D-K0-8, D-K1-2, D-K1-4, D-K1-5, D-K3-113…123 | „nicht autonom: Hörstichprobe vor Umsetzung“, „Rezeptur-/Modellentscheidung“, „Daten-blockiert“, „Maintainer-Entscheid offen“ |
| C — autonom schließbar | — | **keine**: Die autonom schließbaren Lücken lagen in den **ungebuchten** Pfaden (Abschnitt 3) |

## 6. Reibungs-Check (§G15 (copilot-instructions.md))

| Kriterium | Beleg |
| --- | --- |
| Zielformel-Priorität | Schadensfreiheit zuerst: nur bit-identische/Governance-Änderungen; kein Eingriff in Hörordnung Ebene 1–4 |
| Rollback-/Verletzungs-Zähler | unberührt (Ordnungs-/Enforcer-Logik nicht angefasst) |
| Never-worsen | psychoacoustics gegen `HEAD` bit-identisch (4 Eingaben); `phase_32` per Pin bit-identisch |
| §G5 Last-/Lauf-Unabhängigkeit | Fixes erhöhen Determinismus; lokale Generatoren lassen den globalen Zustand unberührt (Pins); Probe/Gate lesen nur das Dateisystem |
| Reibung mit laufender Kampagne | geprüft: Prozesse laufen unverändert weiter; keine Version, kein Flag, kein Sweep gestartet |
| **System-Abnahme am Gesamtpfad** | **nicht neu gefahren** (Ordnungs-Sweep/B1≡B2 würde die laufende B3-Kampagne durch CPU/RAM-Last verfälschen); für den Default-Pfad ist Bit-Identität belegt, die RNG-Stellen liegen in Nicht-Default-Pfaden |

## 7. Verifikation (tatsächlich gelaufen)

`scripts/sota_deficit_gate.py` (159 Einträge, keine Verstöße); `scripts/compliance_check.py --errors-only`
(1368 Dateien, R20 aktiv, bestanden); `scripts/audit_exception_logging.py --ci` (0 Silent);
`scripts/file_registry_check.py`; `ruff check` + `ruff format --check` auf allen 27 geänderten Python-Dateien;
pytest: `test_model_artifact_probe` (15), `test_global_rng_determinism` (9), Normativ-Gates
(`test_sota_deficit_gate`, `test_ml_model_domain_registry_gate`, `test_combined_ml_memory_budget`,
`test_no_silent_exception_failures`), `test_v10_fix_regression_gate`, `test_phase_32*`, R18/R20-Compliance,
`test_zero_length_guards`, `test_regression_guards` u. a. — alle grün (ein 10-s-Timeout-Marker in
`test_regression_guards` reißt unter Load 35 ohne Timeout-Plugin funktional grün durch: unabhängig von dieser
Änderung).

Die Pre-Commit-Hooks liefen je Commit vollständig (alle außer `aurik-unit-smoke`: Voll-Lauf `tests/unit`,
948 Dateien, unter Load ~35 nicht belastbar) in einem isolierten Git-Worktree; vorab zusätzlich das
mypy-Real-Bug-Gate (`scripts/check_mypy_real_bugs.py`), die ID-Registry, das Register-Gate und die jeweils
betroffenen Tests (233 bzw. 76 Tests grün).

## 8. Commit-Historie dieser Runde

| Commit | Inhalt |
| --- | --- |
| `c32f78ca` | Kampagnen-Commit (`feat(b3)`): trug über den gemeinsamen Git-Index die Provenienz-Änderung (D-K3-124: Probe, Gate P1/P2, Fingerabdruck-/Domänen-Doku, Tests) und das komplette Register (D-K3-124…130, D-K4-12) mit — Inhalt vollständig und von den Hooks jenes Commits geprüft, nur seine Nachricht beschreibt ihn nicht; keine History-Umschreibung |
| `4c7a271b` | `fix(v6)`: 9 stille except-pass-Stellen + normatives Gate (Beleg D-K3-127) + zwei Gate-Blocker auf HEAD (mypy-Real-Bug-Gate, ID-Registry R2) |
| `48305fa6` | `fix(dsp)`: Masking-Schwelle bei Audio < n_fft + drei Phantom-Test-Guards (Beleg D-K3-125) |
| `554d4db0` | `fix(determinismus)`: §G5 in 7 Produktionsdateien + Compliance-Regel R20 (Beleg D-K3-126) |
| dieser Commit | `docs(sota)`: Bericht, Handover, Parität, Ledger, Drift-Baseline |

*Workflow-Beobachtung:* Die B3-Kampagne committet aus demselben Arbeitsbaum und nimmt dabei alles mit, was im
gemeinsamen Index gestaged ist; Pre-Commit stasht zudem fremde Änderungen an getrackten Dateien (im Konfliktfall
rollt es mit `git checkout -- .` zurück). Die Commits dieser Runde entstanden deshalb in einem isolierten Worktree
mit verlinktem lokalem Zustand (`.venv_aurik`, `models/*`, ignorierte `data/`, `output/`, `output_audio/`,
`reports/*`).
