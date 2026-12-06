# AGENTS.md — Universeller Einstiegspunkt für alle Agenten

Projekt: **Aurik 10 — Audio-Restaurierung** — psychoakustisch präzise
Musikwiederherstellung mit deterministischer Reproduzierbarkeit und natürlichem Wohlklang für das menschliche Gehör.

> **Wettbewerbs-Parität (2026-11-17):** Aurik muss für das menschliche Gehör
> in jeder Disziplin messbare Lücken systematisch schließen. Langfristiges
> Ziel ist ein belegtes Wettbewerbsniveau; dies ist keine
> Behauptung erreichter Gesamtparität und kein
> pauschales Release-Gate. Pflichtlektüre: `.github/WETTBEWERBS_PARITAET.md` (Status je
> Disziplin, Evidenz-Pflicht, Schritt-Pflicht) — gepinnt durch das
> Pre-Commit-Gate `aurik-wettbewerbs-paritaet`. Für echte RX-12-
> Ergebnisparität sind die externe Vergleichs- und Belegpflicht aus
> Spec 26 DRT-16 sowie die Statusgrenze `GESICHERT` ≠ `PARITAET` maßgeblich.
>
> Diese Datei ist der verbindliche Einstieg für jeden Agenten (Kun, Claude Code, GPT,
> Codex, GitHub Copilot, Cursor, …). Sie definiert keine eigenen Regeln, sondern
> routet auf die normativen Dokumente und legt die Konflikt-Auflösung fest.
> Arbeitssprache: Deutsch.

## 1. Normative Kette — in dieser Reihenfolge maßgeblich

1. **`.github/copilot-instructions.md`** — Eiserne Regeln: §I GEBOTE (G1–G12),
   §II VERBOTE (V1–V9), §III DSP-Spezialregeln, §IV Export-Reihenfolge,
   §V CD-Rauschprofil-Modell, §VI Startup-Vertrag (§v10.305),
   `[RELEASE_MUST]`-Anforderungen, §0a verbotene Phasen, Performance-Budget,
   Bug-Klassen. Dokumentierte Vorrangregel: **Spec > Code > Kommentar**.
   Wird von CI und Tests geparst.
2. **`.github/VERBOTEN.md`** — Normative Quelle der Linter-Regeln **V01–V52**
   (Teil A: Grundregeln, Teil B: Anti-Patterns mit Produktions-Evidenz).
3. **`.github/instructions/hoerordnung.instructions.md`** — Psychoakustische
   Wahrheits-Ordnung. Normative Spitze für **Hör-Entscheidungen**: Hör-Invarianten
   → Audibility (Maskierungsschwelle statt Mess-Null) → lexikografische
   Wohlklang-Ordnung → Einladungs-Gate, plus Konfliktregel (Metriken  
   sind Zeugen, die Hör-Instanz entscheidet — aber nie gegen Ebene 1).
   Regelt nur den Entscheidungsfluss; die Berechnung der Messgrößen
   bleibt bei den unten genannten Domain-Regeln.
4. **`.github/instructions/`** — Domain-Regeln: `pipeline.instructions.md` (UV3,
   größte Datei), `phases.instructions.md`, `dsp.instructions.md`,
   `musical_goals.instructions.md`, `tests.instructions.md`,
   `ml_domain.instructions.md`.
   Zusätzlich **normativ**: `.github/ML_MODEL_DOMAIN_REGISTRY.md` — kanonische
   **Trainings-Domäne** jedes Modells in `models/` (Gegenmittel gegen den
   KI-Fehlschluss „die meisten Modelle sind Sprache", siehe §3).
5. **`.github/specs/`** — Nummerierte Specs 01–22 plus versionierte v10.xx
   (92 Dateien). Änderungen hier lösen den CI-Evidenzblock-Zwang aus (§4).
6. **`.github/GEBOTE.md`** — Katalog §G1–§G199 (Kategorien I–XXVII und XI-b). Hat
   Referenzcharakter: Der Pre-Commit-Verifier prüft nur eine hartkodierte
   Teilmenge. Der Katalog hebt die Vorrangregel aus §1 nicht auf. Bei
   Konflikten: nicht stillschweigend entscheiden, sondern im PR-Evidenzblock
   dokumentieren.

## 2. Maschinen-Wahrheit — was tatsächlich enforced wird

Die Markdown-Dokumente beschreiben die Regeln; die Gates sind:

- **Pre-Commit** (`.pre-commit-config.yaml`): `aurik-compliance`,
  `aurik-verboten-linter` (fail-closed), `gebote-verifier`,
  `aurik-bug-prevention` (`.agents/skills/bug-prevention/scan_anti_patterns.py`),
  `aurik-ruff-critical-static-gate` (F821/F601/B009/I001), `aurik-unit-smoke`
  (tests/unit, maxfail=3), `aurik-id-registry` (fail-closed: R1 unbekannte
  IDs, R2 nackte Ambiguitäts-Zitate), `aurik-file-lifecycle` (Write-Gate:
  neue Code-Dateien ⇒ Eintrag in `.github/FILE_REGISTRY.md`),
  `aurik-symbol-duplicates` (`scripts/repo_graph.py --duplicates`),
  `aurik-horordnung-calibration` (psychoakustische Invarianten,
  Hörordnung §8a), `aurik-code-weakness` (statischer Schwachstellen-Scan,
  `--fail-on high`), `aurik-spec-integration` (vollständige Integration
  aller Vorgaben und Specs: GEBOTE/VERBOTEN-Matrix, Spec-Index,
  normative Doku-Kette, Enforce-Gates — Fehlerprotokoll, `--fail-on error`)
  und rund 25 weitere `aurik-*`-Guards. `default_stages: [pre-commit]` begrenzt
  die Hooks auf den Commit-Pfad — ohne diese Zeile liefen sie zusätzlich im
  `commit-msg`-Stage (dort real die `always_run: true`-Hooks, also doppelte
  Ganz-Repo-Scans) und bei `pre-push` erneut.
- **CI** (`.github/workflows/ci-lite.yml`, `nightly-quality.yml`,
  `solo-release-gate.yml`): `scripts/compliance_check.py` (R01–R22),
  `scripts/release_must_coverage_check.py` (jeder `[RELEASE_MUST]`-Header in
  copilot-instructions.md braucht einen Test), `scripts/spec_drift_check.py`
  (Hash-Drift für copilot-instructions.md, Specs 01–08, ID-Registry,
  FILE_REGISTRY, Kollisions-Karte, AGENTS.md).
- **CI-Parität (N2, §III.16 (copilot-instructions.md)):** Jedes
  Pre-Commit-Gate hat eine Zeile in `.github/CI_GATE_PARITY.md` — Tier
  `ci-lite` (jeder Push/PR, Job `hook-parity`), `nightly` oder begründet
  `lokal` (Anzahl nur sinkend). `scripts/ci_gate_parity_check.py --run --tier …`
  führt die Hook-Befehle in CI aus, `--check` prüft das Ledger gegen
  `.pre-commit-config.yaml` und die Workflows. Neues Gate ⇒ Ledger-Zeile im
  selben Commit.
- **Auslassung (`SKIP=<hook>`, `--no-verify`):** nur mit begründeter Zeile
  `Pre-Commit-Auslassung (SKIP, begründet): <hook> (<Grund>)` in der
  Commit-Nachricht (`aurik-commit-msg-contract` erzwingt sie); CI holt jedes
  `ci-lite`-/`nightly`-Gate nach. Die Nachricht trägt außerdem
  `Abnahme-Tier: 0|1` (§G15 (copilot-instructions.md)).
- **Spec-Drift-Baseline:** Wer eine gehashte Datei ändert (Specs,
  copilot-instructions.md, AGENTS.md, FILE_REGISTRY, `compliance_check.py` …),
  führt `python scripts/spec_drift_check.py --update` aus und committet
  `reports/spec_drift_baseline.json` mit (Hook `aurik-spec-drift`).
- **Regeländerung ⇒ Skript nachziehen**: `compliance_check.py`,
  `aurik_verboten_linter.py` und `gebote_verifier.py` haben ihre Regeln
  **hartkodiert**; sie parsen die MD-Dateien nicht. Änderst du ein Gebot oder
  Verbot im Markdown, ändere parallel das zugehörige Skript — sonst prüft CI
  eine andere Regel als dokumentiert.

## 3. Nicht verhandelbar — Schnell-Referenz

Details immer in der normativen Kette (§1) nachlesen.

- **⛔ Wohlklang-Maximierungs-Pflicht (§G14 (copilot-instructions.md), seit
  2026-11-25):** Jede Programmier-KI holt bei jeder Änderung das **Maximum des
  Wohlklangs für das menschliche Gehör aus ALLEN Modulen** heraus — der
  angefragte Eingriff ist das Minimum, nicht das Ziel. **Wohlklang-Verlust
  negieren:** erkannter Verlust (insbesondere §P1-1-Voll-Rollback,
  blend_factor 0.0 = Eingang = Ausgang; Muster-Befund 1.797 Verstöße / 24
  Voll-Rollbacks) wird behoben (konstruktive Ordnungs-Konformität, Hörordnung
  §5a), maschinelles Erfolgskriterium: Verletzungs-/Rollback-Zähler → 0
  (`scripts/wohlklang_ordnungs_sweep.py`), unter den harten Leitplanken
  (§G5 Determinismus, Never-worsen-Boden, Hörordnung Ebene 1–3, §4-Verfahren).
- **⛔ Zielformel (oberste Leitlinie, copilot-instructions.md):** Defekte unter
  die Maskierungsschwelle − 6 dB, Musik/Gesang/Naturklang unangetastet —
  „Maximum" = Maximum INNERHALB der Schranken; Prioritätsfolge unumkehrbar:
  Schadensfreiheit → Hörbarkeits-Reduktion → Ordnungs-Konformität →
  Wohlklang-Steigerung. Mehr Bearbeitung als nötig ist ein Verstoß, kein Optimum.
- **⛔ System-Kohärenz bei Bugfixes (§G15 (copilot-instructions.md)):** Jede
  Fehlerbehebung stellt das Zusammenspiel ALLER Module her — Wurzel vor
  Symptom, Zielformel-Präzision, Reibungs-Check gegen das Zahnrad-Audit,
  **System-Abnahme vor Modul-Abnahme** (Modul-Tests nötig, nicht hinreichend);
  gescheiterte Fixes bleiben im Defizit-Register offen.
- **⛔ ML-Domänen-Registry — häufigster KI-Fehlschluss**: Die Behauptung
  „die meisten lokal verfügbaren Modelle sind Sprachmodelle" ist **FALSCH**.
  Belegt: von **61** Verzeichnissen in `models/` sind **37 musik-trainiert**
  (≈ 61 %), nur **11 sprach-trainiert** (≈ 18 %). Aurik ist ein
  **Musik**-Restaurierungssystem — der Signalpfad-Kern (Separation, Pitch,
  Gesang, Inpainting, Deklipper) ist Musik. Kein Domänen-Urteil aus
  Ordnernamen; `whisper`/`silero`/`utmos`/`bigvgan`/`deepfilternet`/`miipher`/
  `versa` sind teils Musik (Musik-Finetunes). Kanonisch:
  `.github/ML_MODEL_DOMAIN_REGISTRY.md` + `.github/instructions/ml_domain.instructions.md`;
  Prüfen mit `python scripts/model_inventory.py --domains`. Signalpfad-Regel
  §III.11 (copilot-instructions.md).
- **Bridge-Verbot (§V4 (copilot-instructions.md))**: UI/Frontend (Aurik10, CLI) importiert `backend/core/`
  nie direkt — nur über `backend/api/bridge.py`. Denker-Schicht (`denker/`)
  ausgenommen.
- **CLI/GUI-Funktionsgleichheit**: CLI und GUI rufen die gesamte Verarbeitung
  (Voranalyse, Restaurierung, Export) ausschließlich über
  `backend/api/bridge.py` auf; funktionelle Abweichungen zwischen beiden
  Pfaden sind verboten. Bei Modell- und Algorithmus-Entscheidungen gilt immer
  die höherwertige SOTA-Lösung des Wohlklangs für das menschliche Ohr —
  Legacy-Lösungen werden nie bevorzugt.
- **Neue Datei anlegen (Write-Gate)**: vor dem Anlegen
  `python scripts/repo_search.py --before-create <pfad>` prüfen (kanonische
  Alternative? Namens-/Symbol-Ähnlichkeit?); danach Eintrag in
  `.github/FILE_REGISTRY.md` (Status, Domain, Canonical, Ersetzt, Grund).
  Ohne Eintrag blockt `aurik-file-lifecycle` den Commit. Task-Ledger:
  `python scripts/change_ledger.py snapshot` → `TASK_CHANGES.md` (CI
  erzwingt Abdeckung im PR).
- **Determinismus (§G5 (copilot-instructions.md))**: gleicher Input + gleiche Version ⇒ bit-identischer
  Output. Seeds pro Session bzw. aus dem Input abgeleitet (nie `default_rng()` ohne Seed); kein
  `time.time()` in Entscheidungslogik; Live-RAM nur als `# NOTFALL:`-Notbremse gegen
  `EMERGENCY_AVAILABLE_GB`.
- **Dither (§V5 (copilot-instructions.md))**: bei bit_depth < 32 immer POW-r Type 3 (primär) oder TPDF
  (Fallback); kein nacktes `astype(np.int16)`; gilt für jedes hörbare Integer-Signal im Produktionspfad
  (Export, GUI-/Live-Vorschau). Nicht-hörbare Casts: `# v5-exempt: <Kategorie> — <Grund>`.
- **Silent-Failure-Verbot (§V6 (copilot-instructions.md))**: jeder ML→DSP-Fallback mit
  `logger.warning()` + Begründung; `debug`/`info` nur mit `# log-level: <Grund>`, bewusst Stilles mit
  `# no-log: <Grund>`.
- **Produktionspfad und Ratchets (§III.16 (copilot-instructions.md))**: EINE Liste
  (`scripts/gate_roots.py`); jedes Gate leitet seinen Scope daraus ab oder führt die Lücke in `KNOWN_GAPS`
  (`tests/normative/test_gate_scope_covers_production_roots.py`). Bekannte Schulden stehen in
  `tests/normative/ratchet_baselines.json` und dürfen nur sinken (`python scripts/ratchet_baselines.py --check`).
- **Parallelbetrieb (N9)**: jeder Agent arbeitet in einem eigenen Git-Worktree, committet nie über einen
  fremd gestagten Index, und Gates lesen nur GETRACKTE Evidenz (ungetrackte Arbeitsdateien einer
  Parallel-Session zählen nicht). Vergleichsläufe stehen im Manifest
  `docs/reports/current/wohlklang_sweep_vergleichslaeufe.txt`.
- **Export-Vertrag (§0c)**: Bei fehlgeschlagenem Export-Quality-Gate MUSS das
  bestmögliche sichere Ergebnis mit Status „degraded“ exportiert werden —
  Hardstop ohne Ausgabedatei ist normativ unzulässig (CLI und Frontend gleich).
- **Stereo-Layout-Invariante**: Pipeline-intern ist Stereo **channels-first
  (C, N)**. Jede Modul-Grenze (Optimizer, Plugins, Metriken) MUSS das Layout
  normalisieren oder beide Layouts bedienen — `audio[:, 0]`/`mean(axis=0)` ohne
  Layout-Check kollabiert auf C Samples (Produktionsbefund: Export `(2,)`).
- **Guard-Kalibrierung**: Hard-Fail nur bei Regression gegenüber dem Input
  (delta-basiert). Absolute Produktions-Normalwerte (z.B. TP > −1 dBTP bei
  gemasterter Musik) sind kein Hard-Fail.
- **Workaround-Verbot (§V7 (copilot-instructions.md))**: Ursache statt Symptom; keine phasen-individuellen
  Schwellwerte; Stärke-Entscheidungen zentral über `global_scalar`.
- **Song-Isolation (§V8/§G1 (copilot-instructions.md))**: alle Stateful-Module (Circuit-Breaker, Caches,
  Lernparameter) pro Song zurücksetzen.
- **DSP (§III)**: Soft-Knee (6 dB, 200 ms Hanning) statt Hard-Clamp;
  PIM-first, RLP-last; Glue Stage immer als vorletzte Phase; 65 DefectTypes
  (keine ad-hoc-Neuen); NaN/Inf-Schutz in jeder Phase (§0a); Logger-Pflicht
  (`logging.getLogger(__name__)`) in jedem Modul.
- **ML-GPU-Numerik (§III.9)**: ONNX-EPs außer CPU nur mit Paritäts-Nachweis
  gegen ONNX-CPU auf strukturierten Feeds (rel ≤ 1e-3). Die 6 gemessenen
  ORT-ROCm-Kernel-Defekte (bs_roformer, BANQUET, FCPE, basicpitch, Whisper,
  MuQ-MuLan; rel 0,19–0,98) sind durch paritätsverifizierte,
  deterministische Torch-ROCm-Kerne ersetzt (`backend/core/dsp/*_torch_rocm.py`);
  ONNX bleibt reiner CPU-Fallback (§V6 (copilot-instructions.md)).
- **Verbotene Phasen (§0a)**: `phase_21_exciter`,
  `phase_35_multiband_compression`, `phase_42_vocal_enhancement` sind im
  Restoration-Modus verboten.
- **GUI/Startup (§VI)**: `t()` für alle benutzersichtbaren Strings;
  Launch-Skripte mit `python3 -B`; GPU-Detection im Hauptthread vor
  `ModernMainWindow`.
- **Bekannter Ist-Zustand (Rev. 2026-08-16)**: V01/V08-ERROR-Verstöße
  existieren im Production-Code nicht mehr (gemessen: Linter `--ci
  --errors-only` auf `backend/` → clean). Der ERROR-Gate-Test
  (`test_backend_no_error_violations`) läuft wieder unskipped. Vendored-
  Drittanbieter-Code (`plugins/_vendor_*`) ist im Linter via `SKIP_DIRS`
  ausgenommen (unverändert kopiert, MIT, LICENSE beiliegend).

## 4. PR-/CI-Vertrag — ohne den wird nichts gemerged

- Änderungen an `.github/specs/` ⇒ PR-Body MUSS den ausgefüllten Evidenzblock
  aus `.github/pull_request_template.md` enthalten. Pflichtfelder dürfen nicht
  leer oder Platzhalter sein; nicht anwendbare Statistik/Messungen brauchen eine
  konkrete Begründung. Ein Maintainer-Sign-off ist eine tatsächliche Freigabe,
  keine bloße Überschrift.
- Jeder Push auf `main` mit Spec-Änderungen (direkt oder per Merge) MUSS im
  selben Push einen ausgefüllten Bericht unter `docs/reports/spec_evidence/`
  enthalten. Die PR-Body-Pflicht und der eingecheckte Bericht sind getrennte
  Nachweise; Enforcement: `scripts/spec_evidence_gate.py`.
- Eine DRT-16/RX-12-Paritätsbehauptung braucht den kanonischen JSON-Beleg unter
  `docs/reports/current/` und muss die maschinelle Prüfung des
  Wettbewerbs-Paritäts-Gates bestehen. Ein Spec-Evidenzbericht allein ist kein
  Klang- oder Paritätsnachweis.
- Conventional Commits (Pre-Commit-erzwungen): feat/fix/docs/style/refactor/
  perf/test/chore/spec/build/ci.
- Spec-Referenzen (§G1, §V1, …) sind in Code-Kommentaren zu verwenden (§G9).

## 5. ID-Zitierdisziplin — Pflicht

Die §G-/§V-IDs sind über die Dokumente hinweg **nicht eindeutig**. Beispiel:
§G4 ist in copilot-instructions.md die CD-Rauschprofil-Pflicht, in GEBOTE.md
die Ghost-Echo-Freiheit; GEBOTE.md hatte doppelte Kategorie-Nummern
(XVIII, XXII) und Notlösungs-IDs (§SC-G71) — seit der Phase-1-Bereinigung
sind die Startup-Regeln §G173–§G182 (Kategorie XXIV) und XI-b §G183–§G187;
die Aliasse §SC-G71–§SC-G80 bleiben auflösbar. Zitiere deshalb immer mit Quelle:
**„§G4 (copilot-instructions.md)“** oder **„§G71 (GEBOTE.md, Kategorie IX)“** —
nie nackte IDs. Maschinelle Unterstützung: Kanonische Registry
`.github/ID_REGISTRY.md`, Validator `scripts/id_registry_check.py`
(fail-closed im Pre-Commit; `--fix` für mechanische Qualifikation),
Kollisions-Karte und Bereinigungsplan `docs/ID_COLLISION_MAP.md`.

## 6. Veraltet oder doppelt — nicht als normativ behandeln

- `.github/VERBOTE.md` — trägt einen Veraltet-Banner; normativ ist nur
  `VERBOTEN.md` (V01–V52). Die §V-IDs hier kollidieren mit anderen Dokumenten.
- `.github/GEBOTEN.md` — trägt einen Referenz-Banner; von keinem Tool enforced.
- `.agents/skills/*` — überwiegend Stubs oder veraltete Kopien von
  Root-Dokumenten; `claude/SKILL.md` und `spec/SKILL.md` verweisen jetzt auf
  `CLAUDE.md` bzw. die normative Kette. Funktionale Ausnahme:
  `bug-prevention/scan_anti_patterns.py` (im Pre-Commit verdrahtet).
- `.github/agents/*.agent.md` — Rollen-Hinweise (Copilot Custom Agents);
  Kennzahlen aktualisiert, aber von keinem Tool referenziert.
- `.github/GOVERNANCE.md` — Prozess-Hintergrund; veralteter §5.1-Verweis
  entfernt.
- `.github/specs/`-Historie/Prozess (nicht normativ; Referenz-Anker für die
  Spec-Integration): `16_phantom_rollout.md` (Rolls-Royce-Gesangs-Ereignis),
  `18_verification_plan.md` (ersetzt durch `18_depth_threshold_calibration_shift.md`),
  `19_major_version_roadmap.md` (Roadmap-Prosa, §v10.124),
  `20_fair_payment_model.md` (FAIR-PAY, Geschäftsprozess),
  `22_dataflow_audit.md` (Audit-Prozess),
  `bug_hunt_exception_forensics.md` (Juli-2026-Bug-Jagd, historisch),
  `aurik_gesamtoekosystem_v10_17.md` (Gesamtökosystem-Prosa),
  `CHANGELOG_2026-08-12.md` (Changelog 2026-08-11/12).

## 7. Aufgabenbezogene Lektüre

- Hör-Entscheidungen & Zielkonflikte: `.github/instructions/hoerordnung.instructions.md`
  (Rollen-Spitze über den Goal-Regeln)
- RX-12-Wettbewerbsparität: `.github/WETTBEWERBS_PARITAET.md` +
  `.github/specs/26_defekt_reparatur_trainingsvertrag.md` (DRT-16: gepaarter
  Referenzvergleich, Holdout, Nichtunterlegenheit, Panel und Belegvertrag)
- Ressourcennutzung und realistische Laufzeitziele:
  `.github/specs/07_quality_and_tests.md` §9 +
  `.github/copilot-instructions.md` (qualifizierte Pfade, sichere Auslastung,
  reproduzierbare Budgetmessung)
- UV3-Pipeline: `.github/instructions/pipeline.instructions.md` +
  `.github/specs/02_pipeline_architecture.md`
- Phasen: `phases.instructions.md` + `06_phases_system.md`
- DSP: `dsp.instructions.md` + `04_dsp_standards.md`
- ML-Modell-Domänen (Musik vs. Sprache): `.github/ML_MODEL_DOMAIN_REGISTRY.md` +
  `.github/instructions/ml_domain.instructions.md` (`scripts/model_inventory.py --domains`)
- Musical Goals: `musical_goals.instructions.md` + `01_musical_goals.md`
- Tests: `tests.instructions.md` + `07_quality_and_tests.md`
- Startup/GUI/Threading: `.github/specs/v10.305_startup_integration_contract.md`
  - §VI der copilot-instructions
- Neue Spec anlegen: `.github/specs/XX_measure_template.md`
- **Autonomer Lückenschluss & Wiederaufnahme — für JEDEN Agenten zuerst:** `docs/SOTA_HANDOVER.md` (Rest-Lücken priorisiert, Wiederherstellung nach Session-Abbruch/Reboot, B3-Aktivierungsverfahren, harte Regeln).
- Hör-Tests / GO-NO-GO: `docs/guides/GO_NO_GO_DECISION_PROTOCOL.md` (beratend)
- Repo-Karte & Lifecycle: `.github/FILE_REGISTRY.md` +
  `scripts/repo_graph.py` (`--write-json` → `.github/repo_graph.json`,
  `--check`, `--duplicates`)
- SOTA-Defizit-Register (Modell-/Wohlklang-Lücken der Klassen K0–K4):
  `.github/SOTA_DEFICIT_REGISTER.md` + `scripts/sota_deficit_gate.py`
  (Pre-Commit `aurik-sota-deficit-gate`, fail-closed)
- Artefakt-Fingerabdrücke **aller** Modelle + Herkunftsbelege (am Artefakt
  gemessen, §III.13): `.github/ML_ARTIFACT_FINGERPRINTS.md` +
  `scripts/model_artifact_probe.py` (ONNX-Kopf, Torch-Zip/Legacy-Pickle ohne
  Gewichte, safetensors/npy/joblib; Archiv `models/_archive_20260920` ↔ deployt:
  byte-identisch / architektur-gleich)
- Spec-Integration: `audit/spec_integration_scanner.py` (Fehlerprotokoll,
  `--fail-on error`) mit `.github/GEBOTE_INTEGRATION_MATRIX.md`
  (Regenerierung: `python scripts/gen_integration_matrix.py`) und
  `.github/specs/00_SPEC_INDEX.md` (kanonischer Spec-Index).
- Suche vor Dateianlage: `scripts/repo_search.py --before-create <pfad>`
- Task-Ledger: `scripts/change_ledger.py snapshot` → `TASK_CHANGES.md`

## 8. Agent-spezifische Hinweise

- **Claude Code**: liest zusätzlich `CLAUDE.md` (Projekt-Kontext +
  v10-Invarianten). Bei Widerspruch gilt die normative Kette aus §1.
- **GitHub Copilot**: nutzt `.github/copilot-instructions.md` automatisch
  (GitHub-Konvention) — dieselbe normative Spitze wie §1.
- **Codex, Cursor und andere**: diese Datei ist der Einstieg; dann wie §1 routen.
