# Norm-Runde N1–N12 — Umsetzung (2026-12-05)

Auftrag (2026-12-04, Rückfrage beantwortet): alle zwölf Norm-/Spec-Vorschläge N1–N12 aus
`2026-12-04_sota_pfad_inventur_runde2.md` (Abschnitt 6) mit Umfang „voll“ — Norm-Text + Gates/Tests +
Evidenzbericht (`docs/reports/spec_evidence/2026-12-05_norm_n1_n12.md`). Branch `dev/norm-n1-n12-20261205`
(Basis `main` 559dfcf8, rebased), Abnahme-Tier 0: nichts klangwirksam, kein Version-Bump, keine System-Abnahme.

## 1. Ergebnis in Kürze

| N | Maßnahme | Durchsetzung / Beleg |
| --- | --- | --- |
| N1 | EINE Produktionspfad-Liste `scripts/gate_roots.py` (`backend/` als Ganzes + importabgeschlossene Extras); Scanner, Audit, Compliance, Ratchets, Commit-Vertrag leiten daraus ab; Gate-Abdeckung wird auf **Dateiebene** gemessen | `tests/normative/test_gate_scope_covers_production_roots.py` (`KNOWN_GAPS` nur schrumpfend, Importabschluss, Klassifikation aller Top-Level-Verzeichnisse); Hooks ruff-critical/verboten-linter/type-ignore-order/compliance auf den vollen Pfad ausgedehnt |
| N2 | CI-Parität: Ledger je Gate-Hook + Runner, der die Hook-Befehle in CI ausführt | `.github/CI_GATE_PARITY.md`, `scripts/ci_gate_parity_check.py`, Hook `aurik-ci-gate-parity`, CI-Job `hook-parity`, Nightly-Schritt |
| N3 | §V5 präzisiert: Geltung auf jedes hörbare Integer-Signal, geschlossene Ausnahme-Kategorien `# v5-exempt`, Ritual-Kommentare verboten | Scanner-Regel `ritual_dither_comment`, 37 Stellen umgestellt, Scanner-Vollscan 0 HIGH |
| N4 | Dither messbar abnehmen (Gain ≥ 0,9, ATH ≤ TPDF + 0,5 dB, deterministisch) | `scripts/dither_abnahme_messung.py --abnahme`, Pin `test_dither_abnahme_status.py`, Spec 04 + §III.8 |
| N5 | §V6-Handler-Regel (`# log-level:`, `# no-log:`), AST-Ratchet | `scripts/ratchet_baselines.py` (`v6_pegel`), Scanner-Hilfsfunktion; R22 der Parallel-Session ergänzt nur das Wort |
| N6 | §G5: Notbremsen-Konstante `EMERGENCY_AVAILABLE_GB` + Marker, Seed-Pflicht (input-abgeleiteter Dither-Seed), Ratchets | `test_live_ram_notfall_marker.py`, `test_deterministic_dither_seeds.py`, Ratchets `live_ram`/`unseeded_rng` |
| N7 | §G15 Abnahme-Tier 0/1 (Warnstufe) + SKIP-Begründungspflicht | commit-msg-Hook `scripts/commit_msg_contract.py` |
| N8 | Build-Identität (Version + Commit + Dirty) | `scripts/build_identity.py`, Dither-Messung trägt sie; Belegschreiber der Kampagne: D-K4-16 |
| N9 | Parallelbetrieb: Gates lesen nur getrackte Evidenz; Vergleichsläufe per Manifest | `scripts/wohlklang_system_gate.py`, `docs/reports/current/wohlklang_sweep_vergleichslaeufe.txt`, AGENTS.md |
| N10 | `type: ignore`-Politik (Code + Begründung) | Ratchet `type_ignore` |
| N11 | Bridge: eindeutig definiert, mind. ein Aufrufer | Ratchet `bridge` |
| N12 | Dokumentzahlen (R01–R22), tote Links, Spec-Drift-`--update`, Tests ohne Prüfung | Hooks `aurik-doc-consistency`/`aurik-spec-drift`/`aurik-ratchets`, `docs/INDEX.md` bereinigt |

## 2. Abstimmung mit der parallel gelandeten Umsetzung

Zwischen Auftrag und Landung hat die zweite Session auf `main` mehrere derselben Register-Posten selbst
geschlossen. Eine Quelle je Konzept (§G9 (copilot-instructions.md)) war die Leitlinie; Doppelungen wurden
zusammengeführt, nichts wurde überschrieben, was dort bereits trägt.

| Posten | Dort gelandet | Befund (gemessen) | Entscheidung hier |
| --- | --- | --- | --- |
| D-K4-13 / N1 | `scripts/gate_roots.py` + Substring-Test (f228ee0b) | **Regress:** `compliance_check.DEFAULT_SRC_DIRS` von `backend` auf `backend/{core,api,ml,semantic}` verengt — **33 Produktionsdateien** (`backend/file_import.py`, `backend/exporter.py`, `backend/ethics_engine.py`, `backend/lyrics_guided/` …) ungeprüft; der Substring-Test merkte es nicht | EIN Modul (`gate_roots.py`, ihr Name bleibt) um API/Extras erweitert, `backend/` wieder als Ganzes, Meta-Test auf Dateiebene; der alte Test prüft jetzt den echten Scope. Der volle Scope deckte einen echten R02-Fund auf (`batch_processor.py:665`, `sf.read` → kanonischer Loader) |
| D-K3-139 / N5 | Pegel-Klassen-Text + R22 (01d44ce7) | R22 meldet das **Wort** „fallback“ im Code (Warnstufe) — prüft kein Logging; 357 Fallback-Handler melden nur debug/info | Text zusammengeführt (Handler-Regel ergänzt), AST-Ratchet als eigentliche Durchsetzung |
| D-K3-136 / N6 | konstanter Seed 42 für Dither-Rauschen (033d4dc7) | deterministisch, aber identisches Rauschmuster in jedem Export; die 72 Live-RAM-Lesestellen blieben ohne Marker/Ratchet; die Aussage „durch Last-Unabhängigkeit des Ergebnisses gedeckt“ widerlegt der MuQ-Beleg | input-abgeleiteter Seed (`deterministic_audio_seed`, derselbe Kern wie Export), Marker `# NOTFALL:`, Ratchets |
| D-K3-140 / N10/N12 | 6 Test-Assertions (f430ad0c) | Ratchet-Pflicht des Registers nicht umgesetzt; die 136 Typ-Fixes (945b06c9) ergänzten begründungslose `# type: ignore` (netto +42 gegenüber der ersten Messung) | Ratchets mit aktueller Baseline |
| D-K3-137 | mypy-Gate erweitert (945b06c9) | 21 mypy-Fehler in 4 `backend/`-Einheiten bleiben außerhalb; `backend/aurik_models` fällt durch die pyproject-Regex `models/` aus dem Lauf | drei saubere Einheiten ergänzt; Rest als `KNOWN_GAPS` (D-K4-15) |
| D-K3-138 | Bridge-Re-Exports (a36f2b8c) | Duplikate 51 → 34, Orphans 5 | Ratchet `bridge` mit aktueller Baseline |

## 3. Messzahlen (Baselines, `tests/normative/ratchet_baselines.json`)

| Ratchet | Bestand |
| --- | --- |
| `live_ram` (§G5) | 70 Lesestellen in 23 Dateien |
| `unseeded_rng` (§G5) | **0** |
| `type_ignore` ohne Begründung / `[misc]` | 3934 in 737 Dateien / 177 |
| `v6_pegel` | 357 Handler in 139 Dateien |
| `vacuous_tests` | 118 Tests ohne Prüfung (62 Dateien), 11 `assert True` (10 Dateien) |
| `bridge` | 70 öffentliche Funktionen, 34 doppelt, 5 verwaist |

Gate-Abdeckung (Einheiten ohne Prüfung, `KNOWN_GAPS`): `aurik-bug-prevention` (nur backend/core, plugins, Aurik10,
denker), `aurik-mypy-real-bug-gate` (backend/(Dateien), audio_analysis, aurik_models, policy, batch_processor.py),
`aurik-language-guard`, `aurik-symbol-duplicates`, `aurik-wohlklang-gate`, `aurik-layout-invariant`,
`no-production-stubs` (siehe Test); geschlossen in diesem Lauf: ruff-critical, verboten-linter, type-ignore-order,
compliance.

CI-Ledger: 59 Gate-Hooks — 44 `ci-lite` (40 Runner, 4 direkt), 8 `nightly`, 7 `lokal` (Ratchet `MAX_LOKAL`).

## 4. Offen / bewusst nicht umgesetzt

- **D-K3-151:** Abbau der Ratchet-Restschulden (Register).
- **D-K4-15:** Gate-Abdeckungs-Restlücken, 21 mypy-Fehler, pyproject-Regex `models/`.
- **D-K4-16:** Build-Identität in den Beleg-Schreibern der laufenden B3-/Sweep-Kampagne — nicht angefasst, solange die
  Kampagne Belege schreibt.
- **D-K4-17:** CI-Parität: 7 Gates nur lokal (Evidenz-/Modell-Abhängigkeit, Last, Git-Zustand — darunter
  `aurik-sota-deficit-gate`, dessen Beleg D-K2-3 ein git-ignoriertes Modell-Gewicht ist); Laufzeiten auf
  GitHub-Runnern ungemessen.
- **Dither-Kern:** Der Produktions-Kern verfehlt weiterhin das Gain-Kriterium (0,57). Der research-only-Kern der
  Parallel-Session (`apply_powr_dither_feedback`) ist noch nicht committet; ein Swap bleibt §4/Hör-Gate. Beim Landen
  muss seine Generator-Konstruktion einen Seed tragen (Ratchet `unseeded_rng` = 0).
- **Typ-Fixes:** die 21 mypy-Fehler außerhalb des Scopes (13 var-annotated, 5 attr-defined, 2 no-any-return,
  1 assignment) sind reine Typkosmetik und wurden nicht in dieses Paket gezogen.

## 5. Verifikation

Sauberer Checkout (ohne Overlay) mit CI-ähnlicher venv (Python 3.10.12, numpy 1.26.4, scipy 1.15.3, ruff 0.16.7,
mypy 2.1.0, pyyaml) — dieselben Befehle wie in den Workflows:

| Prüfung | Ergebnis |
| --- | --- |
| `ci_gate_parity_check.py --run --tier ci-lite` (Job `hook-parity`) | 40 Gates grün (die erste Emulation fand zwei Rotstände — Gesamtbaum-ID-Zitate und `aurik-sota-deficit-gate` — beide behoben bzw. als `lokal` geführt) |
| `ci_gate_parity_check.py --run --tier nightly` | 8/8 Gates grün (code-weakness 91 s, calibration-guard 94 s, mypy-real-bug 42 s) |
| Jobs `normative-guard` (5 Schritte), `determinism-gate`, `evaluation-gate`, `lint-gate`, `coverage-gate` | grün (Determinismus 62 Tests, Norm-Schritt 90 Tests in 18 s) |
| Job `type-gate` (`mypy --config-file pyproject.toml backend/core backend/api plugins Aurik10 cli`) | **0 Fehler in 1289 Dateien** — auf `main` war er rot (5 Fehler: `powr_dither.quantize_to_int`, `train_witness_*`) |
| Regression (9342 Tests aus `tests/unit` + `tests/normative`, nach Modulbezug gewählt) | ohne Befund; zwei Umgebungsartefakte (`AURIK_FORCE_CPU=1` bricht die Whisper-Geräte-Tests, Worktree-Name bricht `test_model_zoo_activation`), ein Zeitüberschreitungs-Artefakt (Golden-Gate, 400 s unter Last, grün mit 900-s-Limit) |
| Hooks auf dem finalen Commit | siehe Commit-Log (alle Pre-Commit-Gates, kein `SKIP`) |

Nebenbefunde dieses Laufs (behoben): der Quelltext-Pin des Export-Workflows (`test_canonical_contract_drift_gate`)
suchte den mit D-K3-135 entfernten Schreibpfad; `hoer_verdikt_sticky_shed_residue.json` (Beleg von D-K3-120) lag nur
ungetrackt im Hauptbaum.

## 6. Reproduktion

```bash
python scripts/ci_gate_parity_check.py --check
python scripts/ci_gate_parity_check.py --run --tier ci-lite        # was CI ausführt
python scripts/ratchet_baselines.py --check                        # --write nur nach Abbau
python -m pytest tests/normative/test_gate_scope_covers_production_roots.py tests/normative/test_ratchets.py
python scripts/dither_abnahme_messung.py --seconds 20 --abnahme
```

## 7. Reibungs-Check (§G15 (copilot-instructions.md))

Geprüft: Rollback-Zähler (keine Signalpfad-Änderung), Last-Unabhängigkeit §G5 (Notbremse nur über
`EMERGENCY_AVAILABLE_GB`, keine neue Live-RAM-Lesestelle), Lauf-Unabhängigkeit (Dither-Seed input-abgeleitet,
bit-identisch bei gleichem Input — `test_deterministic_dither_seeds.py`), Song-Isolation (keine neuen Zustände),
Parallelbetrieb (Rebase auf 559dfcf8, Konflikte nur in Kommentarzeilen und im Dither-Block von
`production_enhancements.py`).
