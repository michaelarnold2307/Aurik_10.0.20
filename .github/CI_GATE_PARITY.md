# CI-Parität der Pre-Commit-Gates (N2, §III.16 (copilot-instructions.md))

> Ein Gate, das nur lokal läuft, ist keine Norm — wer `--no-verify`, `SKIP=<hook>` oder einen Worktree ohne installierte
> Hooks nutzt, umgeht es unbemerkt. Befund 2026-12-04: von 54 Gate-Hooks lief nur eine Handvoll in CI. Jedes Gate hat
> deshalb hier genau eine Zeile; `python scripts/ci_gate_parity_check.py --check` prüft sie gegen
> `.pre-commit-config.yaml` und die Workflows (Pre-Commit-Hook `aurik-ci-gate-parity`, CI-Job `hook-parity`).

## Tiers

| Tier | Bedeutung | Ausführung |
|---|---|---|
| ci-lite | schnell (≲ 90 s je Gate, gemessen in CI-ähnlicher Umgebung) — jeder Push und jede PR | `runner` = `scripts/ci_gate_parity_check.py --run --tier ci-lite` (Hook-Befehl, Dateiauswahl wie Pre-Commit); `direkt:<workflow>` = der Workflow ruft das Gate-Skript selbst auf |
| nightly | langsam — täglich (`nightly-quality.yml`) | `runner` = `scripts/ci_gate_parity_check.py --run --tier nightly` |
| lokal | nicht in CI ausführbar — begründete Lücke, Anzahl nur sinkend (`MAX_LOKAL`) | `—` |

Notiz-Spalte: bei `runner` optionale CI-Zusatzargumente (beginnend mit `--`, z. B. `--all` für Gates, die lokal nur
den Index prüfen), sonst freier Hinweis. Bei `lokal` beginnt die Notiz mit einer Vokabel: `braucht-lokale-evidenz`
(Daten/Modelle nicht im Repo), `zu-schwer` (Laufzeit/Ressourcen), `git-lokal` (lokaler Git-Zustand),
`commit-stage` (nur im commit-msg-Stadium sinnvoll). Die `echo "ok"`-Platzhalter der Config sind keine Gates.

## Zeilen

| Hook-ID | Tier | Ausführung | Notiz |
|---|---|---|---|
| snyk-guard | ci-lite | direkt:ci-lite.yml | Job `snyk-guard` |
| no-production-stubs | ci-lite | direkt:ci-lite.yml | Job `normative-guard` |
| aurik-compliance | ci-lite | direkt:ci-lite.yml | Job `normative-guard` (R01–R22) |
| aurik-surgical-check | ci-lite | runner | — |
| aurik-denker-intelligence | ci-lite | runner | — |
| musical-goals-thresholds | ci-lite | runner | — |
| aurik-ruff-critical-static-gate | ci-lite | runner | — |
| aurik-verboten-linter | ci-lite | runner | — |
| aurik-spec-integration | ci-lite | runner | — |
| aurik-horordnung-calibration | ci-lite | runner | — |
| aurik-crossfire-guard | ci-lite | runner | — |
| aurik-type-ignore-order | ci-lite | runner | — |
| aurik-format-string-guard | ci-lite | runner | — |
| aurik-contract-validator | ci-lite | runner | — |
| aurik-import-breaking | ci-lite | runner | — |
| aurik-anti-regression | ci-lite | runner | — |
| aurik-drt-vertrag | ci-lite | runner | — |
| aurik-g188-wirkungskalibrierung | ci-lite | runner | — |
| aurik-sys-executable-guard | ci-lite | runner | — |
| aurik-version-consistency | ci-lite | runner | zwei Hooks mit dieser ID |
| aurik-static-value-guard | ci-lite | runner | — |
| aurik-language-guard | ci-lite | runner | --all |
| aurik-perceptual-guard | ci-lite | runner | — |
| aurik-import-shadow-guard | ci-lite | runner | — |
| aurik-closed-loop-guard | ci-lite | runner | — |
| aurik-reproducibility-guard | ci-lite | runner | — |
| aurik-sota-guard | ci-lite | runner | — |
| aurik-coverage-gate | ci-lite | direkt:ci-lite.yml | Job `coverage-gate` |
| aurik-id-registry | ci-lite | runner | Gesamtbaum, `--strict` |
| aurik-defect-coverage | ci-lite | runner | — |
| aurik-genre-single-source | ci-lite | runner | — |
| aurik-ear-parity | ci-lite | runner | — |
| gebote-verifier | ci-lite | runner | — |
| aurik-file-lifecycle | ci-lite | runner | --all |
| aurik-version-guard | ci-lite | runner | braucht die volle Git-Historie (`fetch-depth: 0`) |
| aurik-utf8-hygiene | ci-lite | runner | — |
| aurik-symbol-duplicates | ci-lite | runner | — |
| aurik-model-wiring | ci-lite | runner | — |
| aurik-zielformel-check | ci-lite | runner | — |
| aurik-wohlklang-system-gate | ci-lite | runner | nur getrackte Evidenz (N9) |
| aurik-ci-gate-parity | ci-lite | runner | prüft dieses Ledger |
| aurik-doc-consistency | ci-lite | runner | Dokumentzahlen, tote Links (N12) |
| aurik-spec-drift | ci-lite | runner | Baseline-Pflicht (N12); `--update` nach bewusster Änderung |
| aurik-ratchets | ci-lite | runner | ≈ 70 s; Schuldenbestand nur sinkend (N6/N10/N11/N12) |
| aurik-bug-prevention | nightly | runner | — |
| aurik-code-weakness | nightly | runner | ci-lite hat den schnellen Produktionsbaum-Test |
| aurik-calibration-guard | nightly | runner | — |
| aurik-blindtest-metrics | nightly | runner | — |
| aurik-mypy-real-bug-gate | nightly | runner | ci-lite hat zusätzlich den `type-gate` |
| aurik-flag-wirkung-gate | nightly | runner | — |
| aurik-repo-graph-check | nightly | runner | — |
| aurik-layout-invariant | nightly | runner | — |
| aurik-wettbewerbs-paritaet | lokal | — | braucht-lokale-evidenz: `data/…`-Belege sind nicht im Repo |
| aurik-sota-deficit-gate | lokal | — | braucht-lokale-evidenz: Register-Belege auf git-ignorierte Modell-Gewichte (z. B. D-K2-3 `models/vocos_48khz/…onnx`); CI-fähiger Modus „nur getrackte Belege“ offen (D-K4-17) |
| aurik-wohlklang-gate | lokal | — | braucht-lokale-evidenz: zitierte `models/`-/`output_audio/`-Pfade fehlen in CI |
| aurik-unit-smoke | lokal | — | zu-schwer: tests/unit unter ML-Laufzeit; CI fährt gezielte Testlisten |
| aurik-stash-drift-guard | lokal | — | git-lokal: prüft den lokalen Stash |
| conventional-commit-msg | lokal | — | commit-stage: nur das commit-msg-Stadium sieht die Nachricht |
| aurik-commit-msg-contract | lokal | — | commit-stage: SKIP-Begründung/Abnahme-Tier stehen in der Nachricht |

## Regeln

1. Neuer Gate-Hook ⇒ Zeile hier im selben Commit (der `--check` bricht sonst).
2. `lokal` ist die Ausnahme: jede Zeile braucht eine Vokabel-Begründung; die Anzahl darf nur sinken
   (`MAX_LOKAL` in `scripts/ci_gate_parity_check.py`, Pin: `tests/unit/test_ci_gate_parity_check.py`).
3. Ein Gate, das nur den Git-Index prüft (staged), läuft in CI mit einem Gesamtbaum-Argument (Notiz `--all`) — sonst
   wäre es dort wirkungslos.
4. `SKIP=<hook>` beim Commit ist nur mit begründeter Zeile im Commit-Text zulässig (AGENTS.md §2); CI holt jedes
   `ci-lite`-/`nightly`-Gate nach.
