# SOTA-Pfad-Inventur 2026-12-04 — Runde 2 und Norm-Vorschläge

> **Aufträge (User):** (2) „Gibt es weitere Pfade, die noch nicht SOTA sind und sich ohne Konflikte mit der
> parallelen Session autonom beheben und auf SOTA bringen lassen?“ — (3) „Sind auf Grundlage Deiner Erkenntnisse
> Verschärfungen oder Anpassungen der Vorgaben und Specs erforderlich, um Aurik dem Ziel noch näher zu bringen und
> Regressionen zu verhindern?“
> **Maßstab:** wie Runde 1 (`docs/reports/current/2026-12-03_sota_pfad_inventur.md`): SOTA-Definition je Pfad
> (`.github/WETTBEWERBS_PARITAET.md`) plus Alle-Pfade-Pflicht — jeder Produktionspfad trägt Beleg **oder** eine offene
> K0–K4-Zeile.

## 1. Abgrenzung — nicht angefasst

Parallel laufen die B3-Re-Messung (`scripts/b3_stufenmessung.py`, `scripts/b3_adaptive_strength.py`, Load 30–55)
und eine zweite Session, die direkt auf `main` committet (R21 `eeac0191`, D-K3-130 `00f178de`/`c58fa732`). Deshalb:
nur bit-identische, Governance-, Logging- und Test-Änderungen, alle Edits in einem isolierten `git worktree`.
**Ausgespart:** D-K3-128/129/130 und D-K4-12 (Eigentum der zweiten Session), `scripts/compliance_check.py`, die 18
`_noverlap`-Dateien, `AGENTS.md` (hash-gepinnt, Zahl „R01–R20“ → N12), `docs/INDEX.md`, jede klangwirksame
Änderung am Export-Pfad, kein Flag-Flip, keine Version (Patch 10.14.1 bleibt bis zum Kampagnen-Ende aufgeschoben).

## 2. Befund

| Pfad-Typ | Universum | Prüfung | Befund | Status |
| --- | --- | --- | --- | --- |
| §V6 Silent-Failure-Audit | 6 Produktionswurzeln, 5267 `except`-Blöcke | `scripts/audit_exception_logging.py` | bisher nur `backend/`+`denker/`; **12 stille Handler** in `plugins/`/`Aurik10/`; bare `except:` ungeprüft | **geschlossen** (D-K3-131) |
| §V6 Fallback-Scanner | dieselben Wurzeln | `audit/code_weakness_scanner.py` | Regeln liefen nur auf `backend/`+`denker/`; außerhalb **54 Fallback-Funde** (darunter AudioLDM2-Rausch-Ersatz, Demucs „Mix als Stems“, MIIPHER-Passthrough, die drei CRNN-Challenger) | **geschlossen** (D-K3-131) |
| §V5 Dither | 13 Scanner-Funde | Kontext-Prüfung | 10 Diagnose-Dumps, 3 Fehlalarme; **36 Ritual-Kommentare** „Dither applied at export level“ auch an Hörpfaden | **geschlossen** (D-K3-132) |
| Hörbare 16-bit-Ausgaben | GUI-A/B-Snapshots, Live-Vorschau | Code-Lesung | nackt auf int16 abgeschnitten | **geschlossen** (D-K3-132) |
| Bridge-Vertrag | 87 öffentliche Funktionen | Aufrufer-/Duplikat-Zählung | `get_live_preview` lieferte **immer `None`** (Dict-Vertrag verletzt, per `type: ignore` verdeckt) | **geschlossen** (D-K3-133); Duplikate/Verwaiste **offen** (D-K3-138) |
| Dither-Kerne | 2 „POW-r Type 3“-Implementierungen | Messung (Abschnitt 4) | keine erfüllt die §III.8-Zusage; kein Messgate | **offen** (D-K3-134) |
| Export-Schreiber | 3 Funktionen `export_audio` + GUI-Ersatz | Code-Lesung | nur der Primärpfad mit Dither und CD-Rauschprofil | **offen** (D-K3-135) |
| §G5 Last-Unabhängigkeit | 72 Lesestellen, 24 Dateien | grep + Block-Prüfung | rund 25 Live-RAM-/Swap-Entscheidungen; ungeseedete Generatoren | **offen** (D-K3-136) |
| Typ-Gate | `denker/`, `forensics/`, weitere `backend/`-Pakete | mypy-Stichprobe | **127 Fehler** außerhalb des Gate-Scopes | **offen** (D-K3-137) |
| §V6-Pegel | 5 GPU-Kerne + Plugin-Aufrufer | Code-Lesung | Torch→ONNX-Fallbacks nur `debug` | **in-arbeit** (D-K3-139) |
| Test-/Typ-Güte | `tests/`, Produktionswurzeln | AST-Zählung | 118 Tests ohne erkennbare Prüfung, 17 `assert True`; 4111 `type: ignore` (3784 ohne Grund) | **offen** (D-K3-140) |
| Gate-Abdeckung | 7 Hooks, 4 Workflows | Hook-Filter/Workflow-Lesung | sieben Wurzel-Mengen; Gate-Skripte nicht in CI | **offen** (D-K4-13), teils geschlossen |

## 3. In dieser Runde geschlossen

**D-K3-131 — §V5/§V6 auf allen Produktionswurzeln.** Scanner und Audit decken `backend/`, `denker/`, `plugins/`,
`Aurik10/`, `cli/`, `forensics/` ab; Fassaden-Logger (`_warn_once`, `_activate_fallback`) und Weitergabe der
Exception zählen als Protokoll, die begründete Ausnahme heißt `# no-log: <Grund>` (Grund Pflicht). 12 stille
Handler und 54 Fallback-Funde sind behoben: Degradierungen loggen `warning` mit Ersatzpfad (u. a. AudioLDM2,
Demucs, MIIPHER-DiT, BigVGAN, BANQUET, Lyrics-Transkriptor, Apollo-Phase-0, die drei CRNN-Challenger), Best-Effort
loggt `debug`. Hook `aurik-code-weakness` blockt jetzt ab HIGH (vorher nur CRITICAL); `ci-lite` führt die drei
Gate-Tests aus. **Beleg:** Vollscan Exit 0 (6 LOW), Audit 0 silent,
`tests/normative/test_v5_v6_production_tree_clean.py` (ast-Baumscan ≈ 20 s). **Mess-Bezug:** die drei
CRNN-Challenger sind exakt die laufenden B3-Stufen M4-Defekt/-Loudness/-ERA; ihr stiller Baseline-Fallback war das
Mess-Artefakt-Muster von D-K3-85/90/91 („AN/AUS vergleicht den Pfad mit sich selbst“) — künftige Belege sind
damit belastbarer (nur Logging, bit-identisch).

**D-K3-132 — hörbare 16-bit-Ausgaben mit Dither.** `backend/core/dsp/powr_dither.py::quantize_to_int` (vorher
ohne Aufrufer, ungeseedet, abschneidend) ist jetzt der kanonische Quantisierer für Nicht-Export-Hörpfade: gleicher
POW-r-Kern wie der `AudioExporter`, Audio-Hash-Seed (deterministisch), gerundet. A/B-Snapshots und Live-Vorschau
nutzen ihn; zehn Diagnose-Dumps und die Vorschau-Zwischendatei schreiben 32-bit Float (kein Hörpfad). Die
Ritual-Kommentare sind an Hörpfaden entfernt, an Masken-/Index-Casts präzisiert.

**D-K3-133 — `get_live_preview`.** Der Dict-Vertrag von `load_audio_file` wird bedient (None-Prüfung,
`["audio"]`/`["sr"]`), das veraltete Ignore entfällt; Pin-Test für `bridge` und `bridge_audio` (Red-Check: der alte
Code lieferte `None`).

**Begleitänderungen.** §G4 (copilot-instructions.md): der Ausfall des Pflicht-CD-Rauschprofils wird in
`backend/exporter.py` und `backend/core/audio_exporter.py` als `warning` protokolliert (vorher `debug` bzw. stilles
`except ImportError: pass`). Drei Torch→ONNX-Laufzeit-Handler (`fcpe_plugin`, `lyrics_transcriber_plugin`,
`muq_mulan_plugin`) loggen `warning` (D-K3-139). Messwerkzeug
`scripts/dither_abnahme_messung.py` (report-only) mit Pin-Test.

## 4. Dither-Messung (reproduzierbar: `python scripts/dither_abnahme_messung.py`)

Messaufbau: 16 bit, 48 kHz, 20 s, Musik-Surrogat ≈ −50 dBFS (drei Töne + leises Rauschen), feste Seeds. Fehler =
Ausgang − Eingang nach Rundung wie libsndfile; A-Bewertung nach IEC 61672, ATH als Terhardt-Näherung (**eigene
Näherung** — relative Vergleiche, kein Hörurteil). Kleinsignal-Gain: 0,3-LSB-Sinus bei 1 kHz (1,0 = linear).

| Kern | Fehler-RMS dBFS | A vs. TPDF | ATH vs. TPDF | Gain 0,3 LSB |
| --- | --- | --- | --- | --- |
| TPDF + Rundung (Referenz) | −96,3 | 0,0 | 0,0 | 1,00 |
| nur Rundung (kein Dither) | −101,1 | −4,8 | −4,8 | 0,00 |
| `powr_dither.apply_powr_dither` (**Primärpfad `AudioExporter`**) | −98,8 | −3,3 | −4,0 | **0,57** |
| `backend/exporter.py::apply_dither` (FIR; kein Produktions-Aufrufer) | −79,7 | +4,6 | +0,1 | 1,00 |

**Lesart.** (a) Der Primärpfad ist leiser als TPDF, linearisiert aber Sub-LSB-Anteile nur zu 57 % (−5 dB): sein
Rauschvorteil stammt aus **abgeschwächtem Dither** (Faktor 0,3…1,0 je Band), nicht aus Noise-Shaping des
Quantisierungsfehlers — es gibt keine Fehlerrückkopplung. (b) Die FIR-Variante wendet die neun Koeffizienten
feed-forward auf den Dither an (Σc² = 68,2 ⇒ +18,3 dB Leistung, +11 dB bei 10–20 kHz, Spitze 12,9 LSB): volle
Linearisierung, aber 17 dB lauter als TPDF; ATH-gewichtet nur deshalb gleichauf, weil die Leistung über 10 kHz liegt.
(c) §III.8 (copilot-instructions.md) verspricht „24-bit: ≥ 14 dB unter TPDF“; die Moduldoku nennt −14 dB im
2–5-kHz-Band, das eigene `compute_noise_floor_reduction()` meldet dort 8,9 dB. Die Tests prüfen nur
Obergrenzen („< 2 LSB“, „< 32 LSB“). (d) Die Tests von `backend/exporter.py` pinnen damit einen Pfad, den kein Produktions-Export nutzt. **Konsequenz:** kein Eingriff in den Primär-Dither in dieser Runde (klangwirksam ⇒ §4/Hör-Gate) —
gebucht als D-K3-134/135, Norm-Vorschlag N4.

## 5. Offen gebucht

D-K3-134 (Dither-Kerne), D-K3-135 (Export-Schreiber), D-K3-136 (§G5 Live-RAM/Seeds), D-K3-137 (mypy-Scope),
D-K3-138 (Bridge-Duplikate), D-K3-139 (§V6-Pegel, in-arbeit), D-K3-140 (Test-/Typ-Güte), D-K4-13 (Gate-Abdeckung).
Nicht autonom und unverändert: Panel-/Hör-Sign-off-Zeilen aus Runde 1 (Klasse B), die Zeilen der laufenden
Kampagnen (Klasse A).

## 6. Norm-/Spec-Vorschläge N1–N12 (Antwort auf Auftrag 3)

**Befund vorab:** Die *inhaltlichen* Normen — Zielformel, Hörordnung Ebene 1–4, ML-Domänen-Registry, die Gebote und
Verbote selbst — haben keinen Widerspruch erzeugt. Alle Funde dieser und der letzten Runde sind
**Durchsetzungs-, Präzisions- und Nachweislücken**: Regeln, die nur auf einem Teilbaum prüfen, interpretationsoffene
Wortlaute und Behauptungen ohne Messgate. Deshalb: Schärfen und Präzisieren, **keine** neuen §G-/§V-Nummern (die
ID-Kollisions-Karte zeigt, dass ID-Inflation selbst ein Regressionsrisiko ist) — jeweils an einen bestehenden
Paragraphen binden.

| # | Prio | Änderung | Beleg | Wortlaut-Kern | Durchsetzung |
| --- | --- | --- | --- | --- | --- |
| N1 | P1 | **Kanonische Produktionswurzeln + Gate-Abdeckungs-Pflicht** (§III.14 (copilot-instructions.md) definiert „Produktionspfad“ nur lokal) | sieben Gates, sieben Wurzel-Mengen (compliance-Filter mit `core`/`dsp`, compliance-`DEFAULT_SRC_DIRS` ohne `cli`/`forensics`, ruff-critical mit `scripts`, Linter/mypy-Filter ohne `denker`, bug-prevention nur `backend/core`, mypy-Targets, Scanner/Audit nur `backend`+`denker`); 54+12+13 Funde und 127 mypy-Fehler außerhalb | „Produktionspfad = `backend/`, `denker/`, `plugins/`, `Aurik10/`, `cli/`, `forensics/` (eine Quelle `scripts/production_roots.py`). Jedes fail-closed Gate deckt die Menge ab oder führt die Lücke als K4-Zeile.“ | Meta-Test liest Hook-Filter und Gate-Ziele; `AGENTS.md` §2 verweist |
| N2 | P1 | **CI-Parität — „main bleibt grün“** | Weakness-Scan, VERBOTEN-Linter, `sota_deficit_gate`, ID-/File-Registry-Check, `check_doc_consistency`, mypy-Real-Bug-Gate liefen in keinem Workflow; HEAD war am 2026-12-03 rot (mypy 2 Fehler, ID-Registry R2); Hooks sind datei-getriggert | „Jedes fail-closed Pre-Commit-Gate läuft auch in CI (`ci-lite` = schnelle Teilmenge, nightly = `pre-commit run --all-files`). `SKIP=` nur mit Begründung im Commit und Folge-Zeile im Register; ein roter HEAD blockiert Feature-Commits.“ | Workflow-Job + `scripts/ci_gate_parity_check.py` (Hooks ⊆ Workflows ∪ Ausnahmeliste) |
| N3 | P1 | **§V5 (copilot-instructions.md) präzisieren** | 10 Dumps, GUI-Snippets, Live-Vorschau, 36 Ritual-Kommentare; Rest-Schreiber (D-K3-135) | „Geltung: jede hörbare oder in die Signalkette zurückfließende Quantisierung. Ausnahmen nur über geschlossene Kategorien (`index`, `maske`, `hash`, `analyse`) mit Grund. Der Kommentar ‚Dither applied at export level‘ ist verboten. Interne Zwischen-/Diagnose-Dateien: 32-bit Float. Ein Quantisierer für Nicht-Export-Hörpfade, ein Export-Kern (§G9 (copilot-instructions.md)).“ | Scanner-Regel (Marker) + `test_v5_v6_production_tree_clean` |
| N4 | P1 | **Dither messbar abnehmen** (§V5 (copilot-instructions.md), §III.8) | Abschnitt 4: Gain 0,57 bzw. +18 dB Rauschleistung; „≥ 14 dB“ ungemessen | „Dither-Abnahme je Kern: (i) Kleinsignal-Gain ≥ 0,9 bei 0,3 LSB; (ii) ATH-gewichtetes Gesamtrauschen ≤ TPDF; (iii) deterministisch; (iv) EIN Kern für Export und Vorschau. Die §III.8-Aussage gilt nur mit dieser Messung, sonst streichen.“ | `scripts/dither_abnahme_messung.py` → Messgate; Kernwechsel klangwirksam ⇒ §4/Hör-Gate |
| N5 | P1 | **§V6 (copilot-instructions.md) in Pegel-Klassen fassen** | 12 stille Handler, 54 Fassaden-Funde; Torch→ONNX nur `debug` (D-K3-139); §G4-Skip nur `debug`; Challenger→Baseline verfälscht A/B | „(1) Degradierung oder Skip einer Pflicht-Funktion (auch Torch→ONNX, CD-Rauschprofil, Challenger→Baseline) = `warning` mit Grund und Ersatzpfad; (2) Best-Effort/Probe = `debug` mit Grund; (3) Sanitizer/Cache-Miss ohne Qualitätswirkung = `# no-log: <Grund>`; (4) ein Kommentar ersetzt kein Log.“ | Scanner-Pegelregel (heute zählt `debug` als protokolliert) |
| N6 | P1 | **§G5 (copilot-instructions.md) Last-Unabhängigkeit härten** | 72 Lesestellen/24 Dateien, rund 25 Entscheidungen (`phase_03_denoise` `>= 8.0` GB schaltet die BS-RoFormer-Separation); der Heavy-Load-Guard von `ml_memory_budget` (Modelle ab 1,0 GB, Swap 45 %/70 % plus Paging/knapper RAM) ließ am 2026-12-04 den MuQ-Witness-Test lastabhängig scheitern; ungeseedete Generatoren | „Live-RAM/Swap nur als Notbremse: eine Konstante (`EMERGENCY_AVAILABLE_GB`) und Marker `# NOTFALL: <Grund>`; jede andere Live-Entscheidung im Verarbeitungspfad ist ein Verstoß. Generatoren im Verarbeitungspfad brauchen einen Seed als Pflichtparameter.“ | Inventar-Ratchet-Test; Regel R22 in `compliance_check.py` (nach Abschluss der R21-Arbeit der zweiten Session) |
| N7 | P2 | **§G15 (copilot-instructions.md) Abnahme-Tiers** | „System-Abnahme vor Modul-Abnahme“ kennt keine Abstufung: Hygiene-Arbeit wird blockiert oder mit Hook-Auslassung gelandet (4 Commits mit `SKIP=aurik-unit-smoke`) | „Tier 0 (bit-identisch: Logging, Typing, Doku, Tests, Gate-Skripte): Modul-/Gate-Tests + Beleg der Bit-Identität. Tier 1 (klangwirksam): System-Abnahme (Rollback-Zähler, B1≡B2, Never-worsen). Der Commit deklariert den Tier.“ | Commit-Vorlage + Prüfung im `commit-msg`-Hook |
| N8 | P2 | **Build-Identität in Belegen** (§G5 (copilot-instructions.md), §v10.802) | „gleiche Version ⇒ gleicher Output“ ist ohne Build-ID nicht prüfbar: mehrere Code-Commits ohne Bump, Kampagnenbelege tragen 10.14.0 | „Jeder Beleg trägt Commit-Hash und dirty-Flag neben `version.py`; verglichen wird nur bei gleichem Hash.“ | gemeinsamer Helper in den Beleg-Schreibern |
| N9 | P2 | **Parallelbetrieb in `AGENTS.md`** | `c32f78ca` nahm einen fremd gestagten Index mit; `aurik-wohlklang-system-gate` las ungetrackte WIP-Evidenz (rot im Hauptbaum, grün auf getrackter) | „Ein Worktree je Agent; Gates lesen nur getrackte Evidenz (`git ls-files`), gewählt nach Commit statt Dateiname; kein Commit über einen fremd gestagten Index.“ | Gate-Änderung + Abschnitt in `AGENTS.md` |
| N10 | P2 | **`type: ignore`-Politik** | 4111 Ignores (3784 ohne Grund, 118 `[misc]`); der `get_live_preview`-Defekt war so verdeckt | „`# type: ignore[code]  # Grund` Pflicht; kein Ignore auf dem Ergebnis eines Aufrufs; Zahl ohne Grund nur sinkend; danach `warn_unused_ignores = true`.“ | Ratchet-Test |
| N11 | P2 | **Alle-Pfade-Pflicht auf die Bridge erweitern** (§G9 (copilot-instructions.md)) | 87 öffentliche Funktionen, 51 doppelt, 6 ohne Aufrufer/Test | „Jede öffentliche Bridge-Funktion hat genau eine Definition und einen Aufrufer oder Vertragstest, sonst eine Register-Zeile.“ | AST-Vergleich im Contract-Drift-Gate |
| N12 | P3 | **Dokumentzahlen maschinell, Test-Güte-Ratchet** | `AGENTS.md` „R01–R20“ (R21 existiert); `check_doc_consistency.py` nirgends verdrahtet (2 tote Links); 118 Tests ohne erkennbare Prüfung | „Regel-/Hook-Zahlen werden aus den Skripten erzeugt; Doku-Konsistenz und `spec_drift_check` als schneller Hook; Tests ohne Assertion nur sinkend.“ | Hook + Ratchet-Test |

**Verfahren.** Änderungen an `.github/copilot-instructions.md` und `.github/specs/` brauchen den Evidenzbericht
unter `docs/reports/spec_evidence/`, den ausgefüllten PR-Evidenzblock und die Maintainer-Freigabe
(`AGENTS.md` §4); „Regeländerung ⇒ Skript nachziehen“ (`AGENTS.md` §2): `compliance_check.py`,
`aurik_verboten_linter.py`, `gebote_verifier.py` haben ihre Regeln hartkodiert. N6 (R22) berührt
`scripts/compliance_check.py` — erst nach Abschluss der R21-Arbeit der zweiten Session. Nichts davon ist in dieser
Runde umgesetzt: die Vorschläge sind Entscheidungsgrundlage.

## 7. Reibungs-Check (§G15 (copilot-instructions.md))

| Kriterium | Beleg |
| --- | --- |
| Zielformel-Priorität | Schadensfreiheit zuerst: Pipeline- und Export-Pfad unverändert; Hörordnung Ebene 1–4 unberührt |
| Rollback-/Verletzungs-Zähler | unberührt (keine Ordnungs-/Enforcer-Logik, keine Phase geändert) |
| Never-worsen | einzige Verhaltensänderungen: gedithertes Snippet/Vorschau (vorher nackt abgeschnitten), `get_live_preview` liefert Daten, ML-Verfeinerungs-Ersatzpfad schreibt Float statt int16; Dumps sind 32-bit Float |
| §G5 Last-/Lauf-Unabhängigkeit | `quantize_to_int` deterministisch (Audio-Hash-Seed); keine neue Live-RAM-Entscheidung; Bestand inventarisiert (D-K3-136) |
| Stabilität B1≡B2 / Kanal-Deltas | nicht berührt |
| Reibung mit laufender Kampagne | Prozesse unberührt; Änderungen nur in Dateien ohne aktive Kampagnen-Edits |
| **System-Abnahme am Gesamtpfad** | **nicht gefahren** (würde die B3-Messung durch Last verfälschen); Tier 0 bis auf die drei genannten Hörpfade |

## 8. Verifikation (tatsächlich gelaufen)

`audit/code_weakness_scanner.py --fail-on high` (Vollscan, Exit 0, 6 LOW);
`scripts/audit_exception_logging.py` (5267 Blöcke, 0 silent); mypy-Real-Bug-Gate (0 Fehlercodes); `ruff check` und
`ruff format` auf allen geänderten Python-Dateien; `scripts/id_registry_check.py --strict` auf allen geänderten
Python-Dateien; `scripts/sota_deficit_gate.py`; `scripts/file_registry_check.py`. pytest: neue Tests
(`test_v5_audible_pcm16_paths`, `test_v5_v6_production_tree_clean`, `test_dither_abnahme_messung`, erweiterter
`test_code_weakness_scanner`, `test_no_silent_exception_failures`) und eine Regressionsauswahl über die geänderten
Module (Bridge, Export, GUI-Verträge, Plugins, Startup-Smoke): 695 Tests grün (identisch zur unveränderten
`main`-Basis), im Wiederholungslauf 702 grün bei **einem** lastabhängigen Ausfall
(`test_muq_mulan_plugin.py::test_onnx_embedding_deterministic_and_shape`: bei Swap 16 von 31 GB blockiert
`ml_memory_budget` die ONNX-Sitzung „präventiv — erhöhter Swap-Druck“, der Witness liefert `None`; einzeln grün — der
Befund ist ein §G5-Beleg, kein Regress dieser Änderung, siehe D-K3-136; im Abschlusslauf mit Log reproduziert).
Beim Interpreter-Ende des ersten Laufs erschien einmalig `terminate called without an active
exception` (nach 695 grünen Tests; auf `main` und im Wiederholungslauf nicht reproduzierbar). Die Pre-Commit-Hooks
laufen im Worktree beim Commit vollständig (außer `aurik-unit-smoke`: Voll-Lauf `tests/unit` unter Last nicht
belastbar; `aurik-compliance`: 9 R21-Altlasten von `main`, keine aus dieser Änderung — `compliance_check.py` auf dem
Worktree: 9 Fehler, alle R21).
