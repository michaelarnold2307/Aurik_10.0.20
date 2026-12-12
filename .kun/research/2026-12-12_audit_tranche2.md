# SOTA-Audit-Tranche 2 — Bericht zu D-K3-169

**Datum:** 2026-12-12 · **Repo-Stand:** main HEAD (Worktree `kun/audit-tranche-2-a080xk`) · **Modus:** rein statisch (read/grep/glob), keine Audio-Messungen, keine Modell-Ladung. Skripte `model_inventory.py --domains` und `sota_deficit_gate.py` konnten in der Worker-Umgebung nicht ausgeführt werden (keine Shell-Tools); alle Aussagen dazu sind statisch und wurden vom Manager im Haupt-Checkout nachgezogen.

## Zusammenfassung

| Prüffeld | Kernbefund |
|---|---|
| **65 DefectTypes** | Enum = 62 kanonische Typen + 3 Aliasse (HISS, DISTORTION, DROPOUT) = 65 Mitglieder. **Alle 65** haben Detektions-Harness-Fall und PhaseAssignment (fail-closed Gate, `.pre-commit-config.yaml:543`). **Aber:** Das Gate prüft nur Dict-Keys — nicht, ob die Zielphase existiert, einen Reparatur-Test hat oder messbar wirkt. Quantitativer Reparatur-Beleg existiert nur für ~12 Defekt-Familien (`measure_all_defects.py`) plus Modus-B-Audit (6 Titel). 16 Phasen messen exakt 0.000 Delta (Register-Selbstbefund D-K3-110), darunter Reparaturphasen für PRINT_THROUGH, GROOVE_ECHO, AZIMUTH_ERROR, VOCAL_HARSHNESS, HUM, CLIPPING. Docstrings nennen 54/62 statt 65 → Doku-Drift. |
| **Modellbehauptungen** | Registry §0: 62 Verzeichnisse (38 Musik), kuratiertes Manifest 32 Modelle (22 Musik). AGENTS.md nennt veraltet 61/37 (Drift). Worktree enthält nur 26 Modell-Verzeichnisse — 60-GB-Artefakte/Archive sind `.gitignore:35-37`-bedingt nicht im Repo, Fingerprint-Verifikation „am Artefakt" hier **nicht reproduzierbar**. `--domains`-Flag existiert (`scripts/model_inventory.py:589`). Offene Behauptungen: FCPE „Musik/Vokal-Pitch" trotz monophonem Paper-Design; BigVGAN-F3-Finetune nicht verdrahtet (D-K0-2); 2 Vocoder bewusst unbelegbar (ehrlich dokumentiert); witness_dropout_head_contact mit verfehltem Gate bleibt aktiv als Zeuge. |
| **Reale Exporte** | Hauptpfad `AudioExporter.export` konform (§G4 CD-Rauschprofil + §V5 POWr-Dither, `audio_exporter.py:423-449`); D-K3-135-Fix (export_workflow → AudioExporter) bestätigt. **Verbleibende §V5/§G4-Verstöße:** GUI-Format-Fallback (`modern_window.py:4095`), GUI-§0c-Degraded-Original (`modern_window.py:4150`), CLI-Fallback (`aurik_cli.py:351`), `export_bitperfect` (`audio_exporter.py:572`, ohne Produktionsaufrufer), `preview_mode.export_preview` (`preview_mode.py:126`, ohne Aufrufer), BANQUET-Zwischenschritt PCM_16 (`phase_09_crackle_removal.py:736`). `backend/exporter.py::export_audio` hat bei HEAD **keinen** Produktionsaufrufer — die Register-Behauptung „3 Aufrufer" (D-K3-135) war statisch nicht bestätigbar. |

---

## Teil 1 — 65 DefectTypes: Abdeckungs- und Reparaturbelege

### 1.1 Enum-Wahrheit

- `backend/core/defect_scanner.py:171` — `class DefectType(Enum)`: **62 kanonische Typen + 3 Aliasse** (HISS→HIGH_FREQ_NOISE, DISTORTION→COMPRESSION_ARTIFACTS, DROPOUT→DROPOUTS; alias-Markierung im Enum) = **65 Mitglieder**. „65 DefectTypes" ist damit korrekt.
- **Doku-Drift (Befund):** Modul-Docstring sagt „62 Defekttypen", Klassen-Docstring sagt „54 Defekttypen" (`defect_scanner.py` Kopfzeilen bzw. :171) — beide stale. `scripts/defect_coverage_check.py:88-120` prüft dokumentierte Zählwerte nur für eine hartkodierte Doku-Liste; die Docstrings sind nicht erfasst.

### 1.2 Abdeckungs-Gate (was tatsächlich enforced wird)

- `scripts/defect_coverage_check.py:120-157` prüft fail-closed: (1) jeder Enum-Typ hat einen Harness-CASE in `scripts/defect_evidence_harness.py`, (2) jeder Typ hat einen `PhaseAssignment` im `defect_phase_mapper` (nur Dict-Key-Präsenz), (3) Doku-Zählwerte == Code.
- Verkabelt: `.pre-commit-config.yaml:543-546` (`aurik-defect-coverage`, fail-closed).
- **Statisch verifiziert 65/65:** Harness-Fälle für alle 65 (u. a. `defect_evidence_harness.py:876` HISS, `:882` MODULATION_NOISE, `:1203` TAPE_HEAD_CLOG, `:1335` DISTORTION, `:1341` DROPOUT); Phase-Mapper-Einträge für alle 65 (`defect_phase_mapper.py`).
- **Gate-Lücke (Befund):** Es wird **nicht** geprüft, ob das zugewiesene Phasen-Modul existiert, ob es einen Reparatur-Test gibt oder ob die Reparatur messbar wirkt. „Abgedeckt" heißt derzeit nur: Detektion erwartbar + Routing vorhanden.

### 1.3 Reparatur-Evidenz je Stufe

- **Stufe A (alle 65):** Detektions-Harness-Fall + PhaseAssignment ✓ (maschinell erzwungen).
- **Stufe B (fast alle):** Zielphasen-Modul existiert + hat einen Unit-Test — 71+ `tests/unit/test_phase_*.py`. **Aber** `tests/unit/test_new_defect_types_12.py:303-361` prüft für Phasen 59–64 nur **Importierbarkeit + Interface-Konformität** — kein Reparatur-Assert.
- **Stufe C (nur Teilmenge):** quantitative Wirkungs-Messung: `scripts/measure_all_defects.py` (12 Defekt-Familien) + Modus-B-Modul-Audit (6 Titel, 52 Phasen, D-K3-110).

### 1.4 „Nur geclaimt" — Typen ohne Wirkungs-Beleg

- **Register-Selbstbefund D-K3-110 (`SOTA_DEFICIT_REGISTER.md:166`):** 16 Phasen exakt 0.000 Delta auf dem 6-Titel-Korpus — u. a. `phase_57_print_through_reduction` (PRINT_THROUGH), `phase_61_groove_echo_cancellation` (GROOVE_ECHO), `phase_25_azimuth_correction` (AZIMUTH_ERROR), `phase_65_vocal_naturalness_restoration` (VOCAL_HARSHNESS), `phase_02_hum_removal` (HUM), `phase_07_declipper` (CLIPPING), `phase_05_rumble_filter` (LOW_FREQ_RUMBLE), `phase_14_phase_correction` (PHASE_ISSUES/PHASE_ROTATION). Einschränkung: korpusbedingter Befund, kein Universalbeweis der Wirkungslosigkeit.
- **INTERMODULATION_DISTORTION:** D-K3-150 (`SOTA_DEFICIT_REGISTER.md:402`) offen — reale Reparaturwirkung von phase_63 unbewiesen, trotz `test_phase_63_intermodulation_reduction.py`.
- **Übrige ~45 Typen:** Reparaturbeleg nur strukturell (Modul + Unit-Test), kein quantitativer Delta-Nachweis.
- **Aliasse HISS/DISTORTION/DROPOUT:** bewusst nur Aggregation/Routing auf die kanonischen Typen — kein eigener Reparaturpfad erwartbar (Info, kein Defizit).

**Positiv:** Kein DefectType routet auf die verbotenen Phasen 21/35/42 (`defect_phase_mapper.py:74-75` schließt sie explizit aus) — §0a-konform.

---

## Teil 2 — Modellbehauptungen (Registry ↔ models/ ↔ Lade-Stellen)

### 2.1 Kopfzahlen und Drift

- `.github/ML_MODEL_DOMAIN_REGISTRY.md:25-35`: **62 Verzeichnisse** — 38 Musik (≈61 %), 4 gemischt, 11 Sprache, 8 audio-allgemein, 1 unüberwacht. Kuratiertes Produktions-Manifest (`:40-46`): **32** Modelle — 22 Musik, 3 Sprache, 5 audio-allgemein, 2 bewusst unbelegbar (bigvgan, hifi_gan).
- **Befund (Low):** `AGENTS.md` §3 behauptet „61 Verzeichnisse … 37 musik-trainiert (≈61 %), nur 11 sprach-trainiert" — Drift zur Registry (62/38). AGENTS.md nachziehen.
- **Befund (Info):** `.github/ML_ARTIFACT_FINGERPRINTS.md` nennt 95 Verzeichnisse/495 Artefakte/60 GB (inkl. Archive) — anderer Scope als die 62 Domänen-Einträge.

### 2.2 Worktree-Bestand vs. Registry

- `models/` im Worktree: **26 Verzeichnisse** + `defect_crnn.pt` + `manifest.json`. Ursache: `.gitignore:35-37` — `/models/*` ist ignoriert; die 60-GB-Artefakte existieren nur auf der Produktionsmaschine.
- **Konsequenz:** Fingerabdruck-Abdeckung „am Artefakt gemessen" ist aus einem frischen Clone **nicht reproduzierbar**. Verifikation nur via `scripts/model_artifact_probe.py` auf der Maschine möglich.

### 2.3 Lade-Stellen (statisch verifiziert für vorhandene Modelle)

Produktions-Verdrahtung vorhanden u. a. für: fcpe/rmvpe/crepe (Pitch), banquet/bs_roformer (Separation), aspade (Deklipper), demucs/scnet_4stems, muq_mulan, whisper — via `backend/gpu_model_registry.py`, `gpu_model_registry.json`, `backend/core/dsp/sota_vocal_separator.py`, `aspade_declipper.py`. Domain-Zuordnungen plausibel und mit Code-Wiring hinterlegt.

### 2.4 Behauptungen ohne Beleg / offene Punkte

- **FCPE (`ML_MODEL_DOMAIN_REGISTRY.md:85`):** „Musik/Vokal-Pitch → Pitch (Wow/Flutter)" — FCPE ist laut Paper-Design für **monophones** Audio ausgelegt; Einsatz auf Vollmischung ist nicht belegt. Offene Frage.
- **BigVGAN (`:145`):** aktiver Pfad = Basis-ONNX; **F3-Finetune nicht verdrahtet** (Budget-Sperre 13,2× RT) trotz `BIGVGAN_V2_HR_ACTIVATED = True` — D-K0-2.
- **Vocoder-Domänen bigvgan/hifi_gan:** bewusst „unbelegbar" (`:43-44`) — ehrlich dokumentiert, aber beide liegen im aktiven Signalpfad → Risiko bleibt (dokumentiert).
- **witness_dropout_head_contact (`:122`):** Holdout-AUC 0,7473 < 0,80-Gate — verfehlt, bleibt Report-only-Zeuge (bewusste Entscheidung, aber schwacher Zeuge).
- **gender_head (`:117`):** val_accuracy 0,5833, bewusst-verwaist ✓ konsistent.
- **tp_v2 / wf4_warp_head (`:115-116`):** Kandidaten, Default AUS (D-K4-8/D-K4-7) ✓ konsistent dokumentiert.

---

## Teil 3 — Reale Exporte (gegen §0c, §V5, §G4, D-K3-135)

**Normativ:** §G4 „Jeder Export MUSS ein CD-charakteristisches Rauschprofil enthalten"; §V5 „VERBOTEN: Integer-Quantisierung ohne Dithering"; §0c Degraded-Export statt Hardstop.

| # | Export-Schreiber | Dither | CD-Rauschprofil | Qualitäts-Gate | §0c-Degraded | Bewertung |
|---|---|---|---|---|---|---|
| 1 | `AudioExporter.export` (Hauptpfad GUI/CLI/Batch via Bridge) | ✓ POWr | ✓ | ✓ | ✓ upstream | **konform** |
| 2 | `export_workflow.export_audio` | ✓ delegiert an AudioExporter | ✓ | ✓ | ✓ | **konform — D-K3-135-Fix bestätigt** |
| 3 | `backend/exporter.py::export_audio` (FIR-Dither + CD + Guard) | ✓ | ✓ | ✓ | ✓ | **kein Produktionsaufrufer bei HEAD gefunden** (nur Tests/Skripte) — offene Frage |
| 4 | GUI Format-Fallback `modern_window.py:4095` | ✗ PCM_24 ohne Dither | ✗ | ✓ | — | **§V5/§G4-Verstoß** |
| 5 | GUI §0c-Degraded-Original `modern_window.py:4150` | ✗ | ✗ | ✓ | ✓ (Original + „degraded") | **§V5/§G4-Verstoß** (Verhalten §0c korrekt) |
| 6 | CLI-Fallback `aurik_cli.py:351` | ✗ | ✗ | ✓ | ✓ | **§V5/§G4-Verstoß** |
| 7 | `export_bitperfect` `audio_exporter.py:572` | ✗ (Designentscheidung, dokumentiert) | ✗ | — | — | **keine Produktionsaufrufer**; Normkonflikt mit §G4 → offene Normfrage |
| 8 | `preview_mode.export_preview` `preview_mode.py:120-126` | ✗ FLAC PCM_24 | ✗ | — | — | **keine Aufrufer** |
| 9 | `phase_09_crackle_removal.py:736` BANQUET-Eingabe | ✗ PCM_16 | ✗ | — | — | Signalpfad-Zwischenschritt, aber §V5-relevant |
| 10 | `one_take_export.py` | — (nur Limiter-Vorbereitung, kein sf.write) | — | — | — | unkritisch ✓ |

**D-K3-135-Status:** „Geschlossen" gilt nur für die export_workflow-Delegation; die Register-Zeile führt die übrigen Schreiber selbst unter „Nicht geschlossen". Empfehlung: Status auf „teilweise geschlossen" präzisieren oder je Schreiber eigene Zeilen.

---

## Teil 4 — Priorisierte Befundliste

| # | Befund | Beleg (Datei:Zeile) | Klasse | Empfohlener nächster Schritt |
|---|---|---|---|---|
| 1 | GUI-Fallback-Export ohne Dither/CD-Profil (§V5/§G4) | `Aurik10/ui/modern_window.py:4095, 4150` | **autonom** | `apply_powr_dither` + `inject_cd_noise_profile` im Fallback einbauen; Regressionstest „Fallback-Export = Dither+CD" |
| 2 | CLI-Fallback ohne Dither/CD (§V5/§G4, CLI/GUI-Funktionsgleichheit) | `cli/aurik_cli.py:351` | **autonom** | Gleicher Fix wie #1; Paritätstest CLI↔GUI |
| 3 | Defect-Coverage-Gate prüft nur Dict-Keys, nicht Phase-Existenz/Reparatur-Test | `scripts/defect_coverage_check.py:120-157` | **autonom** | Gate um (a) Zielphasen-Modul-Existenz und (b) Reparatur-Test-Präsenz je Typ erweitern |
| 4 | Doku-Drift DefectType-Zahlen 54/62 vs. 65 | `backend/core/defect_scanner.py` Kopf- und Klassen-Docstring | **autonom** | Docstrings auf „65 (62 kanonisch + 3 Aliasse)" korrigieren |
| 5 | Register D-K3-135 „geschlossen" irreführend (6 Schreiber weiter ohne Dither) | `.github/SOTA_DEFICIT_REGISTER.md` (D-K3-135) | **autonom** | Status „teilweise geschlossen" + offene Schreiber namentlich benennen |
| 6 | `backend/exporter.export_audio` ohne Produktionsaufrufer; „3 Aufrufer"-Behauptung unbestätigt | `backend/exporter.py:617` | **autonom** | Aufrufer-Verifikation (`scripts/repo_graph.py`), Register-Zeile korrigieren |
| 7 | `export_bitperfect` + `export_preview` tot, ditherfrei, §G4-Konflikt | `audio_exporter.py:572`; `preview_mode.py:126` | **autonom (Code) / menschlich (Norm)** | Entfernen oder an AudioExporter-Kette anschließen; §G4-Ausnahme für Bit-Perfect-Archive explizit regeln |
| 8 | phase_09 BANQUET-Eingabe PCM_16 ohne Dither (§V5) | `backend/core/phases/phase_09_crackle_removal.py:736` | **autonom (Code) / menschlich (Hör-Abnahme)** | POWr-Dither vor sf.write; A/B-Hör-Abnahme BANQUET-Kette erforderlich |
| 9 | 16 Phasen mit 0.000-Delta (PRINT_THROUGH, GROOVE_ECHO, AZIMUTH, VOCAL_HARSHNESS, HUM, CLIPPING …) — Reparatur „nur geclaimt" | `SOTA_DEFICIT_REGISTER.md:166` (D-K3-110) | **GPU / menschlich** | Paar-Ablationen der 15 neutralen Phasen (~105 Messungen, 6 Titel) fortsetzen; Hör-Instanz entscheidet Entfernung |
| 10 | phase_63 IMD: reale Reparaturwirkung unbewiesen | `SOTA_DEFICIT_REGISTER.md:402` (D-K3-150) | **GPU** | `scripts/paritaet_ganzsong_chunked.py` auf Cantus-Paar |
| 11 | BigVGAN-F3-Finetune nicht verdrahtet (D-K0-2) | `ML_MODEL_DOMAIN_REGISTRY.md:145` | **GPU** | Budget-Entscheid (13,2× RT) neu bewerten oder Status „gesperrt" festigen |
| 12 | FCPE „Musik/Vokal-Pitch" vs. monophones Paper-Design | `ML_MODEL_DOMAIN_REGISTRY.md:85` | **menschlich** | Paper-Beleg (arXiv:2509.15140) prüfen; Domäne präzisieren oder Beleg nachreichen |
| 13 | AGENTS.md „61 Verzeichnisse/37 Musik" driftet gegen Registry 62/38 | `AGENTS.md` §3 vs. Registry | **autonom** | AGENTS.md-Zahlen angleichen |
| 14 | Fingerprint-Verifikation (495 Artefakte, 60 GB) aus Repo nicht reproduzierbar | `.gitignore:35-37` | **menschlich/Infra** | `scripts/model_artifact_probe.py` auf Maschinen-Stand ausführen |
| 15 | Alias-Typen HISS/DISTORTION/DROPOUT ohne eigenen Reparaturpfad | `defect_scanner.py` Enum (alias) | **Info** | Im Register als bewusste Aggregation dokumentieren (kein Defizit) |

---

## Positive Observations

- Abdeckungs-Gate Enum↔Harness↔Mapper ist fail-closed und verdrahtet; 65/65 statisch bestätigt.
- Haupt-Exportpfad erfüllt §G4+§V5 vollständig; D-K3-135-Kernfix (export_workflow→AudioExporter) ist im Code verifiziert.
- §0c-Degraded-Verhalten existiert in GUI, CLI und Bridge (`bridge_export.py` `_resolve_export_gate_outcome`).
- Verbote (§0a Phasen 21/35/42) werden vom Phase-Mapper respektiert; kein DefectType routet dorthin.
- ML-Registry ist ehrlich bei unbelegbaren Domänen und dokumentiert Kandidaten-Flags konsistent.

## Offene Fragen / Nicht verifiziert

1. `model_inventory.py --domains` und `sota_deficit_gate.py` waren im Worker-Turn nicht ausführbar — im Haupt-Checkout nachzuziehen.
2. D-K3-135-Behauptung „backend/exporter.py behält 3 Aufrufer" war statisch nicht bestätigbar — Aufrufer-Abgleich empfohlen (#6).
3. FCPE-Paper-Beleg (monophon) lag nicht im Worktree vor; Befund als offene Frage formatiert.
4. Die 16 „0.000-Delta"-Phasen sind ein Korpusbefund (6 Titel), kein Universalnachweis der Wirkungslosigkeit.
