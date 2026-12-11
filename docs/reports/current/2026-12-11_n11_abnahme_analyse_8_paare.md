# N11-Abnahme der 8 verbleibenden Bridge-Drift-Paare (D-K3-153, Stand 2026-12-11)

**Methode:** AST-Körper-Vergleich (ast.unparse + difflib) + Aufrufer-Kartierung
(Aurik10/, cli/, backend/). 26 der 34 Paare sind AST-identisch und bereits als
Re-Exports konsolidiert; diese 8 tragen unterschiedliche Körper und brauchen
je Paar eine §G15-Entscheidung.

## Einzelergebnisse

| Paar | Schwester | Diff-Größe | Klasse | Produktions-Träger | Empfehlung |
| --- | --- | --- | --- | --- | --- |
| normalize_user_mode | bridge_core | 1 Block | Delegations-Wrapper | CLI + GUI via bridge | **Tier 0:** bridge.py-Def ist reiner Lazy-Import-Wrapper auf bridge_core → Re-Export aus bridge_core (bit-identisch) |
| inject_cd_noise_profile | bridge_audio | 2 Blöcke | trivial (Kommentar/Docstring) | audio_exporter.py/exporter.py via bridge | **Tier 0:** Körper delegieren beide an `backend.core.cd_noise_profile` → auf EINE Fassung vereinigen, Re-Export |
| validate_export_quality | bridge_export | 1 Block | Fehlerpfad | CLI via bridge (§0c-Gate) | **Tier 0 (fail-safe-Richtung):** bridge_export-Version trägt zusätzlich try/except + §V6-Warnung → defensive Fassung nach bridge ziehen |
| get_export_transparency | bridge_export | 2 Blöcke | trivial | Normativ-Test pinnt bridge-Version; keine Aufrufer | **Tier 0:** auf die test-gepinnte bridge-Version vereinigen, Re-Export aus bridge_export |
| get_live_preview | bridge_audio | 2 Blöcke | trivial | keine direkten Aufrufer (GUI-Preview via bridge) | **Tier 0:** Diff prüfen (Docstring-Drift) → Re-Export aus bridge_audio |
| build_export_quality_gate_payload | bridge_export | 10 Blöcke, sib 151 vs. bridge 116 Zeilen | **substantiell** | CLI via bridge; GUI hat DRITTE Fassung in modern_window.py | **Abnahme:** Feld-Differenz erheben; bridge-Fassung (CLI-Träger) als kanonisch festlegen ODER Vereinigung mit GUI-Konsistenz; §G15-System-Abnahme |
| get_experience_insights | bridge_quality | 9 Blöcke, 144 vs. 135 | **substantiell** | GUI-Wrapper `_bridge_get_experience_insights` (modern_window) | **Abnahme:** Wrapper-Ziel klären, dann Vereinigung; §G15-System-Abnahme |
| run_album_consistency_pass | bridge_pipeline | 5 Blöcke, 39 vs. 22 | **substantiell** | keine direkten Aufrufer gefunden | **Abnahme:** tote Fassung ermitteln (Register-Hinweis „defensives Laden“) → vereinigen oder konsolidieren; §G15-System-Abnahme |

## Reihenfolge

1. **Tier-0-Welle:** normalize_user_mode, inject_cd_noise_profile, validate_export_quality,
   get_export_transparency, get_live_preview (5 Paare, bit-identisch bzw. fail-safe).
2. **§G15-Abnahmen (3 Paare):** build_export_quality_gate_payload (inkl. GUI-Drittfassung),
   get_experience_insights, run_album_consistency_pass — je Paar: Feld-Differenz,
   CLI/GUI-Verhalten, Entscheidung dokumentiert.

## Stand 2026-12-11 (Welle 3): run_album_consistency_pass konsolidiert — 32/34 erledigt

**run_album_consistency_pass ist KEIN echtes Drift-Paar:** bridge.py ruft die
NEUE API `_pass.process_output_files(output_files, sr=…, dry_run=…)`, die
Schwester bridge_pipeline.py eine veraltete `_pass.analyze(audios=…)`-API —
und niemand ruft die Schwester-Fassung direkt. **Tier-0-Fix:** kanonischer
bridge.py-Körper nach bridge_pipeline.py verschoben, bridge.py re-exportiert
(Identitäts-Nachweis OK, Normativ-Test 4/4, Ruff/Flake8/py_compile grün).

## Feld-Befund der verbleibenden 2 Tier-1-Paare

1. `build_export_quality_gate_payload` — 72 gemeinsame Keys, KEINE Obermengen-
   Beziehung: bridge.py (CLI-Träger) trägt den MuQ-MOS-Zeugen
   (`muq_mos_in/out/delta/witness`), bridge_export.py die Treue-/Sicherheits-
   Suite (`fidelity_score`, `go_nogo`, `pearson_*`, `stereo_collapse`, …),
   modern_window.py eine DRITTE Fassung. **Empfehlung (Tier 1):** Vereinigung
   beider Suiten als EINE Quelle in bridge_export.py, GUI-Fassung entfernt.
2. `get_experience_insights` — 82 gemeinsame Keys; bridge_quality.py fokussiert
   Goals/Aktionen (`action/attempt/candidate/focus/priority/phase_id`),
   bridge.py Kalibrierung/Quellen (`_bridge_calibration/material_source/…`);
   GUI-Wrapper ruft bridge.py. **Empfehlung (Tier 1):** Vereinigung mit dem
   Goals-Fokus der Schwester; §G15-Abnahme.
