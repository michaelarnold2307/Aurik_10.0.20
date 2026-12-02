# P1-Regressions-Forensik 2026-12-02 — Wurzel gefunden und behoben

HEAD-Basis: `5d153d61`. Fortsetzung von §7i–§7k des Dosis-Solver-Berichts
(`docs/reports/current/2026-11-28_dosis_solver_wohlklang_ordnung.md`).

## 1. Wurzel (Code- + Git-Evidenz)

**Befund:** Die Basis-Verarbeitung ist seit 2026-11-18 regressiert, weil
Commit **`730c1638` (2026-11-19 14:34, „baseline checkpoint")** den kompletten
**Closed-Loop-Stärke-Regelkreis (§v10.600)** einführte — einen Tag nach dem
historischen Anker (18.11.):

- `backend/core/closed_loop_calibrator.py` als **neue Datei** (git: `new file
  mode`, 399 Zeilen). `ClosedLoopState._compute_initial_strength()` setzte die
  Anfangsstärke aus einem **Restorability-Prior** auf **0,20–0,45** (geclampt
  [0,10; 0,60]) — niedrige Restorability (typisch für Schadens-Titel) ⇒
  niedrige Startstärke, obwohl Schaden mehr Reparatur braucht, nicht weniger.
- `backend/core/unified_restorer_v3.py`: `git log -S "0.70 * _learned"` zeigt
  den **70/30-Blend (70 % gelernt, 30 % material)** erstmals in demselben
  Commit. Der Blend griff ab **Phase 1** (State startet in `hold`), ohne dass
  der Regelkreis je ein Qualitäts-Delta gemessen hatte.
- Rechnung (Review-C2, verifiziert): material-/defekt-basierte Stärke ≈ 1,0
  auf dem Dropout-Titel; Blend mit Prior 0,40 ⇒ 0,58; Masking-Faktor
  ×(0,7+0,3·scalar) und Kappen ⇒ das gemessene Band **0,25–0,46**
  (phase_24_dropout_repair 0,349). `ADAPT_STEP` 0,08 kann innerhalb eines
  Titels nicht auf 1,0 ansteigen.

**Widerlegte Alternativen (Review-C1/I5):** Die §5b.4-Schwellen-Verdrahtung
hat an allen 9 Stellen reinen Veto-/Rollback-Charakter (kein Stärke-Kanal;
der 28.11.-Wechsel 1e-9 → 0,012 lockert sogar); D1 war bereits per md5 als
bit-identisch ausgeschlossen.

## 2. Fix (Ursache, §V7 (copilot-instructions.md) — zentral, eine Quelle)

1. `backend/core/closed_loop_calibrator.py::_compute_initial_strength`:
   **material-neutral 1.0** statt Restorability-Prior (kein Vorurteil;
   Anpassung nur aus Messungen).
2. `backend/core/strength_calibration_hub.py::closed_loop_blend_strength`
   (neu, reine Funktion): mischt die gelernte Stärke **nur mit ≥ 1 gemessener
   Phase** ein (70/30, 0.03-Kleinstschwelle, [0,05; 1,0], NaN-sicher,
   deterministisch). Ein ungemessener Prior hat keinen Einfluss.
3. `backend/core/unified_restorer_v3.py` (Blend-Stelle): Aufruf der
   Hub-Funktion mit `total_phases_measured` als Gate; §V6-Fallback
   (`logger.warning`, material-basierte Stärke bleibt unverändert).

## 3. Pins

`tests/unit/test_closed_loop_strength_anchor.py` (neu, 10 Tests, modell-frei):
Initialstärke = 1.0 für alle Restorability-Werte; Blend ohne Messung =
material unverändert; 70/30-Mathematik; Kleinstschwelle; Grenzen; NaN;
Determinismus.

## 4. Verifikation (ehrlich)

- **99/99 Tests grün** (Pins + `test_closed_loop_stereo_balance`,
  `test_strength_calibration_hub`, `test_wo_delta_basis_gleichmessung`,
  Wohlklang-Gate/Enforcer-Suiten).
- **Smoke 2026-12-02 auf „Music Delta - Rock (dropout)“** (Produktionspfad
  denker.denke über bridge, FORCE_CPU, 11 s, Laufzeit 22 s; Runner
  /tmp/p1_smoke.py, Log /tmp/p1_smoke2.log):
  - Eingang rms 0,1722 ≡ §7i-Schaden 0,172 (Methodik konsistent).
  - **Ausgang rms 0,1639; Delta zum historischen Anker
    (2026-11-18 12:04) rms 0,0335 — unter dem Schicht-2-Rest 0,045;**
    Korrelation 0,9800 (Schicht-2: 0,964; Schaden: 0,978); p25-Delta 0,0002.
  - **Einschränkung (ehrlich):** In diesem Lauf initialisierte der
    Closed-Loop-Regelkreis NICHT (keine §v10.600-Zeile; Umgebungs-Fallbacks
    im Lauf: MERT/HTDemucs/PerceptualQualityCouncil/Never-worsen-Arbiter
    „generic_type RpcBackendOptions“). Der Smoke belegt damit die Basis-
    Pfad-Nähe zum historischen Anker, NICHT die Blend-Wirkung selbst — die
    ist durch die Unit-Pins (`test_closed_loop_strength_anchor.py`) und die
    Hub-Reinheit abgedeckt.
- **v8-Sweep 2026-12-02 (End-to-End-Bestätigung, Hauptpfad der Volltitel):**
  10 Volltitel, Seed 42, FORCE_CPU, ~3 h, Exit 0. Beleg
  `docs/reports/current/2026-12-02_wohlklang_ordnungs_sweep.jsonl`:
  **0 Verletzungen, 0 Rollbacks, 0 Voll-Rollbacks** (v6b: 0 Verletzungen /
  8 Rollbacks); Enforcer ausschließlich REWEIGHT mit blend_factor 1.0 (kein
  Rückdrehen auf den Eingang); `scripts/wohlklang_system_gate.py` grün
  („0 Verletzungen, 0 Voll-Rollbacks“) — das maschinelle Erfolgskriterium
  aus §G14 (copilot-instructions.md) ist erfüllt. goals_passed 8–10/10 je
  Titel (niederrangige Goals werden lexikografisch korrekt umgewichtet).
- **Hörrunde 4** (`wo_ordnung_5b4_hist_vs_aktuell`, §7k) bleibt §4
  (menschliche Bestätigung) — kein autonomer Schritt.

## 5. Rest

- Indirekter Veto→Stärke-Kanal (Cap-Tightening, FC-Abbruch, Review-I2) bleibt
  Beobachtungspunkt des Smoke-Logs; kein Eingriff ohne Messbeleg.
- Sweep-Neulauf (v8) mit fixiertem Lader und dem neuen Stärke-Anker als
  Bestätigung; danach §5b.4-Kurven-Kalibrierung weiterhin per §4.
