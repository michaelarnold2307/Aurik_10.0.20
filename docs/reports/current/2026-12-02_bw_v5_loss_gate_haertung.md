# BW-V5-Härtung: HF-Gain-Obergrenze + Natürlichkeits-Term + Gate-Plausibilität (2026-12-02)

**Anlass:** Paritäts-Register-Zeile „HF-/Bandbreiten-Rekonstruktion“
(`.github/WETTBEWERBS_PARITAET.md`): Der BW-V5-Retrain wurde abgelehnt, weil der
HF-Gain 51,0–85,8 linear (≈ +17 dB gegenüber dem Eingang) physikalisch
unplausibel für eine treue Rekonstruktion ist und das numerische Gate
(≥ 1,02) für diese Größenordnung blind ist (`use_bw_v5` bleibt AUS).
Beleg: `docs/reports/current/2026-10-27_kp7_hf_gate_v2.json`.

**Scope dieses Schritts:** Nur Code + Tests, KEIN Training, keine GPU, keine
schweren Läufe. Umsetzung von Schritt (a) der Register-Zeile.

## 1. Loss-Erweiterung (`scripts/train_bw_v5.py`)

### 1.1 HF-Gain-Obergrenze (`hf_gain_cap_loss`)

- `gain = E_HF(pred) / E_HF(target)` (linear, Band > 3 kHz,
  `HF_LOSS_BAND_HZ` — deckungsgleich mit dem kalibrierten A1-Gate-Band
  `GAIN_BAND_HZ`, §V7 (copilot-instructions.md): Loss und Gate messen
  dieselbe Frequenzregion, keine Parallel-Definition).
- Strafe: `relu(gain / max_gain_linear − 1)²` — wirkt NUR oberhalb der
  Obergrenze. Rekonstruktion bis zur Referenz-Energie bleibt erwünscht
  (zieht der bestehende HF-Band-Loss).
- Obergrenze `HF_GAIN_CAP_LINEAR = 2.0` (≈ +3 dB über der
  Referenz-HF-Energie). **Physikalische Begründung:** Treue Rekonstruktion
  erzeugt keine Energie, die im Vollband-Target nicht existiert; die
  +3 dB decken Schätzfehler ab, kein Boosting. Der abgelehnte A1-Retrain
  überschreitet jede referenzbasierte Obergrenze um Größenordnungen.

### 1.2 Natürlichkeits-Term (`naturalness_loss`)

- Maß: spektrale Flachheit des HF-Bands (> 3 kHz) je Batch-Element
  (geometrisches / arithmetisches Mittel der Bin-Energien, ∈ (0, 1],
  1 = weiß/rausch-ähnlich).
- Strafe: `relu(flachheit(pred) − flachheit(target))²` — EINSEITIG: nur ein
  flacheres (rausch-ähnlicheres) Ausgangs-HF als das Referenz-HF wird
  bestraft; ein steileres (natürlicheres) HF wird nicht bestraft.
  Flaches HF ist genau das charakteristische Artefakt des A1-Retrain-Befunds.

### 1.3 Verdrahtung und Defaults

- Neue Parameter `hf_gain_cap_weight` / `naturalness_weight` /
  `hf_gain_cap_linear` in `train()` + CLI-Args
  `--hf-gain-cap-weight` / `--naturalness-weight` / `--hf-gain-cap-linear`.
- **Defaults 0.0 ⇒ Bestandsverhalten bleibt bit-identisch erhalten**
  (bewusste, dokumentierte Nicht-Abweichung: ein unbelegter Default-Drift
  wäre ein Verstoß gegen §V7 (copilot-instructions.md); der GPU-Fenster-Lauf
  aktiviert die Terme explizit).
- Deterministisch: reine Funktionen der (geseedeten, §G5
  (copilot-instructions.md)) Eingaben, kein Eigen-RNG; NaN-sicher über
  eps-Böden (§0a (copilot-instructions.md)); Layout-Vertrag channels-first
  (B, 1, T). Deutsche Logzeilen bei Aktivierung.

## 2. Gate-Plausibilität (`scripts/validate_bw_v5_hf_gate.py`)

### 2.1 Referenzbasierte Plausibilitäts-Obergrenze

- `ceiling = (E_HF(Referenz-Vollband) / E_HF(Eingang)) ×
  GAIN_PLAUSIBILITY_TOLERANCE_LINEAR (2.0 ≈ +3 dB)` — delta-basiert aus dem
  Messpaar selbst gewonnen, **kein freier/phasen-individueller Schwellwert**
  (§V7 (copilot-instructions.md); Guard-Kalibrierung: Hard-Fail nur
  delta-basiert).
- `gate_passed = Untergrenze (≥ 1,02) UND gain ≤ ceiling` über ALLE Designs
  (vorher: nur Untergrenze, Breitband — für 51,0–85,8 linear blind).
- Fail-closed (§0a (copilot-instructions.md)): NaN/Inf oder leere
  Eingangs-HF ⇒ nicht bestanden; Referenz ohne HF-Energie ⇒ Obergrenze ~0
  (jeder Ausgangs-HF unplausibel).

### 2.2 Zeugen HNR + musik_mos (report-only)

- HNR: Wiederverwendung `backend/core/dsp/hnr_guard.compute_hnr`
  (§V7 (copilot-instructions.md): keine Zweit-Implementierung; numpy/ACF).
- musik_mos: `plugins/musik_mos_plugin` (MusikMOS v1 — deterministisch,
  **ohne Modell-Datei** ⇒ kein Modell-Load), per Datei direkt geladen, damit
  das schwere `plugins/__init__`-Paket nicht ausgeführt wird.
- **Hörordnung §8a (hoerordnung.instructions.md):** Beide sind ZEUGEN und
  entscheiden NICHT allein (`zeugen_entscheiden_nicht: true` im Report) —
  der Hör-Sign-off bleibt menschlich (§v10.802 (copilot-instructions.md)).
  §V6 (copilot-instructions.md)-Fallback mit deutscher Warnung, wenn ein
  Zeuge nicht ladbar/messbar ist (Zeuge entfällt, Entscheidung bleibt gültig).

### 2.3 Schema-Kompatibilität

- Die historische Belegdatei `2026-10-27_kp7_hf_gate_v2.json` bleibt
  UNVERÄNDERT (ihr `gate_passed: true` dokumentiert den alten, einseitigen
  Gate-Stand — gepinnt durch `tests/unit/test_dk0_k1_rest_luecken.py`).
- Ab dem nächsten Gate-Lauf erzeugt das Skript zusätzlich den
  `summary.plausibility`-Block (Toleranz + Begründung + Zeugen-Status +
  Design-Zeilen mit Energie/Gain/HNR/MOS/Entscheidung) und setzt
  `gate_passed` nach der neuen UND-Verknüpfung.

## 3. Pins: `tests/unit/test_bw_v5_loss_gate_haertung.py` (22 Tests, kein Modell-Load)

- Loss-Cap: identisch ⇒ 0; unterhalb der Obergrenze ⇒ 0; Überschreitung
  monoton bestraft; Batch-Layout (B, 1, T) = Mittel der Einzel-Losses +
  permutationsinvariant; deterministisch (§G5); Stille ⇒ endlich 0 (§0a).
- Natürlichkeits-Term: identisch ⇒ 0; flacheres HF bestraft; steileres HF
  nicht bestraft (einseitig); deterministisch; Stille ⇒ endlich 0.
- Gate: ceiling referenzbasiert (8/1·2 = 16); degenerierte Referenz
  fail-closed; plausibler Gain besteht; **A1-Retrain-Größenordnung (51,0)
  ist implausibel gepinnt** (Untergrenze allein hätte blind bestanden);
  Untergrenze allein reicht nicht (0,73); Zeugen drehen die Entscheidung
  nicht um (§8a); NaN/leere Eingangs-HF fail-closed; NaN-Zeugen ⇒ None;
  JSON-serialisierbar.
- Vertrags-Pins: Default-Gewichte 0.0 (Bestandsverhalten), Obergrenzen 2.0,
  Band-Gleichheit Loss ↔ Gate (3000 Hz).

## 4. Verifikation (ehrlich)

- **Nicht ausgeführt:** pytest und `pre-commit run --all-files` konnten in
  diesem Arbeitsschritt nicht laufen — der Worktree enthält kein
  `.venv_aurik` (liegt im Haupt-Checkout) und der Turn stellte kein
  Shell-Werkzeug bereit. Statisch verifiziert: Syntax/Kontrollfluss,
  Import-Ketten (torch/scipy/numpy; kein Modell-Load in Tests und Zeugen),
  ID-Zitierdisziplin (qualifizierte §-IDs), Symbol-Kollisionsfreiheit
  (repo-weite Greps), Anti-Regression-Muster (keine der 12 Bug-Muster).
- **Ausführung beim Manager (Haupt-Checkout mit .venv_aurik):**
  - `pytest tests/unit/test_bw_v5_loss_gate_haertung.py tests/unit/test_dk0_k1_rest_luecken.py -q`
  - `pre-commit run --all-files`
- **⚠ Drift-Baseline:** `scripts/spec_drift_check.py` pinnt
  `.github/FILE_REGISTRY.md` per SHA-256. Da die Registry hier neue Einträge
  erhält, MUSS im selben Commit die Baseline neu initialisiert werden
  (Repository-Konvention, s. Commit 5d153d61):
  `rm reports/spec_drift_baseline.json && python scripts/spec_drift_check.py`

## 5. Dokumentierter Rest (Manager / anderer Worker)

1. **Re-Training im GPU-Fenster** (nicht Bestandteil dieses Schritts):
   `python scripts/train_bw_v5.py --hf-gain-cap-weight 1.0
   --naturalness-weight 0.5 --seed 42 --out-dir
   models/bw_reconstructor/retrain_bwv5_gehaertet_<datum>`
   (Gewichte als Startwerte zu kalibrieren, nicht als gemessene Vorgabe).
2. **Gate-Neumessung** mit dem erweiterten Schema
   (`scripts/validate_bw_v5_hf_gate.py --new <pfad>`): der Retrain muss
   Untergrenze UND Plausibilitäts-Obergrenze über alle Designs bestehen.
3. **Paritäts-Zeilen-Update** in `.github/WETTBEWERBS_PARITAET.md` +
   Register-Buchung + Hör-Sign-off/§4-Verfahren: NICHT durch diesen Worker
   (harte Regel). `use_bw_v5` bleibt bis dahin AUS (unverändert).

## 6. Berührte Dateien

- `scripts/train_bw_v5.py` (Loss-Erweiterung + Import-Robustheit)
- `scripts/validate_bw_v5_hf_gate.py` (Plausibilitäts-Obergrenze + Zeugen)
- `tests/unit/test_bw_v5_loss_gate_haertung.py` (neu)
- `.github/FILE_REGISTRY.md` (Einträge, s. §4-Baseline-Hinweis)
