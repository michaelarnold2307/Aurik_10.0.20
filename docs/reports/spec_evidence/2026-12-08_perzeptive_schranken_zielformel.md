# Spec-Evidenzbericht — Perzeptive Schranken der Zielformel (2026-12-08)

> Pflichtbericht gemäß §4 des PR-/CI-Vertrags (AGENTS.md): Änderungen an den
> normativen Vorgaben (copilot-instructions.md, Hörordnung) werden hier mit
> Befund, Änderung und Validierung dokumentiert.

## 1. Anlass und Befund

**D-K3-154 (METRIK-OHR-DISKREPANZ Witness-Kopf):** §4-Sitzung
`1a2d58637244` (2026-12-08, 78 Proben, Anker 4/4 gültig). Das maschinelle
Gate meldete q≈1,0 und never-worsen 1,0 — „perfekte Reparatur". Das Ohr
urteilte signifikant gegenteilig: compression_artifacts 0:6 (p=0,03125) und
tape_head_clog 0:6 (p=0,03125) für Bestand, Richtung Bestand in 23 von 25
Blöcken, bestätigt auf fremdem Material (11 Gegenprobe-Blöcke, Secretariat).

**Ursache:** Die Norm sagte „Metriken sind Zeugen, die Hör-Instanz
entscheidet" (Hörordnung §1/§7) — aber die hartkodierten Gate-Skripte
entschieden allein auf Defekt-Energie-Metriken. Zwischen Prosa-Norm und
Maschinen-Wahrheit fehlte die maschinen-lesbare Regel.

## 2. Norm-Änderungen (minimal-invasiv, Philosophie unverändert)

- **`.github/copilot-instructions.md`** — neuer Abschnitt unter der
  Zielformel: **Maschinen-Verdrahtungs-Vertrag der Zielformel (6 Punkte):**
  1. Defekt-Energie-Metriken sind Zeugen, nie Entscheider (notwendig, nie
     hinreichend);
  2. Perzeptiver Never-worsen: Blind-Paar Restauriert ≥ Schaden;
  3. Audibility-Trigger: Eingriff nur bei hörbarem Defekt,
     Standard-Eingriff = 0;
  4. Volltitel-gepaarte Messung (DRT-8), keine Feuer-Regionen-Stichproben;
  5. Materialunabhängigkeit (Gegenprobe, Verfahren D-K3-151);
  6. Diskrepanz-Regel: Metrik neu kalibrieren, nie das Ohr.
- **`.github/instructions/hoerordnung.instructions.md` §7** — neue
  **Metrik-Ohr-Diskrepanz-Regel**: Hör-Entscheidung dominiert, die Metrik
  wird hörgestützt neu kalibriert; ein Gate allein auf Defekt-Energie-Metriken
  verletzt §1.

## 3. Skript-Nachzug (Regeländerung ⇒ Skript nachziehen)

- **`scripts/verify_witness_kopf_gate.py`:**
  - `_belege_produktions_semantik`: Annahme erfordert jetzt die perzeptive
    Schranke;
  - neuer Helfer `_pruefe_hoerbeleg` (Beleg-Schema `aurik.hoerbeleg/1`:
    Kanal-Match, n ≥ 6, signifikant, Richtung Kandidat);
  - neue CLI-Option `--hoerbeleg`; `gate_bestanden = gate_qualitaet_bestanden
    ∧ perzeptiv_bestanden ∧ Schutz-Arm`.
  - **Folge:** Ohne gültigen Blind-Paar-Hörbefund kann kein Witness-Kanal
    mehr angenommen werden — exakt der 2026-12-08-Befund. Bestehende
    Messungen (q/NW) bleiben als Zeugen-Felder vollständig erhalten.
- **`tests/normative/test_perzeptive_schranke_norm.py`** (neu, fail-closed):
  3 Pins sichern, dass die Normtexte den Vertrag tragen und die
  Gate-Annahme-Berechnung `perzeptiv_bestanden` referenziert — ein stilles
  Zurückdrehen blockt den Commit.

## 4. Validierung (alle Läufe auf dem Arbeitsbaum, 2026-12-08)

| Prüfung | Ergebnis |
|---|---|
| `pytest tests/normative/test_perzeptive_schranke_norm.py` | **8/8 grün** (nach Erweiterung: 5-Gate-Pin + Modul-Pin + Schreiber-Pin + 2 Verhaltens-Pins) |
| `pytest tests/unit/test_witness_kopf_gate.py` (Bestand) | **grün, unverändert** |
| `_pruefe_hoerbeleg` Verhalten (4 Fälle: fehlt / gültig / Richtung bestand / n<6) | **4/4 korrekt** |
| `scripts/compliance_check.py` | **PASSED** (0 Errors, 89 Warnings non-blocking) |
| `scripts/sota_deficit_gate.py` | **grün** (188 Einträge, 0 Verstöße; D-K3-155 geschlossen) |
| `scripts/id_registry_check.py` | **grün** (1 R3-Bestands-Hinweis in `drt_contract_gate.py`, nicht blockierend) |
| `ruff --select F821,F601,B009,I001` auf beide geänderten Python-Dateien | **sauber** |
| `scripts/spec_drift_check.py` | **grün** (Baseline `reports/spec_drift_baseline.json` auf die Norm-Änderungen aktualisiert, 25 gewatchte Dateien) |

## 5. Rest-Risiken / bewusst nicht enthalten

- Die **Gate-Logik von `wettbewerbs_paritaet_gate.py`/`drt_contract_gate.py`**
  wurde nicht angefasst: Dort ist die perzeptive Schranke bereits vorhanden
  (DRT-16: verblindetes §4-Panel ist Pflicht, Fehler ohne Panel).
- Das **Re-Training** der Witness-Köpfe (D-K3-154-Schritt, hörgestütztes
  Ziel) bleibt offen und ist daten-/GPU-gebunden; erst danach entstehen
  neue Annahme-Entscheidungen.
- Die Produktions-DSP-Pfade sind **bit-identisch unverändert** — alle
  Witness-Flags bleiben AUS. Daher Abnahme-Tier 0.

## 6. Umsetzungs-Folge (selber Vertrag, alle Annahme-Gates)

Der Vertrag gilt für **jede** Annahme-Entscheidung, nicht nur für den
Witness-Kopf. Verdrahtet (2026-12-08, Working Tree, Commit folgt nach dem
Wohlklang-Sweep-Beleg):

- `scripts/perzeptive_schranke.py` — **EINE Quelle** `pruefe_hoerbeleg`
  (Schema `aurik.hoerbeleg/1`: kanal, n ≥ 6, signifikant, Richtung kandidat).
- Declip-Gate (`verify_aspade_declipper_gate.py`, Kanal `declip`),
  BigVGAN-D3-Gate (`verify_bigvgan_d3_gate.py`, Kanal `bigvgan_d3`),
  Cantus-Gate (`verify_cantus_gate.py`, Kanal `cantus`),
  M9-Gate (`verify_m9_gate.py`, Kanal `m9`): `gate_bestanden` schließt
  jetzt `perzeptiv_bestanden` ein; `--hoerbeleg` als Pflicht-Pfad der Annahme.
- `scripts/hoersitzung.py`: `auswerten()` schreibt je Block einen
  `aurik.hoerbeleg/1`-Beleg (Witness-Blöcke `witness_<klasse>` → Kanal
  `<klasse>`, wie das Gate `--klasse` erwartet) — der Mensch muss keinen
  Beleg mehr von Hand formen.
- Normativ-Pin auf **alle 5 Gates** erweitert (`test_alle_annahme_gates_…`,
  Verhaltens-Pins `pruefe_hoerbeleg` 6 Fälle) — ein stilles Zurückdrehen
  der Schranke in irgendeinem Gate blockt den Commit.
- Validierung: `pytest` auf Pin-Test + Declip-/BigVGAN-/Cantus-/M9-/Hörsitzungs-
  Tests → **79/79 grün**; `py_compile` sauber.

Konsequenz: Bis gültige Blind-Paar-Hörbefunde vorliegen (Declip braucht
≥ 6 Paare statt der heutigen 3), können auch diese vier Gates nicht mehr
„bestanden“ melden — gewollt, exakt die Norm.
