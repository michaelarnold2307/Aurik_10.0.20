# Register-/Handover-Pflege 2026-12-02 — Diff-Zusammenfassung

HEAD-Basis: `5d153d61` (alle Pre-Commit-Gates grün). Keine Core-Dateien,
keine Flag-Flips, keine Statuswechsel ohne Beleg, keine GPU, keine schweren
Läufe. (Der Worker lieferte das Paket apply-ready ohne Schreib-Werkzeuge;
angewendet und verifiziert durch den Manager.)

## Änderungen je Datei

### .github/SOTA_DEFICIT_REGISTER.md
- **D-K3-113:** Sammel-Zeile (alle 10 Witness-Flags in einer Zeile) ersetzt
  durch Koordinations-Zeile **ohne** Flag-Namen + **10 neue Teil-Zeilen
  D-K3-114…D-K3-123** (je Kanal eine eigene offene Zeile mit Flag, Status
  offen, Evidenz = `2026-11-23_witness_kopf_gate_<kanal>.json`,
  `gate_bestanden=true` — alle 10 verifiziert). Ergebnis:
  `finde_register_zeile` löst jedes Flag auf genau eine offene Zeile auf;
  eine §4-Buchung schließt nur den eigenen Kanal.
- **D-K3-112:** `in-arbeit` → **`geschlossen`** — Fix committed
  (`copy.deepcopy` Store-/Load-Seite in `backend/core/pre_analysis.py`,
  Commit `5d153d61`) + 4 Vertragstests + Kampagnen-Verifikation Paar 1
  B1≡B2 (25.11. ~22:00, Bericht §4c/§5).
- **D-K3-109/110/111:** Status unverändert `in-arbeit`; Evidenz-Zellen auf
  den committed Stand nachgezogen (nur vorhandene Belege).
- **D-K3-21:** unverändert (`bewusst-akzeptiert`, konsistent).

### .github/WETTBEWERBS_PARITAET.md
- Declick-/Dehum-Zeilen: 28.11.-Invalidierung der clicks-/hum-Urteile
  (Lautheits-Konfundierung) im Nächster-Schritt-Feld vermerkt.
- HF-/Bandbreiten-Rekonstruktion: Schritt (a) als **UMGESETZT 2026-12-02**
  markiert (Loss-Cap + Natürlichkeits-Term + Gate-Plausibilität, 22 Pins).
- Hygiene geprüft: alle LUECKE-Zeilen tragen konkrete nächste Schritte;
  GESICHERT (Dereverb) hat den §4-Runbook-Link; **keine Statuswechsel**.

### docs/SOTA_HANDOVER.md
- Neuer Abschnitt **„Stand 2026-12-02 (Commit `5d153d61` …)“** am Kopf von
  §3; P1-Item aktualisiert (Wurzel `730c1638` gefunden + behoben, Smoke).

### Neu: tests/unit/test_flag_freigabe_witness_kanaele.py (12 Tests)
1. Jedes der 10 Flags findet eine offene D-K3-Register-Zeile (parametrisiert).
2. Die Zeilen sind je Flag eindeutig (keine geteilte Sammel-Zeile).
3. Simulierte Buchung eines Kanals schließt nur den eigenen Träger.

## Verifikation (tatsächlich gelaufen, Haupt-Checkout)
- `pytest tests/unit/test_flag_freigabe_witness_kanaele.py -q` → **12 passed**.
- `python scripts/sota_deficit_gate.py` → **151 Einträge, keine Verstöße**
  (Exit 0).
