# Forensik §F-Kollaps: WAV-Lader-Defekt im Wohlklang-Ordnungs-Sweep (2026-12-01)

## Anlass

Hör-Instanz 2026-12-01 (`hoer_verdikt_wo_ordnung_5b4_hist_vs_aktuell.json`):
Schaden (A) gewinnt 2/2 über den „aktuellen Voll-Dosis-Kandidaten" (B).
Vor-Instanz 2026-11-29: Schaden 2/2. Der v7-Sweep endete mit 10/10 Rollbacks
und der Verdacht „Phantom-Delta / Kollaps" stand im Raum.

## Beweiskette (Bisektion mit env-gegateten Dumps, `AURIK_DUMP_PER_PHASE`)

| Messpunkt | Korr. zum Eingang | Befund |
| --- | --- | --- |
| Sweep-Eingang (Mittel-Fenster) | 1,000 (Referenz) | sauber |
| `restore()`-Eingang (UV3) | **−0,0001** | bereits korrumpiert |
| `restaurierdenker`-Eingang | −0,0001 | korrumpiert |
| ReparaturDenker-Ausgang | **−0,0001** (rms 0,55, peak 1,0) | hier entsteht der Schaden |
| ReparaturDenker isoliert auf sauberem Fenster | +0,970 | unschuldig |
| phase_02-Eingang | +0,002 → nach Fix +0,938 | Folge-Schaden |

Der ReparaturDenker ist unschuldig (isolierter Test: 191 Klicks entfernt,
Korr. 0,97). Der Kollaps entsteht VOR ihm — im **Lader des Sweeps**.

## Wurzelursache

`scripts/wohlklang_ordnungs_sweep.py` (Z. 110–112, Stand vor Fix):

```python
d = np.asarray(roh[1], np.float32)  # int16 → float32 OHNE /32768
if d.dtype != np.float32:  # danach IMMER False → toter Check
    d = d / 32768.0
```

int16-Rohwerte (±32768) blieben unskaliert. Die Pipeline bekam ein
±32000-Signal; im ReparaturDenker galt jede Probe als Clipping
(Schwelle 0,99) und wurde per Interpolation ersetzt → das GESAMTE Signal
wurde zu Rampen (Dekorrelation rms 0,55, peak 1,0). Folgekette:
Voll-Rollbacks, „fürchterlich verzerrte" Hörproben, falsche §5b.4-Schlüsse.
Die Pipeline selbst war korrekt — das Mess-Instrument war defekt.

## Fix

- `scripts/wohlklang_ordnungs_sweep.py`: Lader in testbare Funktion
  `lade_wav_mono()` extrahiert; Integer-Normierung (int16 → /32768,
  int32 → /2^31) VOR der float32-Konvertierung.
- Dieselbe Defektklasse zusätzlich behoben in:
  `scripts/drift_bisektion_probe.py`, `scripts/erstelle_hoerpaare_amtstraeger.py`,
  `scripts/wohlklang_modul_audit.py`.
- `scripts/gepaarte_messung.py` geprüft: prüft den ORIGINAL-dtype — korrekt.
- Regression-Pins: `tests/unit/test_wohlklang_ordnungs_sweep_loader.py` (5 Tests),
  Eintrag in `.github/FILE_REGISTRY.md`.

## Verifikation

- Vinyl-Fenster (seed 42, 3 s): restore()-Eingang Korr. **+0,970** (vorher −0,0001).
- Beleg `/tmp/vinyl_fk_beleg7.jsonl`: `wohlklang_ordnung.status=PASS`,
  Enforcement `REWEIGHT blend_factor=1.0`, `rollback_triggered=false`,
  **SWEEP_DONE 0 Verletzungen / 0 Rollbacks**.
- Unit: 87 Tests grün (Loader-Pins, Enforcer inkl. neuer
  Hör-Schwellen-Never-Worsen-Pins, Gate, Reweight, Hörpaar-Generator).

## Offene Punkte

1. v8-Sweep (10 Titel, fixierter Lader) läuft — Bestätigung des 0/0 über den
   gesamten Korpus.
2. Danach: Hörpaare aus FRISCHEN Dumps neu erzeugen
   (`scripts/erstelle_wo_ordnung_hoerpaare.py`) und §4-Hörprobe
   Schaden vs. korrigierter Voll-Dosis-Ausgang.
3. `docs/reports/current/2026-12-01_wohlklang_ordnungs_sweep.jsonl` enthält
   Zeilen aus Läufen mit defektem Lader — nach v8-Grün archivieren/ersetzen.
