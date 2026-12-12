# Gesangslücken-Neumessung 2026-12-12 — S1/Q11/S4 auf verdeckten Lücken mit Identitätszeugen

**Version:** 10.15.0 · **Basis:** d2d360d5 (sauber, `dirty: false` in allen Belegen) ·
**Modus:** CPU-only (`AURIK_FORCE_CPU=1`, Seed 42, deterministisch) ·
**Korpus:** 6 MUSDB18HQ-Test-Gesangsspuren (BKS – Bulldozer, Lyndsey Ollard –
Catching Up, Raft Monk – Tiring, Signe Jakobsen – What Have You Done To Me,
The Long Wait – Dark Horses, We Fell From The Sky – Not You), 12 s Kontext.

> **Zweck (Register D-K3-173):** Die alten S1/Q11/S4-Belege reichten den Armen die
> sauberen Samples *innerhalb* der Lücke (Leck). Der Fix (Arme sehen Nullen,
> Kopieren = 0 dB, `null` ≠ 0 dB, Witness-Pflicht) ist committet; diese
> Neumessung liefert die ersten belastbaren Belege unter dem Fix.

## Identitätszeugen — bestanden

- Kopier-Arme erzielen in jeder Strecke exakt **0 dB** (Stille-Niveau), nie +∞.
- `report_sdr` trennt „nicht gemessen“ (`null`) von „gemessen 0 dB“.
- Neuer Pin `test_short_gap_probe_hides_gap_from_all_q11_arms`
  (`tests/unit/test_phase55_inpainting_profile.py`) erzwingt: alle Q11-Arme
  (Burg/DSP/FlowAudio) sehen in der Lücke Nullen.
- S4: Witness-Embedding je Lücke verpflichtend; Determinismus-Zweitlauf
  **bit-identisch** (26/26).

## Q11 — 8–300 ms (36 gepaarte Messungen, `2026-12-12_s1_q11_hidden_gap.json`)

Mittleres SDR in der verdeckten Lücke (dB, Stille = 0):

| Lücke | linear | Burg-AR | DSP 50 | DSP adaptiv | FlowAudio | Janssen |
|---|---|---|---|---|---|---|
| 8 ms | −1,59 | +0,72 | −3,13 | −3,13 | −2,26 | **+6,52** |
| 20 ms | −2,62 | +0,38 | −3,05 | −3,05 | −2,55 | **+4,57** |
| 50 ms | −2,49 | +0,13 | −3,18 | −3,19 | −3,56 | **+1,69** |
| 80 ms | −2,47 | +0,07 | −3,08 | −3,08 | −2,98 | **+0,92** |
| 150 ms | −2,30 | +0,04 | −3,13 | −3,11 | −3,12 | — |
| 300 ms | −2,67 | +0,02 | −3,76 | −3,76 | −3,40 | — |

Kontrollregionen (außerhalb der Lücke): 0,0000 (FlowAudio), d. h. kein
Außerhalb-Eingriff. **Befund:** Janssen ist bei 8–80 ms der einzige Arm mit
deutlichem Vorteil (konsistent zum 2026-12-11-Probe), bleibt aber
`production_enabled: false` — **kein Flip, keine Aktivierung.**

## S1 — 300 ms Hauptpfad (`2026-12-12_vocal_inpaint_baseline.json`)

26 Lücken: DSP-Messlatte Δ vs. Stille **−4,52 dB** (min −11,06);
DiffWave-Zero-Shot (Sprach-Checkpoint) Δ **−7,55 dB** (min −33,73),
DiffWave − DSP = **−3,03 dB** — der Sprach-DiffWave-Arm verliert gegen die
DSP-Messlatte. CQTdiff+-Kaskadenarm 26× gemessen; consistency/dac/gacela auf
CPU nicht verfügbar (`null`). **Befund:** kein Vorteil, kein Flip.

## S4 — 300-ms-Kaskade mit Witness (`2026-12-12_vocal_inpaint_s4.json`)

26 Lücken, alle über `cqtdiff`: mean Δ −2,16 dB, **min Δ −17,40 dB**,
`delta_ge_0_per_segment` **false**; Witness-Cos min **0,527** (< 0,92);
Determinismus **bit-identisch** ✓. **Verdikt: `S4-NICHT-BESTANDEN`.**

## Konsequenz

- **Keine Aktivierung** eines neuen Pfads, **keine adaptive Schrittzahl**, **kein Flag-Flip** (Vorgabe D-K3-173).
- Die Messstrecken selbst sind jetzt unter dem Fix belegt; die Altbelege
  (2026-12-11, dirty) sind damit ersetzt.
- Offen für eine künftige Freigabe: Ganz-Titel-Gegenprobe, Clean-Referenzen
  und Hörpanel (§4) — erst, wenn ein Arm einen belastbaren Vorteil zeigt.
