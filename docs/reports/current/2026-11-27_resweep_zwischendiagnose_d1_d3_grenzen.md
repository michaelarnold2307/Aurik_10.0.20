# Re-Sweep Zwischendiagnose (27.11., erster Titel): D1 feuert, D3 begrenzt

**Basis:** Live-Log `/tmp/resweep_2711.log` (erster Titel) + Audit-Daten
`2026-11-26_wohlklang_modul_audit.jsonl` (Flag-Simulation) + Code-Durchsicht
`unified_restorer_v3.py` (Beitrags-Sammlung) / `wohlklang_ordnung_gate.py` (REWEIGHT).

## 1. Was live bewiesen ist

- **D1 funktioniert:** 3× „D1 Ordnungs-Prüfung: … verletzt kumulativ —
  Drosselung/Verwerfung" (spectral_continuity, harmonic_boost, ola_crossfade).
  Der Optimizer verworft verletzende Maßnahmen korrekt.
- **ABER:** der Pipeline-Ausgang landet weiter bei `ROLLBACK` (blend 0.0,
  6 Rest-Verletzungen) — D3s `REWEIGHT` griff nicht.

## 2. Zwei begrenzende Defekte der D3-Verdrahtung (im Code bestätigt)

### A) 8-Slot-Grenze kassiert die echten Verursacher (First-Come falsch)
Die Beitrags-Sammlung speichert die **ersten 8** geflaggten Phasen. Aber die
Flag-Bedingung (Tier-3/4-Push > 0) trifft auch Rausch-Pusher (±0.0001).
Beleg (Audit-Daten, Titel „lautheit"): 9 geflaggt — **phase_67 an Position 9,
abgeschnitten**, nach 8 Rausch-Pushern. Titel „dropout": nur 1 gespeicherter
Beitrag (phase_03, +0.0037) — die eigentlichen Verursacher blieben unter der
Flag-Schwelle/ohne Rundungs-Sichtbarkeit.

### B) T14-Muster wird im Enforcer nicht gelöst
Der Enforcer setzt nur Beiträge auf 0, deren **lokales** Delta allein die
Ordnung verletzt (`kalibriere({j: delta_j})`). Beiträge, die einzeln zulässig
sind, aber **kumulativ** verletzen (T14-Fall — die dominierende Realform,
s. Ablations-Befund: Verletzung ohne tragende Einzelphase), behalten Stärke 1.0
⇒ die Probe misst weiter verletzend ⇒ REWEIGHT abgelehnt ⇒ ROLLBACK.
(D1 löst T14 auf Maßnahmen-Ebene — dort fehlt es im D3-Pfad.)

## 3. Korrekturplan (nach Sweep-Ende — Pipeline bleibt während der Messung unberührt)

1. **Slot-Politik (A):** statt First-Come die **8 größten Tier-3/4-Pusher**
   behalten (Replace-Smallest, wenn voll) — deterministisch, keine Schwelle,
   nur Ranking. Memory-Grenze bleibt 8.
2. **T14-Greedy (B):** in `enforce()` nach fehlgeschlagener Erst-Probe die
   verbleibenden Tier-3/4-Pusher absteigend einzeln auf 0 setzen und erneut
   probieren (bounded: max. 8 Proben, deterministische Reihenfolge) — bis die
   Probe konform ist oder die Beiträge erschöpft sind (dann alter Fallback).
3. Optional: `excellence:*`-Maßnahmen-Deltas (D1-Attribution) in die
   Beitrags-Menge aufnehmen (Audio-Beiträge der Maßnahmen sind nicht gespeichert;
   Prüfung, ob die Deltas allein für die Probe reichen).

## 4. Einordnung

Der Sweep misst den IST-Stand (D1+D3 wie committet) — das Ergebnis quantifiziert
die Verbesserung ggü. Baseline (10/10 ROLLBACK) und die Rest-Defekte ehrlich.
Der erste Titel zeigt: D1 allein entfernt Optimizer-Pushes, aber die
kumulativen Phasen-/Coalition-Effekte (einzeln unschuldig, zusammen verletzend)
bleiben — genau die Lücke, die 3. schließt.
