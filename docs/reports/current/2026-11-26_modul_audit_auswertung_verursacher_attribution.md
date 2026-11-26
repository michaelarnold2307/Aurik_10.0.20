# Modul-Audit Auswertung: Verursacher-Attribution der Wohlklang-Verletzungen

**Datum:** 2026-11-26 · **Beleg:** `docs/reports/current/2026-11-26_wohlklang_modul_audit.jsonl` (10 Titel, 36–45 Phasen mit Deltas je Titel)
**Ergebnis des Laufs:** 8 Verletzungen, 10/10 Voll-Rollbacks (bestätigt Sweep-Befund)
**Harness:** `scripts/wohlklang_modul_audit.py` (Schema-Fix `ac254cd1` — erster Lauf mit echten Daten)

## 1. Dominanter Verursacher (signed mean |Δ| über alle 10 Titel)

| Phase/Coalition | brillanz | authentizitaet | natuerlichkeit | timbre_auth | n | in Verletzungs-Läufen |
|---|---|---|---|---|---|---|
| **phase_67_crackle_texture_removal** | **+0.1415** | +0.0000 | +0.0000 | −0.0001 | 8 | 6 |
| coalition:broadband_nr_restoration | +0.0356 | −0.0008 | — | — | 8 | 7 |
| coalition:tape_transport | +0.0356 | −0.0001 | — | — | 8 | 7 |
| phase_12_wow_flutter_fix | +0.0189 | −0.0000 | — | — | 8 | 7 |
| coalition:vocal_production | +0.0149 | −0.0009 | +0.0000 | −0.0000 | 8 | 6 |
| phase_23_spectral_repair | +0.0145 | +0.0000 | +0.0000 | −0.0017 | 9 | 7 |
| phase_39_air_band_enhancement | +0.0029 | +0.0000 | +0.0000 | −0.0002 | 9 | 7 |

**Kern-Befund:** `phase_67_crackle_texture_removal` pusht brillanz um **+0.1415** —
**4× stärker als jeder andere Verursacher** und in 6/8 Verletzungs-Läufen aktiv.
Die Stufe-1-Kosten sind einzeln klein (−0.0001 … −0.0017), aber die lexikografische
Ordnung (Hörordnung §5 (hoerordnung.instructions.md)) ignoriert die Größenordnung:
**jeder** Tier-1-Verlust bei Tier-4-Gewinn ist ein Verstoß. Kumuliert über
Phasen + Coalitions entsteht das Sweep-Muster (brillanz/separation/transparenz
auf Kosten authentizitaet/natuerlichkeit/timbre_authentizitaet).

## 2. Weitere brillanz-Pushes (signed > 0.005)

- `coalition:broadband_nr_restoration` +0.0356 (auth −0.0008)
- `coalition:tape_transport` +0.0356 (auth −0.0001)
- `phase_12_wow_flutter_fix` +0.0189 (auth −0.0000)
- `coalition:vocal_production` +0.0149 (auth −0.0009)
- `phase_23_spectral_repair` +0.0145 (auth +0.0000, timbre −0.0017)

## 3. Konsequenz für die Umsetzung (Reihenfolge)

1. **Modus-B-Ablation** (nächster Schritt): `AURIK_PHASE_AUSLASSEN=phase_67_crackle_texture_removal`
   auf einem Verletzungs-Titel — Kausalität prüfen: verschwindet die
   brillanz-Verletzung, ist die Attribution bestätigt.
2. **D3** (konstruktive Reparatur): die Verursacher-Beiträge (Phase 67 + Coalitions)
   werden über den Hub gedrosselt statt alles zu verwerfen — sie sind klar
   identifizierbar, der Per-Kontributor-Hebel greift.
3. **D1** (lexikografisches Constraint): insbesondere `harmonic_boost`/
   `crackle_texture`-Maßnahmen dürfen brillanz nicht auf Kosten Stufe-1 puschen —
   die kumulative Prüfung fängt die kleinen kumulierenden Stufe-1-Drops.
4. **Re-Sweep** → Zähler → 0.

## 3b. Präzisierung: Phase-67-Effekt ist TITEL-ABHÄNGIG (per-Titel-Analyse)

Der Mittelwert +0.1415 täuscht über die Verteilung hinweg — der Effekt
konzentriert sich auf **2 von 10 Titeln**:

| Titel | p67 brillanz | p67 transparenz | violiert |
|---|---|---|---|
| Snowmine - Curfews (kassette)_restauriert | **+1.0000** | −0.0995 | ja |
| Snowmine - Curfews (verzerrung) | **+0.1321** | +0.0436 | ja |
| Snowmine - Curfews (vinyl) | +0.0000 | −0.0535 | ja |
| übrige 7 Titel | +0.0000 | ≤ ±0.012 | teils |

**Konsequenz:** Die Ablation wurde deshalb auf dem **kassette-Titel**
(stärkster Effekt + Verletzung) gestartet — auf einem Titel mit p67 ≈ 0
(z. B. hum) wäre sie uninformativ gewesen. Kausalitäts-Erwartung:
verschwindet mit `AURIK_PHASE_AUSLASSEN=phase_67_crackle_texture_removal`
die brillanz-Verletzung (+1.0) dieses Titels, ist die Attribution bestätigt.

## 4. Hinweise zur Datenlage

- Werte sind Mittel |Δ| (signed) über alle 10 Titel; pro-Titel-Varianz ist hoch
  (Shellac-Material, 6 Rezepte). Für die Ablation zählt die Richtung, nicht das
  Mittel.
- `coalition:*`-Einträge sind Phasen-Coalitions (§2.67 Verarbeitungsschritt-
  Coalition, z. B. vocal_production = phase_19_de_esser + phase_49_advanced_dereverb + …).
  Die Drosselung über den Hub kann auf Coalitions- oder Phasen-Ebene erfolgen
  (D3-Plan §4b: Beiträge aus `phase_deltas`).
- Erster Lauf mit repariertem Harness — die 0-Werte bei `phase_02_hum_removal`
  etc. sind echte Null-Beiträge (Phase inert auf diesem Material), kein Messfehler.
