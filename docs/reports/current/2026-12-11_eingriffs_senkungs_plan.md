# Eingriffs-Senkungs-Plan je Rezept (R-1 Minimal-Eingriff) — Bauvorlage der Tier-1-Welle

**Datum:** 2026-12-11 · **Bezug:** §0b (copilot-instructions.md) R-1/R-5,
D-K3-167, D-K3-154-Leitsätze, Delta-Analyse `2026-12-11_schaden_siege_delta_analyse.json`.
**Status:** Tier-0-Design; Umsetzung NACH Sweep-Green (gebündelte Tier-1-Welle).

## 1. Befund-Basis

- 15/16 Schaden-Siege (balancierte Preference-Sitzung): die Restaurierung verliert
  auf 12 Rezepten vollständig gegen den SCHADEN.
- Delta-Analyse: Änderungs-RMS −12,4…−18,1 dB, Flächigkeit 0,49–1,00, Crest bis 19,5,
  Envelope-Korrelation ~0,2 ⇒ flächige Bearbeitung + eingefügte Artefakt-Transienten.
- D-K3-110: 31 Phasen auf Rezept-Material goal-neutral — aber „neutral" heißt nicht
  „lässt das Audio unangetastet" (die Goal-Dimensionen sind dafür blind).

## 2. Drei Mechanismen (alle zentral, keine Phasen-Workarounds §V7)

1. **Clean-Region-Freeze (neu, Tier 1):** außerhalb getriggerter Defektregionen
   wird der Eingang unverändert durchgereicht (bit-/perzeptiv). Basis: Trigger-
   Kontext-Maske (D-K3-141 `trigger_context` existiert); globale Phasen (EQ,
   Dereverb, Loudness, SBR) laufen auf Rezept-Material nur, wenn ein hörbarer
   Defekt ihrer Klasse getriggert ist.
2. **Rezept-selektive Phasen-Abschaltung:** research-only über
   `AURIK_PHASE_AUSLASSEN` (existiert, Paar-Werkzeug nutzt es); Produktion über
   eine zentrale Rezept→Phasen-Tabelle in `music_model_flags` — **Default = heutiger
   Zustand** (keine Abschaltung aktiv), jeder Eintrag braucht eigene Abnahme.
3. **Zentrale Stärke:** `global_scalar` (existiert, §V7) als sanfter Gesamt-Hebel
   je Rezept (0,5 / 0,25) statt Phasen-Schwellwerte.

## 3. Ablauf je Rezept (kammfilter + mp3_128 zuerst, dann die 1/1-Rezepte)

1. Basis-Messung mit heutigem Stand (`messe_titel`).
2. Ablations-Raster: (i) neutrale Phasen AUS, (ii) global_scalar 0,5/0,25,
   (iii) Freeze an — einzeln + kombiniert.
3. Maschinelle Bewertung: Delta-Metriken (ΔRMS↓, Flächigkeit↓, Crest↓,
   `analysiere_schaden_siege_deltas.py`), musik_mos-Delta, Preference-Orakel-Score.
4. Wiener-Baseline-Vergleich (R-5): die Konfiguration muss die einfachste
   strukturierte Reparatur gepaart schlagen — sonst bleibt Wiener der Amtsinhaber.
5. Präferenz-Paar-Bau + §4-Hör-Abnahme (n≥6, signifikant, Richtung Kandidat) —
   **erst mit dem SOTA-Stand** (Nutzer-Direktive: keine Hörproben auf Alt-Stand).
6. Flag-Flip je Rezept mit System-Abnahme (N7 Tier 1, Rollback-Zähler, B1≡B2,
   Never-worsen).

## 4. Abnahme-Kriterien je Rezept

Maschinell (notwendig): ΔRMS um ≥ 6 dB unter dem heutigen Stand, Flächigkeit
< 0,3, Crest < 10, musik_mos nicht schlechter, Orakel ≥ Wiener.
Menschlich (hinreichend): Blind-Paar „Restauriert ≥ Schaden" signifikant + Gegenprobe.

## 5. Verbote

Phasen-individuelle Schwellwerte (§V7), neue DefectTypes, `phase_21/35/42`,
Ganz-Signal-Mappings wo Zerlegung möglich (R-1/R-2).

## 6. Einordnung in die Welle

Nach Sweep-Green; Messraster braucht ein GPU-Fenster (nach der Witness-Kette
D-K3-154). Die N11-Konsolidierung (31/34 Paare) ist erledigt; die 3 restlichen
Paare (Export-Gate-Vereinigung, Experience-Insights, Album-Konsistenz) sind
Tier-1-Entscheidungen derselben Welle.
