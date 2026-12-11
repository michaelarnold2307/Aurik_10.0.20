# Rezept-Aufschlüsselung der Schaden-Siege (balancierte Preference-Sitzung 6a312f03eb48)

**Datum:** 2026-12-11 · **Track A-1 (§0b Schritt 1, Vorarbeit)** · **D-K3-167**
**Datenquelle:** `docs/reports/current/2026-12-10_pref_urteile_balanciert.jsonl`
(31 Urteile, Schema der Sitzung; Seiten balanciert, Anker 8/8 gültig).

## 1. Klassen-Aufschlüsselung — ehrliche Korrektur der 24:7-Headline

Die 31 Urteile zerfallen in ZWEI Paarklassen:

| Klasse | n | Bedeutung |
| --- | --- | --- |
| schaden_vs_restauriert (A = Schaden, B = `_restauriert`) | **16** | Qualitätsurteil über die Restaurierung |
| rezept_kontrast (A/B = zwei verschiedene Schadens-Rezepte) | **15** | kein Restaurierungs-Urteil — Rezept-Vergleich |

Die Headline „24× Schaden, 7× Restaurierung" (Prinzipien-Doku §1) zählt beide
Klassen zusammen. Die reine **Schaden-vs-Restauriert-Bilanz ist 15:1 (94 %)** —
die Pipeline verliert also NOCH deutlicher, als die 24:7-Headline aussagt.

## 2. Schaden-Siege je Rezept (schaden_vs_restauriert, n=16)

| Rezept | Schaden gewinnt | Restauriert gewinnt |
| --- | --- | --- |
| kammfilter | 2 | 0 |
| mp3_128 | 2 | 0 |
| amp_drift | 1 | 0 |
| clicks | 1 | 0 |
| dropout | 1 | 0 |
| hum | 1 | 0 |
| kompression | 1 | 0 |
| lautheit | 1 | 0 |
| raum | 1 | 0 |
| verzerrung | 1 | 0 |
| vinyl | 1 | 0 |
| wowflutter | 1 | 0 |
| pitch_drift | 1 | 1 |

**Einzige Restaurierungs-Entscheidung:** pitch_drift (1:1). Alle 12 übrigen
Rezepte verlieren die Restaurierung vollständig (0 Restaurierungs-Siege).

## 3. Ursachen-Hypothesen (verifiziert aus den Register-Befunden)

1. **Ganz-Signal-Mappings statt Minimal-Eingriff (§0b R-1):** die Rezepte
   tragen synthetische, lokal begrenzte Defekte; die Kette bearbeitet flächig.
2. **Witness-Trigger auf Rezept-Material (DRT-11-Befund 2026-11-15):** die
   Witness-Kanäle feuerten auf Rezept-Material falsch und blockierten die
   Bestands-Reparatur — die Kontext-Sperre (`_MAX_TRIGGER_ANTEIL`) ist seit
   2026-11-17 verdrahtet; diese Sitzung (2026-12-10) misst den Zustand DANACH
   und zeigt: das Grundproblem (flächige Bearbeitung) bleibt.
3. **Durchgängigkeits-Kriterium (D-K3-113):** Hörer wählen den SCHADEN, weil
   die restaurierte Variante Artefakte/Durchgängigkeitsbrüche einführt.

## 4. Konsequenz für §0b Schritt 1 (Eingriffs-Senkung, Tier-1-Welle nach Sweep)

- Priorität: kammfilter + mp3_128 (je 2/2), dann die 1/1-Rezepte.
- Maßnahme je Rezept: Eingriff nur bei Audibility-Trigger der eigenen Klasse
  (R-1, Standard-Eingriff = 0); zentrale Stärke über `global_scalar` (§V7,
  kein Phasen-Workaround).
- Messung: gepaarte DRT-8-Deltas gegen Wiener-Baseline (R-5) + §4-Hör-Abnahme
  je geändertem Rezept — NACH Sweep-Green, gebündelt in EINE Tier-1-Welle.

## 5. Register-Buchung

D-K3-167 (offen) — Blocker: Sweep-Green + Tier-1-Welle.
