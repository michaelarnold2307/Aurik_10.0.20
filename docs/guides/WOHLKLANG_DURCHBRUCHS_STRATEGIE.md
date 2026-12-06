# Wohlklang-Durchbruchs-Strategie — messgestützte Eliminierung der hörbaren Defizite

> **Stand 2026-12-05.** Verbindlicher Fahrplan, abgeleitet aus den heute
> gemessenen Defiziten (D-K3-141-Forensik, D-K3-110-Modul-Audit,
> Preference-Orakel-Erstbeleg, Hörer-Feedback 12-05). Rangordnung strikt
> nach der Zielformel (copilot-instructions.md): Schadensfreiheit →
> Hörbarkeits-Reduktion → Ordnungs-Konformität → Wohlklang-Steigerung.
> Es dürfen nur Verbesserungen erfolgen; jede Maßnahme steht unter dem
> Never-worsen-Boden und dem §4-Verfahren. Wo adaptives Verhalten für das
> Erreichen der festgeschriebenen Ziele erforderlich ist, verhält sich
> Aurik adaptiv — zentral, deterministisch, song-isoliert (§V7/§V8/§G5
> (copilot-instructions.md)).

## 1. Ausgangslage — die fünf messbaren Defizite

1. **Vorstrecken-Verzerrung (D-K3-141, real + reproduzierbar):** Die
   Kette selbst ist harmonisch neutral (51 Phasen, ±0,003), aber der
   h5/h1-Wert springt zwischen Datei-Eingang (0,295) und erstem
   Phase-Dump (1,000) — der Anstieg entsteht VOR phase_01
   (Pre-Analysis/Phase-00/PIM/Normalisierung). Das ist der maschinelle
   Kern der Hörer-Kritik „Quellmaterial verzerrt, Wohlklang weit entfernt“.
2. **Bearbeitungs-Überschuss (D-K3-110):** 31 von 52 analysierten Phasen
   sind neutral (delta < 0,001), 16 exakt 0,000 — „mehr Bearbeitung als
   nötig“ ist laut Zielformel ein Verstoß, kein Optimum.
3. **Metrik-Lücke Continuity:** musik_mos weicht zu 39 % von den gehörten
   Präferenzen ab — das zertifizierte Orakel kennt kein
   Durchgängigkeits-Kriterium (Hörer lehnte B wegen Lücken ab).
4. **§4-Rückstau:** 13 Witness-Kanäle + Declip-Kopf + VinylNet +
   material_crnn sind objektiv fertig, aber inaktiv (Hör-Entscheidung).
5. **Denoise-Lücke:** kein bestandener Kandidat — die größte
   Paritäts-Lücke überhaupt.

## 2. Leitplanken (normativ, nicht verhandelbar)

- **Nur Verbesserungen:** Delta-basierte Never-worsen-Böden je Messgröße
  (HNR, h5/h1, Crest, Continuity, musik_mos, defektlast), Identitäts-Anker
  (Spec 26 DRT), PDV/Stereo-/HNR-Guards, WohlklangOrdnungGate
  (Verletzungen/Rollbacks = 0), SMR-FF-Sweep (10/10, 0 Rollbacks).
- **Adaptiv = zentral:** Stärke-Entscheidungen laufen über
  `global_scalar`/Guard-Modulation; keine phasen-individuellen Schwellen
  (§V7). Adaptivität ist song-lokal, deterministisch (§G5) und wird pro
  Song zurückgesetzt (§V8).
- **Flips nur über §4:** Alles Klangwirksame, was den Default ändert,
  durchläuft B3/§4 mit Hör-Instanz (Hörordnung: Metriken sind Zeugen,
  die Hör-Instanz entscheidet).
- **Wurzel vor Symptom (§G15):** System-Abnahme vor Modul-Abnahme.
- **Konflikt-Regel (harmonische Vorgaben):** Die Vorgaben arbeiten
  zusammen; die normative Kette (AGENTS.md §1) bestimmt die Rangfolge.
  Widersprechen sich zwei Vorgaben trotzdem, entscheidet nicht die
  restriktivere, sondern die **hohen Ziele als Orientierung** —
  Zielformel (Schadensfreiheit → Hörbarkeits-Reduktion →
  Ordnungs-Konformität → Wohlklang-Steigerung), Wohlklang-Maximierung
  (§G14 (copilot-instructions.md)) und System-Kohärenz (§G15
  (copilot-instructions.md)). Gefundene Widersprüche werden NICHT
  stillschweigend entschieden: auflösen, im Register mit
  „Register-Konsistenz“ markieren und die betroffenen Zeilen beider
  Dokumente synchronisieren (Muster 2026-12-05: D-K4-8/D-K2-3 vs.
  D-K3-110 Modus-A).

## 3. Mess-Schließung (Voraussetzung für alles)

Alle Durchbrüche werden erst dann umgesetzt, wenn sie messbar sind:

| Schritt | Werkzeug | Status |
|---|---|---|
| 3e Vorstrecken-Instrumentierung | Dump an Phase-00/PIM-Ausgang (Muster D-K3-149-Fix) | offen (1 Tag) |
| Continuity-Witness | Lücken-/Aussetzer-Detektor (durchgängig vs. Lücke) als zertifizierter Zeuge | Training (GPU) |
| Balancierte Preference-Paare | B-Varianten ohne Lücken, pegel-gematcht → BT-Re-Train (D-K4-11) | offen (1–2 Tage CPU) |
| 5-Metriken-Standard | h5/h1, HNR, Crest, Continuity, musik_mos/defektlast je Änderung | Werkzeuge existieren |

## 4. Durchbruchskandidaten (Reihenfolge = Hebel je Hör-Eindruck)

**B1 — Vorstrecken-Fix (größter hörbarer Einzelgewinn).** Eingrenzung in
der Vorstrecke, dann Wurzel-Fix (Normalisierung/Sättigung/PIM). Gate:
h5/h1-Delta auf den 45 Schadens-Paaren sinkt messbar, HNR/Crest
never-worse, SMR-FF 0 Rollbacks. Autonom bis zum Nachweis, danach §4
(klingwirksam).

**B2 — Modul-Diät (Zielformel: weniger = besser).** Ablations-Belege der
31 neutralen Phasen (D-K3-110 Modus B, Paar-Ablationen). Entfernung/Umgehung
nur mit Beleg „kein hörbarer Beitrag“ + Never-worsen auf 45 Paaren.
Erwarteter Effekt: weniger kumulierte Artefakt-Risiken, transparenterer
Klang, schnellere Pipeline.

**B3 — Continuity-Korrektur (der Grund, warum Hörer B ablehnten).**
Nachbearbeitungs-Stufe, die erkannte Lücken/Aussetzer deterministisch
schließt (Interpolations-Pfad existiert: RekonstruktionsDenker) —
aktiv NUR, wenn der Continuity-Witness eine Lücke meldet (adaptiv!).
§4-Flip nach B3-Verfahren.

**B4 — §4-Batch (bereit, menschlich):** Declip-Kopf (+0,81 dB ΔSDR),
VinylNet (SI-SDR +4,9 dB), material_crnn (95,3 %), M5-vocos + M12-TPV2
(B3-akzeptiert), 13 Witness-Kanäle — Sitzungsbrief
`docs/guides/HOERBATCH_WITNESS_13_DECLIP.md`.

**B5 — Denoise-Durchbruch:** Witness-Kopf mit musik_mos-Loss (Code
integriert) trainieren (GPU) → Gate → Never-worse → §4. Danach
Decrackle-Deployment.

**B6 — N4-Dither-Swap (§4):** `apply_powr_dither_feedback` (Gain 1,00,
ATH −1,1 dB vs. TPDF) nach Hör-Gate in den Export.

**B7 — Adaptive Wohlklang-Lenkung (zentrale Adaptiv-Schicht).**
Eine song-lokale Regelung, die die fünf Metriken VOR und NACH jeder
Stärke-Entscheidung misst und `global_scalar`/Guard-Stärken zentral
moduliert — nur innerhalb des Never-worsen-Bodens, nur wenn das Ziel
(Wohlklang-Steigerung) adaptives Verhalten verlangt, deterministisch
(Seed je Session, §G5), Reset je Song (§V8). Implementierung als
eigene Mess-/Regel-Schicht, NICHT als verstreute Phasen-Schwellen.

## 5. Wo adaptives Verhalten durch die Ziele ERFORDERLICH ist (Pflicht-Liste)

1. **Pegel-/Dynamik-adaptive Vorstrecke:** Der h5/h1-Sprung hängt am
   Material/Pegel — die Vorstrecke MUSS ihre Stärke an der gemessenen
   Harmonik-Gefährdung adaptieren (statt fixer Normalisierung).
2. **Defekt-adaptive Witness-Trigger:** Kanäle feuern NUR auf
   detektiertem Material (DRT-11 existiert) — Ausweitung auf die neuen
   Kanäle mit Continuity-Kontext-Sperre.
3. **Budget-adaptive Kaskaden:** GDD/ML-Budget-Fallbacks bleiben adaptiv,
   aber last-unabhängig im Ergebnis (§G5, D-K3-136-Lehre).
4. **Audibility-Budget:** Dämpfung nur bis zur Maskierungsschwelle
   (besteht, B3-A-1) — als zentrale Regelgröße in B7 aufnehmen.

Adaptiv-Gate für jede NEUE Adaptivität: (a) messbare Regelgröße,
(b) zentrale Stelle (§V7), (c) Song-Reset (§V8), (d) Beleg
Nicht-Rückschritt auf 45 Paaren + SMR-FF 0 Rollbacks.

## 6. Fahrplan (Wellen, je mit Abnahme-Kriterium)

- **Welle 1 (1–2 Tage):** 3e Vorstrecken-Instrumentierung, D-K3-149-Fix
  (silence_mask N×N), balancierte Paare erzeugen.
- **Welle 2 (2–3 Tage):** B1 Vorstrecken-Fix mit 45-Paar-Nachweis;
  Orakel-Re-Train auf balancierten Paaren.
- **Welle 3 (parallel, §4-menschlich):** B4-Batch; B3-Continuity-Training
  (GPU-Fenster); B5-Denoise-Training.
- **Welle 4 (nach Welle-2-Nachweis):** B2-Modul-Diät (nur belegte
  Entfernungen), B7-Adaptiv-Schicht, B6-N4-Swap (§4).

**Abnahme-Kriterium je Welle:** Vorher/Nachher auf den fünf Metriken über
die 45 Schadens-Paare + 3 Referenz-Songs, WohlklangOrdnungGate
0 Verletzungen, SMR-FF 10/10 mit 0 Rollbacks, kein Flag-Flip ohne §4.
Nur messbare Verbesserungen werden übernommen — alles andere bleibt
dokumentierter Negativ-Befund.

## 7. Selbst-Verbesserung der Strategie (lebender Prozess)

Die Strategie ist **kein statisches Dokument**, sondern eine an die
maschinell geprüften Quellen gekoppelte Entscheidungs-Oberfläche. Regeln:

1. **Register ist die Wahrheit:** Die Defizit-Liste (§1) ist abgeleitet
   aus den offenen Zeilen des SOTA-Defizit-Registers — jede
   Register-Änderung (Statuswechsel, neue Zeile, neuer Befund) löst einen
   Strategie-Review aus. Drift zwischen Strategie und Register ist ein
   Fehler: `scripts/strategie_drift_check.py` prüft fail-closed, dass alle
   zitierten D-K-IDs existieren und die behaupteten Status-Aussagen mit dem
   Register übereinstimmen.
2. **Rangordnung folgt der Evidenz, nicht der Historie:** Die
   Kandidaten-Reihenfolge (B1–B7) wird nach jedem Messbefund neu
   abgeleitet (Muster 2026-12-05: Alt-Versions-Hypothese widerlegt,
   Vorstrecke lokalisiert ⇒ B1 definiert). Eine frühere Rangfolge ist
   kein Argument.
3. **Jede Welle erweitert das Mess-Arsenal:** Selbstverbesserung heißt
   konkret, dass jeder Abnahme-Zyklus das Instrumentarium präzisiert oder
   ergänzt (Befunde → Werkzeuge: witness_debug-Nutzung, mtime-Filter,
   gepaarte Gates, Dreiweg-Messung, Continuity-Witness). Die
   Mess-Schließung (§3) wächst monoton; Messen vor Mutmaßen.
4. **Fortschreibung nach jeder Abnahme:** Stand-Block, verbleibende
   Defizite und Wellen-Plan werden mit den neuen Zahlen fortgeschrieben;
   abgeschlossene Kandidaten werden mit Beleg als erledigt markiert,
   gescheiterte als dokumentierter Negativ-Befund (Spec-26-Muster:
   ehrliches Scheitern ist Fortschritt).
5. **Ziel-Konstanz:** Das festgelegte Ziel (Wohlklang für das menschliche
   Gehör unter den Leitplanken von §2) wird nie durch Anpassung
   aufgeweicht — angepasst werden Wege und Prioritäten, nicht das Ziel.

**Review-Trigger (wann die Strategie angefasst wird):** nach jedem
Wellen-Abschluss, nach jeder Hör-Sitzung, nach jedem neuen
Mess-Befund der Forensik-Kette und nach jedem Register-Statuswechsel.

---

**Stand-Block (letzter Review):** 2026-12-06, Revision 3 — Grundlage:
D-K3-141 (geschlossen), D-K3-110 (in-arbeit), D-K4-11 (offen),
D-K4-12 (geschlossen), D-K3-134 (offen), D-K3-149 (geschlossen),
D-K4-1 (in-arbeit), D-K1-4 (in-arbeit) — die Status-Marker werden von
`scripts/strategie_drift_check.py` gegen das Register geprüft (fail-closed).
Welle-1-Fortschritt: D-K3-149-Fix gelandet (silence_mask N×N, 22/22 Tests);
3e-Instrumentierung und balancierte Paare als Nächstes. Nächster Review nach
Welle 1.
