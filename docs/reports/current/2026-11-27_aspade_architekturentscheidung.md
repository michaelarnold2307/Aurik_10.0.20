# A-SPADE-Architekturentscheidung: Domänen-Konditionierung statt Modell-Vervielfachung

**Datum:** 2026-11-27 · **Anlass:** D-K4-1-Evaluierung (Q −0,63 Domänen-Mismatch),
Frage „2–3 Modelle (Musik/Vocals/Voll-Mix)? Position vor/nach STEM? Höherwertiger
Ansatz?" · **Basis:** SOTA-Plan 12.09.2026, Korpus-Evaluierung 27.11.,
**Spec 26 (DRT-Trainingsvertrag)** — Trainings-/Abnahme-Regeln sind dort
normativ; diese Datei wendet sie an, darf sie nicht abwandeln.

> **Korrektur 2026-11-27 (gegenüber der Erstfassung):** Die erste Fassung
> schlug „Q-Verlust-Training", „Fitness = Q" und Never-worsen als reine
> Deploy-Wache vor — das widerspricht DRT-1/DRT-2/DRT-5 (Verlust-Struktur,
> Schutz-Arm, Gate-Score beider Arme) und ließ DRT-3/4/7/11/12/16 offen.
> Korrigierte Fassung unten (§2.2/§2.3/§4/§5 neu bzw. ersetzt).

## 1. Befunde, die die Entscheidung tragen

1. **STEM-Verarbeitung existiert, aber flag-geschaltet (Default AUS)** —
   Korrektur 28.11. gegenüber der Erstfassung (dort stand fälschlich „keine
   STEM-Verarbeitungsstufe“): `backend/core/source_aware_restorer.py`
   (§3.0b Demucs v5 → Per-Stem-UV3 → Remix mit Stem-Gains),
   `backend/core/dsp/stem_level_restorer.py` (StemLevelRestorer),
   `backend/core/stem_remix_balancer.py` (StemRemixBalancer) und die
   stem-spezifischen Kerne `models/cantus` (nur Vokalstem) /
   `models/symphonia` (nur Instrumental-Set) sind real implementiert und
   werden über `use_source_separation` / `studio_2026`
   (`unified_restorer_v3.py:150`, Default `False`) aktiviert.
   **Spec 02 §1.4e schreibt diese Kette ausdrücklich vor** (StemLevelRestorer
   → Cantus/Symphonia → finalem Re-Mix) — sie ist Architektur-Vorgabe,
   kein optionaler Zusatz. Der DEFAULT-Pfad (Flags aus) verarbeitet den
   Voll-Mix durchgehend; HTDemucs/BSRoFormer dienen zusätzlich der Messung
   (separation_fidelity-Goal). Die Positionsfrage „A-SPADE vor/nach STEM“
   muss daher gegen Spec 02 §1.4e entschieden werden, nicht gegen eine
   angeblich fehlende Stufe.
2. **v1-Misserfolg ist Domänen-Mismatch:** trainiert auf MUSDB18-Vocals
   (Q −0,63 auf Mixes). Das Netz lernt „Gesangs-Wellenform-Prior"; auf
   instrumentalen Mixes halluziniert es den falschen Inhalt.
3. **Determinismus-Grenze (§G5 (copilot-instructions.md)):** die
   Qualitäts-Spitze 2026 (Diffusion/SGMSE-Declipper) scheidet aus
   (Sampling). Die deterministische Unrolled-ADMM-Familie (A-SPADE,
   TASLP 2023, Top-Rankings SDR-Challenges) ist der beste *erlaubte* Pfad —
   keine Einschränkung auf Mittelmaß.
4. **MSE ≠ Q:** das Finetune-Quick-Lauf-Resultat (MSE 0,501) optimiert
   Sample-Abstand, nicht die Abnahme-Größe Q/Defektlast.

## 2. Entscheidung

**EIN domänen-konditionales A-SPADE statt 2–3 getrennter Modelle — früh in der
Pipeline (phase_07, Quell-Schaden-Reparatur).**

### Modell (eine Datei, mehrere Domänen)
- `AspadeProximalNet` (dilatierter Conv1d-Stack) um **Domänen-Konditionierung**
  erweitern (FiLM/AdaLN auf die ResBlocks — kleiner, deterministisch
  erhaltender Eingriff): ein Domänen-Embedding {Voll-Mix, Vocal, Instrumental,
  Einzelinstrument} steuert den Wellenform-Prior.
- Vorteile gegenüber 3 Modellen: geteilte Low-Level-Features (Clip-Rekonstruktion
  ist domänenunabhängig), Domäne als Prior-Schalter; **dateneffizienter**
  (seltenere Domänen profitieren von geteiltem Wissen); ein Deployment,
  ein Update, eine Lizenzfrage.
- Bei Mischmaterial (Alltagsfall) liefert die Konditionierung weiche
  Übergänge statt harter Modell-Grenzen.

### Position (vor der Trennung — Quelle zuerst)
- Clipping ist **Quell-Schaden** (ADC/Mastering). Reparatur gehört an den
  Kettenanfang (phase_07, `distortion_repair`):
  1. Trennung arbeitet auf **repariertem** Input (Clip-Artefakte verwirren
     Separation-Metriken und -Modelle).
  2. Spätere Phasen stören die Wellenform-Rekonstruktion nicht.
  3. Per-Stem-Rekonstruktion + Merge erzeugt eigene Artefakte (Kanten,
     Phasen) — der Aufwand überwiegt den Domänen-Gewinn, sobald das Modell
     selbst domänen-konditioniert ist (Punkt 1 ersetzt Punkt 2).

### Training (DRT-konform — die zwei größten Hebel liegen hier)
1. **Korpus = Ziel, aber strikt geteilt (DRT-16):** Trainings-Material:
   vollständige Mixes (MUSDB18-HQ-Mixes + generierter DRT-Rezept-Schaden)
   + Vocals (MUSDB18-Vocals) + Instrumental-Stems — Clipping-Schaden per
   Rezept (adaptives np.clip, Schwere-Grauwerte 3–30 % pinned), Clean als
   Ziel. Domänen-Labels parallel. **Zusätzlich clean→clean-Paare
   (Schutz-Arm, DRT-2)** — Verlustrunde #3 (2026-11-15) kam genau von
   fehlenden Identitäts-Ankern. Holdout/Beleg-Material sind **getrennte
   Titel-Identitäten** (gehasster Manifest-Beleg, kein Titel zweimal) —
   der DRT-Real-Korpus ist Holdout/Beleg-Material, nicht Trainings-Material.
2. **Verlust = DRT-2-Zwei-Arm-Loss (normativ, nicht abwandelbar):**
   `L1(schaden→clean) + λ_w·BCE(Witness(out), 0) + λ_id·L1(kopf(clean), clean)`
   mit eingefrorenem Gate-Witness als differenzierbarem Term (DRT-1:
   `requires_grad=False`, Mel slaney + `10·log10` + amin wie
   `compute_mel_produktion`). „Q-Verlust" o.ä. ist verboten — Q/Defektlast
   ist die Abnahme-Größe (Gate), nicht der Trainings-Verlust (DRT-1:
   Zielfunktion = Gate-Ziel über den Witness-Term).
3. **Modellauswahl = Gate-Score beider Arme (DRT-5):** Witness-Q ≥ 0,5
   (Median, schaden-Regionen des Holdout-Titels, leak-frei) **UND**
   Never-worsen ≥ 0,95 (clean-Regionen). Beide Schwellen sind normativ fix
   (`Q_MIN`/`NW_ANTEIL_MIN`, maschinell gepinnt). Nie nach Einzel-Verlust.
4. **Pre-flight vor jedem GPU-Lauf (DRT-3):** CPU-Smoke mit
   Witness-Kontrast `p_schaden − p_clean ≥ 0,5`, beiden numerisch aktiven
   Loss-Armen, Determinismus (§G5 (copilot-instructions.md)) und
   Witness-Checkpoint fail-closed (§V6 (copilot-instructions.md)).
5. **Trainer/Gate/Produktion-Parität (DRT-4):** Fenster, 1-s-Zero-Pad,
   RMS-Ziel aus einer Quelle (§V25 (copilot-instructions.md)), Mel und
   Resampling identisch — plus Produktions-Paritäts-Test je Kanal
   (kurze Region triggert, Ausgabe-Länge = Eingangs-Länge).

## 3. Was diese Entscheidung NICHT ändert

- §G5 Determinismus: inferenz-deterministisch (Feed-Forward-UNet-Architektur,
  kein Sampling) — unverändert erfüllt.
- Never-worsen ist **Trainings-Eigenschaft** (DRT-2-Schutz-Arm), nicht nur
  Deploy-Wache — der Harmonik-Proxy-Guard (delta-basiert) bleibt zusätzlich
  die Deploy-Wache (3/3 negative Kandidaten korrekt verworfen).
- Flag-Regel §v10.802: kein Flag-Flip vor DRT-12-Kontroll-A/B + §4-Hör-Sign-off.
- **Kontext-Sperre (DRT-11):** der Kanal feuert nur auf detektiertem
  Clipping-Material (Trainings-Kontext), sonst Bypass — die Sperre ist Teil
  der Verdrahtung, nicht des Trainings.
- **§III.11 (copilot-instructions.md):** das domänen-konditionierte Artefakt
  bekommt einen Eintrag in `.github/ML_MODEL_DOMAIN_REGISTRY.md` (kanonische
  Trainings-Domäne, Domänen-Embedding dokumentiert) plus
  Artefakt-Fingerabdruck (§III.13 (copilot-instructions.md)).

## 4. Nächste Schritte (DRT-Reihenfolge — jede Stufe hat einen Beleg)

1. Konditionierungs-Erweiterung von `AspadeProximalNet` (FiLM/AdaLN) +
   Vertragstests (Determinismus, Fallback ohne Embedding).
2. Trainingskorpus generieren (DRT-Rezept auf MUSDB18-Stems/-Mixes,
   Schwere-Variierung) + clean→clean-Paare + Domänen-Labels + **Titel-Split
   mit Manifest-Hash** (Training ≠ Holdout, DRT-16).
3. CPU-Pre-flight (DRT-3) → Training mit DRT-2-Zwei-Arm-Loss,
   Checkpoint-Auswahl über Gate-Score beider Arme (DRT-5).
4. **Produktions-Gate-Lauf (DRT-7)** über den Produktions-Pfad
   (Trigger-Maske + Never-worsen-Guard, DRT-4-Semantik) — auch BESTEHENDE
   Kandidaten brauchen ihn; ein Regionen-/LOO-Beweis genügt nicht.
5. **Ganz-Titel-Sinn-Beweis (DRT-8/10):** defektlast + musik_mos,
   pegelgematcht, Seed 42, Überrestaurations-Erkennung — Regionen-Q ist
   notwendig, nicht hinreichend.
6. **DRT-12-Kontroll- und Kanalsatz-A/B** (Kandidat-A/B, Bestand-AUS) auf
   dem zuständigen Rezept-Material.
7. **DRT-16-Beleg** (nur bei Paritäts-Anspruch): gepaarter RX-12-Vergleich,
   ≥ 10 unabhängige Holdout-Titel je Disziplin, kein geteilter Titel,
   Manifest-Hash — sonst Status „OFFEN", nicht „PARITAET".
8. Hör-Sign-off (D-K4-9, nur wirksame Regionen, A≠B verifiziert) →
   Flag-Flip → Re-Sweep → Gate-Öffnung.

## 5. Normative Konformität (Spec 26 / DRT) — Zuordnung

| Regel | Umsetzung in dieser Entscheidung |
|---|---|
| DRT-1 Zielfunktion = Gate-Ziel | eingefrorenes Witness als differenzierbarer Loss-Term (§2.2) |
| DRT-2 Zwei-Arm-Loss | Gewinn-Arm + Schutz-Arm `λ_id·L1(kopf(clean), clean)` (§2.1/§2.2) |
| DRT-3 Pre-flight | Schritt 3 der Nächsten-Schritte-Folge |
| DRT-4 Parität | §2.5 + Produktions-Paritäts-Test |
| DRT-5 Gate-Schwellen | Q ≥ 0,5 **und** NW ≥ 0,95, Modellauswahl beider Arme (§2.3) |
| DRT-6 Ehrliches Scheitern | Gate verfehlt ⇒ report-only, kein Flag, kein toter Code |
| DRT-7 Produktions-Gate | Schritt 4 (A-SPADE ist dort explizit genannter Kandidat) |
| DRT-8/10 Sinn-Beweis | Schritt 5, zwei Metriken + Überrestaurations-Erkennung |
| DRT-11 Kontext-Sperre | nur auf detektiertem Clipping-Material, sonst Bypass (§3) |
| DRT-12 Kontroll-A/B | Schritt 6 vor §4-Sign-off |
| DRT-14 Wirksamkeits-Gebot | Sinn-Beweis deckt die 15 Rezept-Klassen ab, fehlende = `nicht_gemessen` |
| DRT-16 Paritäts-Anspruch | Schritt 7: ≥ 10 Holdout-Titel/Disziplin, leak-frei, Manifest-Hash |
| §III.11/§III.13 (copilot-instructions.md) | Domänen-Registry-Eintrag + Artefakt-Fingerabdruck (§3) |
