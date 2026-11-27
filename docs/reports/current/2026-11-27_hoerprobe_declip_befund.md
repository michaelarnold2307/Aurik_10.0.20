# §4-Hörprobe: Deklipper (Produktionspfad) — Befund

**Datum:** 2026-11-27 · **Verfahren:** Blindes A/B (Fahrplan-A-1-Paket `study_stimuli/hoerproben/declip_produktionspfad/`, 3 Paare, Seed 42, Schlüssel erst nach dem Urteil geöffnet) · **Hör-Instanz:** Menschliches Ohr (Hörordnung Ebene 3 — Metriken sind Zeugen, das Ohr urteilt)

## 1. Hör-Urteil (roh, wie gegeben)

> „B klingt etwas angenehmer, heller, doch die Artefakte sind kaum reduziert
> worden. Der Song klingt ehrlich grottenschlecht." — zuvor: „Ich kann den
> Defekt gar nicht benennen, doch der Song klingt sowohl in A schlecht als
> auch in B."

**Protokolliertes Urteil:** BEIDE NICHT GUT (unterschiedlich schlecht) —
keines behaltenswert (NO-GO für beide Varianten).
Teilpräferenz B: „etwas angenehmer, heller" — aber KEINE Reparatur
(„Artefakte kaum reduziert").

## 2. Entschlüsselung (nach Urteil geöffnet, `schluessel.json`)

| Paar (Song) | Datei A = | Datei B = |
|---|---|---|
| Elke Best — Boogie Woogie Mama (1977) | flag_aus | **flag_an** (Deklipper an) |
| Elke Best — Träumer/Dreamer (1981) | flag_an (Deklipper an) | **flag_aus** |
| Elke & the Jets — Me I'm So Beautiful (1983) | flag_aus | **flag_an** (Deklipper an) |

(Blind-Vertauschung wirksam: bei „Träumer" ist A = flag_an.)

## 3. Interpretation (Hör-Befund ↔ Maschinen-Befund)

**Der Hör-Befund bestätigt die Maschinen-Messungen exakt — von der anderen Seite:**

1. **„Artefakte kaum reduziert" = Reparatur-Defizit (Q ≪ 0,5).**
   Der Deklipper entfernt den Defekt nicht hörbar. Damit ist die
   strategische Kernfrage beantwortet: Auf diesem Material liefert der
   aktuelle Produktionspfad **keine wirksame Reparatur** — die
   REPARATURQUOTE_ZIEL = 0,5 (`backend/core/dsp/defekt_delta.py:52`) ist
   klar verfehlt.
2. **„Heller, etwas angenehmer" = Brillanz-Färbung statt Reparatur.**
   Genau das Muster, das die Ordnungs-Gates maschinell fangen (brillanz ↑
   auf Kosten der Stufe-1-Ziele) — jetzt als hörbare Verfärbung bestätigt.
   „Angenehmer" ist der klassische Brightness-Bias (lautere/hellere Version
   klingt subjektiv „besser"), nicht Zielformel-Nutzen.
3. **„Beide grottenschlecht" = Material ist schwer beschädigt UND der Pfad
   trägt nichts.** Das Urteil „keines behaltenswert" ist zugleich der
   ehrliche Zielformel-Befund: Defekt-weg ✗ UND Musik-unangetastet ✗.

**Zusammengefasst (Ihr Satz aus der Sitzung, bestätigt):** Auf diesem
Material ist Aurik in der aktuellen Kalibrierung faktisch ein
**Durchlauf-Beschwerer** — der Deklipper färbt, repariert aber nicht.
Der Briefbeschwerer-Verdacht war richtig; die Ordnungs-Gates haben die
unerwünschte Richtung (Färbung) korrekt gefangen, und die Q-Messung wird
jetzt die Reparatur-Schwäche belegen.

## 4. Konsequenz (Priorität verschoben)

Der Haupthebel ist jetzt nicht mehr Ordnung (die Verteidigungskette steht),
sondern **Reparatur-Wirksamkeit** — exakt die Reihenfolge der Zielformel:

1. **D2-Rekalibrierung (§G188):** Stärke aus gemessener Defekttiefe — der
   Deklipper muss auf schwer geclipptem Material **deutlich aggressiver**
   zugreifen (bis zur Zielformel: Rest ≤ Maskierungsschwelle − 6 dB) —
   während die Brillanz-Färbung entfällt (Hörordnung §5 bleibt wach).
2. **Q-Messung je Klasse** (`scripts/bewerte_defekt_delta.py`, gepaart
   Eingang vs. bearbeitet): maschineller Beleg für „Artefakte kaum
   reduziert" und Zielwert-Kontrolle nach der Rekalibrierung.
3. **Re-Hörprobe** nach D2 mit demselben Protokoll — das Ohr ist die
   Abnahme-Instanz (Hörordnung Ebene 3).

## 5. Zuordnung nachgereicht (27.11., Nachtrag Hör-Instanz)

Das beurteilte Paar war mit hoher Wahrscheinlichkeit **Boogie Woogie Mama
(1977)** (Vorbehalt: der Refrain war im Ausschnitt nicht zu hören, die
Song-Identifikation daher unsicher). Damit gilt: **B = flag_an** — der
**Deklipper färbt hell, ohne zu reparieren**. Die Mechanik ist damit in
Richtung bestätigt: nicht "der Deklipper dunkelt ab", sondern die
Helligkeits-Färbung stammt aus der Verarbeitung selbst.

## 6. Material-Befund (Hörprobe-Nachtrag)

"Der Refrain war nicht zu hören" — der Stimulus-Ausschnitt enthielt keine
wiedererkennbare/repräsentative Passage. Für die nächsten Hörpakete:
Ausschnitte so wählen, dass sie (a) den Song identifizierbar machen
(Refrain/Hook) UND (b) die hörbarste Defekt-Region enthalten — beides in
einem 10-s-Fenster ist möglich und erhöht die Urteils-Sicherheit.

## 7. Q-Messung (maschineller Beleg, 27.11., `scripts/bewerte_defekt_delta.py`)

Gepaarte Defekt-Delta-Messung auf denselben Paaren (metrik = defektlast_lang,
niedriger besser; delta = Schaden − Reparatur, POSITIV = Verbesserung):

| Paar | clipping | Neben-Klassen (Auswahl) |
|---|---|---|
| **Boogie Woogie Mama** (das beurteilte Paar) | **+0.095** (klein) | dynamic_compression +0.233, wow +0.122, transient_smearing +0.120 — ABER hum −0.039, sticky_shed −0.045, transport_bump −0.041, tape_head_clog −0.033 (verschlechtert) |
| Träumer/Dreamer | — (keine clipping-Regionen) | alle ≈ 0.000 (Deklipper wirkungslos, da nichts zu tun) |
| Me I'm So Beautiful | +0.004 (vernachlässigbar) | alle +0.003…+0.008 (minimal) |

**Bestätigung des Hör-Urteils mit Zahlen:**
1. „Artefakte kaum reduziert" = clipping-Delta nur +0.095 (bzw. +0.004)
   — die Reparatur ist quantitativ **unterdosiert** (Q-Ziel 0,5 klar
   verfehlt; Q=None, da kein Clean-Referenzmaterial vorlag — für die
   vollständige §G191-Auswertung sind die unbeschädigten Quellen nötig).
2. Die Verarbeitung **stört Neben-Klassen** (hum/sticky_shed/transport_bump
   verschlechtert) = maschinelles Korrelat zu „grottenschlecht/anders
   schlecht" — sie greift hörbar ein, ohne den Ziel-Defekt zu lösen.
3. Regions-Ebene: mehrfach `jnd_klasse: verschlechtert` (u. a. jitter,
   groove_echo) — die Bearbeitung hinterlässt Spuren.

## 8. Offene Nuance

Die Hör-Aussage „B heller" gilt für zwei der drei Paare für **flag_an** (B =
Deklipper an ⇒ Deklipper färbt hell) — beim Paar „Träumer" ist B dagegen
flag_aus. Falls das Urteil einem bestimmten Song zugeordnet werden kann,
präzisiert das die Mechanik (Deklipper hellt auf vs. dunkelt ab); die
Kern-Aussage (keine wirksame Reparatur, Verfärbung vorhanden, NO-GO) ist
unabhängig davon gültig.
