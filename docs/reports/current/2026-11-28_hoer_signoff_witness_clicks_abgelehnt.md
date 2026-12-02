# §4-Hör-Sign-off Witness clicks/hum — VORLÄUFIG INVALIDIERT (Lautheits-Konfundierung)

> **Korrektur 28.11. (nach Pegel-Nachmessung der Proben):** Die Erstfassung
> buchte die Urteile als Ablehnung. Die Proben waren konfundiert: B (repariert)
> war bis zu ~34 dB leiser als A (Defekt) — ohne Pegel-Matching entscheidet
> Lautheit statt Qualität (Hörordnung §7 (hoerordnung.instructions.md),
> Messartefakt-Verdacht). Die Urteile sind damit **keine Qualitätsurteile**;
> Neumessung mit pegel-gematchten Proben läuft. Die Kanäle bleiben bis dahin
> unentschieden, die Flags bleiben AUS (§v10.802 (copilot-instructions.md)).

**Datum:** 2026-11-28 · **Hör-Instanz:** blindes A/B (n=6 je Kanal, Seed 42,
Seiten verblindet) · **Belege:** `hoer_verdikt_clicks.json`,
`hoer_verdikt_hum.json`

## Verlauf (drei Werkzeug-/Stimuli-Befunde, alle behoben)

1. **0,1-s-Proben** (nackte k398-Region): unbrauchbar („nur ein kurzes
   Geräusch“). Fix: Generator pad't mittig auf 1 s (Produktions-/Gate-Parität).
2. **Erste 1-s-Runde (clicks 6/6 A, hum 6/6 A, je p=0,03125):** als Ablehnung
   gebucht — **Fehlbuchung**: Nachmessung der Proben-Pegel ergab B ~34 dB
   leiser (clicks probe01: A rms 0,41 vs B rms 0,009). Ein „Bestand
   bevorzugt“-Urteil auf diesen Proben misst Lautheit, nicht Reparatur-Qualität.
3. **Fix:** `scripts/erstelle_witness_kopf_hoerproben.py` normalisiert jetzt
   beide Seiten auf einen gemeinsamen Ziel-RMS (0,1, Peak-Deckel 0,95) —
   verifiziert: A und B je rms 0,1000, 1,0 s. Alle 17 Kanäle neu erzeugt,
   Beleg `2026-11-28_hoerproben_witness_kopf.json`.

## Konsequenz

- Die konfundierten Trials werden per `--wiederholen` ersetzt (kein
  Qualitätsurteil aus den Alt-Trials).
- Flags `use_witness_kopf_clicks` / `use_witness_kopf_hum` bleiben **AUS**.
- Register D-K3-113 führt clicks/hum als „vorläufig invalidiert, Neumessung
  offen“ (nicht als abgelehnt).

## Neumessung (Befehle)

```bash
cd "/media/michael/Software 4TB/Aurik_Standalone"
.venv_aurik/bin/python -B scripts/hoer_entscheidung.py --hoeren clicks --seed 42 --wiederholen
.venv_aurik/bin/python -B scripts/hoer_entscheidung.py --hoeren hum --seed 42 --wiederholen
```

Für ungehörte Kanäle (compression_artifacts, groove_echo, sibilance,
transport_bump, wow, phase_rotation, sticky_shed_residue, tape_head_clog,
dynamic_compression_excess): derselbe Befehl **ohne** `--wiederholen`.
