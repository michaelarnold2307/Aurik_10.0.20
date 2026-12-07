# Hör-Batch — 13 Witness-Kanäle + Declip in 3 Sitzungen (§4, menschlich)

> **Stand 2026-12-07 (D-K3-151).** Hörer-Befund 2026-12-07: die Witness-Paare
> waren unbrauchbar (A über-skaliert/verzerrt, B deutlich leiser) — gemischte
> Pegel-Schemata der 11-28-Render + 11 von 14 Manifests leer (Voll-Song-Quellen
> fehlen). **Behoben:** Generator-Fallback (10-s-Schadens-Ausschnitt als
> A-Kontext, deterministische Trigger-Suche) + einheitliche Pegel-Formel für
> beide Seiten (Ziel-RMS 0,15, Peak-Deckel 0,95); Neu-Render der offenen Kanäle.
> Alle Proben A≠B-verifiziert; die Träger-Zeilen sind buchbar (maschinell
> geprüft: `finde_register_zeile` findet jede Zeile, D-K3-114…123 + D-K3-142…148
> + D-K4-1). Die Sitzungen laufen **parallel zur Agent-Arbeit** — kein
> GPU-/CPU-Konflikt (Hörproben sind fertig gerendert).

## Bewertungskriterium (Pflicht aus D-K3-141/12-05)

**Klangqualität, nicht Durchgängigkeit.** In der 12-05-Sitzung wählte der
Hörer 5/5× A, weil B (Witness-Kopf) hörbare Lücken hatte — das erzeugt keine
Flips und misst keine Qualität. Wenn eine Probe Lücken/Aussetzer zeigt:
als Qualitäts-Nachteil werten, nicht als „spielt nicht durch“ verwerfen.

## Ablauf je Sitzung (ein Befehl)

```bash
cd "/media/michael/Software 4TB/Aurik_Standalone"
python3 -B scripts/hoersitzung.py --hoerer DEINNAME
```

Danach Belege in `output_audio/hoersitzung/sitzung_s42/ergebnis/`.
Buchung NUR bei „buchbar“ (signifikant FÜR den Kandidaten):

```bash
.venv_aurik/bin/python -B scripts/flag_freigabe.py \
  --flag <flag> --verdikt <beleg.json> --signoff <signoff.md> --commit
```

## Sitzung 1 — Dynamik-/Stereobild-Kanäle (6)

| Kanal | Flag | Register |
|---|---|---|
| compression_artifacts | `use_witness_kopf_compression_artifacts` | D-K3-114 |
| dynamic_compression_excess | `use_witness_kopf_dynamic_compression_excess` | D-K3-115 |
| phase_rotation | `use_witness_kopf_phase_rotation` | D-K3-118 |
| sibilance (5/0, p=0,0625 — Nachhörung auf Signifikanz) | `use_witness_kopf_sibilance` | D-K3-119 |
| tape_head_clog | `use_witness_kopf_tape_head_clog` | D-K3-121 |
| transport_bump | `use_witness_kopf_transport_bump` | D-K3-122 |

## Sitzung 2 — Transport-/Dropout-Kanäle (7)

| Kanal | Flag | Register |
|---|---|---|
| wow | `use_witness_kopf_wow` | D-K3-123 |
| tape_head_level_dip | `use_witness_kopf_tape_head_level_dip` | D-K3-142 |
| jitter_artifacts | `use_witness_kopf_jitter_artifacts` | D-K3-144 |
| dropout_head_contact | `use_witness_kopf_dropout_head_contact` | D-K3-145 |
| dropouts | `use_witness_kopf_dropouts` | D-K3-146 |
| dropout_oxide | `use_witness_kopf_dropout_oxide` | D-K3-147 |
| tape_splice_artifact | `use_witness_kopf_tape_splice_artifact` | D-K3-148 |

## Sitzung 3 — Musik-Declip-Kopf (größter Wohlklang-Hebel)

Proben: `study_stimuli/hoerproben/declip_produktionspfad/` (3 blinde A/B,
p25-gematcht). Flag `use_aspade_declipper`, Träger D-K4-1
(ΔSDR-Gate BESTANDEN: Träumer +0,81 dB, never-worse 3/3).
Detail-Ablauf inkl. Rollback: `docs/guides/DECLIP_SIGNOFF_RUNBOOK.md`.

## Erwartungshaltung (ehrlich)

Bisherige Witness-Urteile (5 Kanäle, 12-05): alle signifikant für **A
(Schaden)** — die Kanäle halfen hörbar nicht. Der Erkenntniswert der
Sitzungen ist trotzdem hoch: Jede Ablehnung schließt eine Träger-Zeile mit
Beleg (kein offener Flip-Kandidat mehr), und eine Annahme wäre der erste
hörbestätigte Kanal überhaupt. Declip hat die beste objektive Ausgangslage.
Nach dem Neu-Render (2026-12-07) sind beide Seiten pegel-gematcht
(Ziel-RMS 0,15, Peak-Deckel 0,95) — Lautheit entscheidet nicht mehr (§7).
