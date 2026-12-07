# Menschliche Pfade — Arbeitspaket (Stand 2026-12-07)

> Zweck: Alle §4-/Maintainer-Schritte, die NUR der Mensch ausführen darf,
> als geordnetes Paket mit exaktem Befehl, Dauer und Empfehlung. Die
> Agent-Arbeit läuft parallel weiter (Systemnachweis-Sweep); diese Schritte
> erzeugen keinen GPU-/CPU-Konflikt (Proben sind gerendert).

## Gruppe A — Hör-Sitzungen Witness-Kanäle (§4, 13 Kanäle)

Kriterium (Pflicht D-K3-141): **Klangqualität, nicht Durchgängigkeit.**
Ablauf je Sitzung (EIN Befehl):

```bash
cd "/media/michael/Software 4TB/Aurik_Standalone"
python3 -B scripts/hoersitzung.py --hoerer DEINNAME
```

Buchung nur bei „buchbar“ (signifikant FÜR den Kandidaten) — macht der
Agent auf Zuruf mit dem Verdikt-Beleg:
`.venv_aurik/bin/python -B scripts/flag_freigabe.py --flag <flag> --verdikt <beleg.json> --signoff <signoff.md> --commit`

| # | Sitzung | Kanäle (Flag → Register) | Empfehlung |
| --- | --- | --- | --- |
| A1 | Dynamik/Stereobild (6) | compression_artifacts (D-K3-114), dynamic_compression_excess (D-K3-115), phase_rotation (D-K3-118), sibilance Nachhörung (D-K3-119), tape_head_clog (D-K3-121), transport_bump (D-K3-122) | Neu gerendert 2026-12-07 (D-K3-151): beide Seiten pegel-gematcht (RMS 0,15, Peak ≤ 0,95). Offen bewerten; bisher 5/5 A ⇒ Flips nur bei klarem Qualitäts-Gewinn |
| A2 | Transport/Dropout (7) | wow (D-K3-123), tape_head_level_dip (D-K3-142), jitter_artifacts (D-K3-144), dropout_head_contact (D-K3-145), dropouts (D-K3-146), dropout_oxide (D-K3-147), tape_splice_artifact (D-K3-148) | wie A1 |
| A3 | Musik-Declip-Kopf (1, größter Hebel) | use_aspade_declipper (D-K4-1); Proben `study_stimuli/hoerproben/declip_produktionspfad/`; Runbook `docs/guides/DECLIP_SIGNOFF_RUNBOOK.md` | Beste objektive Ausgangslage (ΔSDR +0,81 dB, never-worse 3/3) — hier ist ein Flip am wahrscheinlichsten |

Dauer je Sitzung: ~10–20 min. Belege landen in
`output_audio/hoersitzung/sitzung_s42/ergebnis/`.

## Gruppe B — Weitere Hör-Abnahmen (§4)

| # | Thema | Material | Flag/Ziel |
| --- | --- | --- | --- |
| B1 | W-1 (HF-Gain) | widersprüchliche Objektiv-Belege ⇒ §7-Hör-Entscheidung; Paket `study_stimuli/hoerproben/wo_ordnung_5b4*` | W-1 im WOHLKLANG_CLAIMS |
| B2 | BW-V5 (+17-dB-HF-Boost-Risiko) | KP7-HF-Gate bestanden; Artefakt-Zeiger VOR Flip auf das belegte Retrain setzen (D-K1-5) | use_bw_v5 |
| B3 | material_crnn (95,3 %) | D-K1-3, §4-Verfahren | use_material_crnn |
| B4 | N4-Dither-Swap (16-bit-Export) | 24-bit-/16-bit-Messung liegt vor (D-K3-134) | §III.8-Abnahme |

## Gruppe C — D-K4-11-Hör-Sitzung (63 balancierte Paare)

Vorbereitet: `docs/reports/current/2026-12-05_pref_paare_balanciert.jsonl`
(45 schaden_vs_restauriert + 18 rezept_kontrast). Nach den Urteilen trainiert
der Agent das Preference-Orakel neu (Kommando steht im Register D-K4-11).

## Gruppe D — Maintainer-Entscheid N1–N12 (Empfehlung je Vorschlag)

Grundsatz aus der Runde 2: präzisieren an BESTEHENDE Paragraphen, keine neuen
§G-/§V-Nummern. Verfahren: Evidenzbericht + PR-Block + Freigabe (§4,
AGENTS.md). **Empfehlung des Agents (Ist-Stand geprüft 2026-12-07):**

| # | Empfehlung | Begründung/Ist-Stand |
| --- | --- | --- |
| N1 | **Ja (P1)** | `scripts/production_roots.py` fehlt noch; sieben Gates nutzen verschiedene Wurzel-Mengen |
| N2 | **Ja (P1)** | `scripts/ci_gate_parity_check.py` fehlt; ci-lite deckt die fail-closed-Gates nur teilweise |
| N3 | **Ja (P1), Wortlaut wie vorgeschlagen** | D-K3-131…133 umgesetzt; die §V5-Präzisierung fehlt noch im Normtext |
| N4 | **Ja — mit 2026-12-06-Daten** | Messung existiert (16+24 bit, `2026-12-06_dither_abnahme_24bit.json`); Wortlaut-Entscheid offen: §III.8-Aussage streichen ODER N4-Schwellen + §4-Swap |
| N5 | **Bereits UMGESETZT** (2026-12-05, D-K3-139) | „Pegel-Klassen“ steht in copilot-instructions.md §V6; R22 erzwingt sie |
| N6 | **Ja (P1), aber R22-Teil erledigt** | R22 existiert in `compliance_check.py`; offen: `EMERGENCY_AVAILABLE_GB`-/`# NOTFALL`-Wortlaut + Inventar-Ratchet |
| N7 | **Ja (P2)** | Tier-Deklaration im Commit entlastet die Smoke-SKIP-Begründungen (aktuell 4+ Commits mit SKIP) |
| N8 | **Ja (P2)** | Belege ohne Commit-Hash sind nicht vergleichbar (§G5-Prüfbarkeit) |
| N9 | **Ja (P2)** | Ein Worktree je Agent; der 2026-12-04-Befund (fremd gestagter Index) wiederholt sich sonst |
| N10 | **Ja (P2), gestaffelt** | 4111 Ignores; Ratchet statt Big-Bang (3784 ohne Grund) |
| N11 | **Teilweise UMGESETZT** (D-K3-138: 17 Re-Exports) | Rest: AST-Duplikat-Vergleich + Verwaisten-Regel |
| N12 | **Ja (P3)** | Zahlen maschinell erzeugen; `check_doc_consistency` verdrahten |

## Gruppe E — GitHub-Secret SNYK_TOKEN (2 Minuten)

Settings → Secrets and variables → Actions → New repository secret →
Name `SNYK_TOKEN`, Wert = Snyk-Token (app.snyk.io → Account settings →
Auth token). Der PR-Job „Snyk Guard“ referenziert es bereits
(`.github/workflows/ci-lite.yml`).

## Reihenfolge-Empfehlung

A3 (Declip, größter Wohlklang-Hebel) → A1 → A2 → D (N-Entscheide, parallel
zu Hörungen) → B → C → E. Nach jedem Verdikt: Agent bucht in Register/
WOHLKLANG_CLAIMS (Aufruf `flag_freigabe.py` nur mit Deinem Sign-off).
