# SOTA-Gesamtpfade-Inventur — konkrete nicht-SOTA-Pfade (Stand 2026-12-07)

> Auftrag: „Benenne konkret, welche Pfade im gesamten Projekt noch nicht SOTA
> im Sinne der Vorgaben und Specs sind und setze die Vorgaben und Specs strikt
> 1:1 SOTA um.“ Diese Datei ist die Antwort auf Teil 1 (konkrete Benennung).
> Quellen: `.github/SOTA_DEFICIT_REGISTER.md` (maschinell geparst: 183 Zeilen,
> 21 offen), `.github/WETTBEWERBS_PARITAET.md` (Disziplin-Tabelle),
> Norm-Vorschläge N1–N12 (`docs/reports/current/2026-12-04_sota_pfad_inventur_runde2.md` §6),
> `docs/SOTA_HANDOVER.md`, laufende Läufe (Systemnachweis-Sweep 8/10).

## 1. Offene Register-Zeilen (21) — je Pfad konkret

| ID | Pfad | Warum nicht SOTA | Blockade / nächster Schritt |
| --- | --- | --- | --- |
| D-K3-65 | P0-1-Abdeckung: EmotionalArc/Goosebumps/MDEM-Blöcke | laufen auf P0-1-Klassen nicht an — Klassen-Prioritätssystem ohne Beleg | Agent: Inventar/Beleg oder Buchung der Ausnahme |
| D-K3-94 | FlashSR-Musik-Finetune | eigenes ΔSDR-Gate verfehlt (−4,61 dB) — kein Kandidat | GPU-Retrain (Fenster) oder Zeile als verworfen schließen |
| D-K4-4 | `utmosv2` Sprach-MOS als Musik-MOS | Domänen-Fehlschluss: Sprach-MOS misst Musik falsch | musik_mos als Ersatz verdrahtet? Rest prüfen |
| D-K4-11 | Preference-/Wohlklang-Orakel (musik-spezifisch) | Erstbeleg 2026-12-05, Gate NICHT bestanden | 63 Hör-Label-Paare (menschlich) → Retrain |
| D-K3-114/115/118/119/121 | Witness compression/dynamic/phase/sibilance/tape_head_clog | §4-Hör-Urteil fehlt (Proben 2026-12-07 neu gerendert, pegel-gematcht) | MENSCHLICH: Sitzung A1 |
| D-K3-122/123/142/144–148 | Witness transport_bump/wow/tape_head_level_dip/jitter/dropout_head_contact/dropouts/dropout_oxide/tape_splice | §4-Hör-Urteil fehlt; **6 Kanäle quellen-blockiert** (Module triggern auf keinem verfügbaren Korpus; vgl. D-K3-151) | wow+jitter hörbar (2/6 Paare); 6 Kanäle: MENSCHLICH Voll-Song-Beschaffung |
| D-K3-150 | IMD-Phase (phase_63) | Ganzsong-/Chunked-Parität unbewiesen, Never-worsen Ende-zu-Ende unbewiesen, realer Reparaturbeitrag offen | Paritätswerkzeug läuft (report-only) → Beleg-Commit |
| D-K3-151 | Witness-Hörpaare selbst | Hörer-Befund A verzerrt/B leiser → Fix umgesetzt; 6 Kanäle ohne Trigger | offen bis §4-Sitzung A1/A2 |
| D-K4-14 | 41 von 72 Phasen | nur namentlich gebucht (P4), kein Wirkungs-Nachweis | D-K3-110 Modus A/B (phase_deltas) |
| D-K3-134 | Dither (§V5/§III.8) | kein Kern erreicht „≥ 14 dB unter TPDF“ (24-bit-Messung 2026-12-06: N4-Kern auf TPDF-Niveau); §III.8-Zusage unerfüllt | Norm-Wortlaut N4 + §4-Hör-Gate für Swap |

## 2. Wettbewerbs-Paritäts-Register — Disziplinen (nicht SOTA)

| Disziplin | Status | Konkreter Beleg der Lücke | Nächster Schritt |
| --- | --- | --- | --- |
| Declick | LUECKE | n=10: 2/10 besser, ΔMOS +0,005 — Kriterium (a) verfehlt | Kanalsatz-A/B-Wiederholung + §4 (pegel-gematcht) |
| Decrackle | LUECKE | VinylNet-Retrain fertig (SI-SDR 14,66→19,55, Never-worsen bestanden) | §4-Deployment-Entscheid + RX-12-Vergleich |
| Denoise | LUECKE | TF-GridNet V1+V2 gescheitert (M9-Gate false) | Witness-Kopf musik_mos-Kandidat (GPU-Fenster) |
| Declip | LUECKE | k398-Gate bestanden, aber n≥10: 1/10; DRT-8 nie-schlechter NEIN | 0/10-Q-Ursache + DRT-8 + §4-Sign-off (Paket bereit) |
| Dehum | LUECKE | n=10: 1/10 — Kriterium (a) verfehlt; Witness gate-bestanden | DRT-8 + A/B + §4 |
| Wow/Flutter | LUECKE | n=10: 3/10 — Kriterium (a) verfehlt; Witness gate-bestanden | DRT-8 + A/B + §4 |
| HF-/Bandbreite | LUECKE | BW-V5-Gate BESTANDEN 2026-12-03 (Loss-Cap) — nur §4 fehlt | MENSCHLICH §4-Sign-off (HNR-Zeugen liegen vor) |
| Stereo/Azimuth | LUECKE | 8/10 balance_besser, aber ΔMOS sub-JND; MUST-FAIL Korrelation 0,595→0,758 offen | §4-Hör-Vergleich + Korrelations-Befund schließen |
| Dereverb | **GESICHERT** | 6/10, ΔMOS +0,639 — einzige gesicherte Disziplin | Hör-/RX-Bestätigung (freiwillig) |
| Pitch/Speed | OFFEN | n=10: 1/10, ΔMOS −0,062 | defekt-spezifischer Kanal |
| Dynamik-Rückbau | OFFEN | 0/3 besser | mehr Titel/Rezept |
| Phasen-/Kammfilter | OFFEN | n=10: 3/10, ΔMOS +0,021 | Witness/DRT-Zyklus |
| Dropout/Riss | LUECKE | n=10: 0/10 — Kriterium (a) verfehlt; Witness q<0,95 | ANT-A-Feinjustierung + DRT-8 + §4 |
| Master/Lautheit | OFFEN | 2/10 | defekt-spezifischer Kanal |
| Bedienung/Echtzeit | LUECKE | 32× RT; 4-s-Fast-Ziel offen | Fast-Pfad Hör-Freigabe |

## 3. Norm-/Spec-Vorschläge N1–N12 (Durchsetzungs-/Präzisionslücken)

Umsetzungsstand 2026-12-07 (strikt 1:1, N-Programm KOMPLETT bis auf 8 gebuchte Drift-Paare):
- **✓ N1** — kanonische Produktionswurzeln: `scripts/gate_roots.py` + Meta-Test + AGENTS.md §2-Verweis.
- **✓ N2** — CI-Parität: `scripts/ci_gate_parity_check.py` (fail-closed), nightly-Job
  `pre-commit-full` (`pre-commit run --all-files`), ci-lite-Job `ci-gate-parity`.
- **✓ N3** — §V5-Präzisierung; 42 Alt-Kommentare auf Kategorie-Konvention; Scanner-Token.
- **✓ N4** — §III.8-Wortlaut: Zusage nur mit Abnahme-Messung, aktuell von keinem Kern erfüllt.
- **✓ N5** — vorher erledigt.
- **✓ N6** — §G5-Wortlaut + R23 + Ratchet-Test + Baseline 46 (D-K3-152 GESCHLOSSEN).
- **✓ N7** — commit-msg-Hook `aurik-abnahme-tier`.
- **✓ N8** — `beleg_identity.py` + Witness-Beleg + Build-Ratchet (243 Alt-Belege nur sinkend).
- **✓ N9** — AGENTS.md §3 Parallelbetrieb + `wohlklang_system_gate._belege` getrackt-first.
- **✓ N10** — type-ignore-Ratchet (ohne Grund 3931 / misc 176 nur sinkend).
- **✓ N11** — 26 Bridge-Duplikate zu Re-Exports; Gate `test_bridge_single_definition.py` fail-closed;
  **8 Drift-Paare gebucht** (D-K3-153, Vereinheitlichung = §G15-Abnahme).
- **✓ N12-Teil** — Doku-Konsistenz-Hook + 2 tote Links + Test-Güte-Ratchet (628).

## 4. Laufende Systemnachweise (Agent-Läufe)

- Systemnachweis-Sweep (§G14/§P1-1): **8/10 Titel**, Beleg-Commit nach Titel 10.
- Ganzsong-/Chunked-Parität (D-K3-150): Werkzeug vorhanden, Bericht offen.

## 5. Menschliche Pfade (kein Agent-Ersatz, §4)

A1/A2-Hör-Sitzungen (7 Kanäle fertig), Declip-§4, W-1/BW-V5/material_crnn/N4-
Swap-§4, D-K4-11-Hör-Labels (63 Paare), N-Entscheide (Maintainer), SNYK_TOKEN,
6 Witness-Kanäle: Quellen-Beschaffung. Arbeitspaket:
`docs/guides/MENSCHLICHE_PFADE_20261207.md`.
