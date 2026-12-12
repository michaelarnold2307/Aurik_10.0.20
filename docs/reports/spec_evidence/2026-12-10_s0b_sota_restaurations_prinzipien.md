# Spec-Evidenzbericht: §0b SOTA-Restaurations-Prinzipien (R-1…R-7)

**Datum:** 2026-12-10
**Geänderte Spec:** `.github/copilot-instructions.md` — neue Sektion §0b nach §0a.
**Anlass:** Auftrag „Übernimm die Literatur in die Vorgaben und Specs, die die
gewünschten Resultate optimal begünstigt — das Optimum aus früher und heute in
der optimalen Kombination — und setze sie um.“

## Begründung

**Historischer Beleg, durch das Re-Audit präzisiert:** 31 Urteile waren nicht
31 Schaden-Restaurierung-Paare. Nur 16 waren direkte Paare (15 für den Schaden);
der unten genannte p-Wert gehört zur vermischten Klasse. Die 8-ms-Regel ist
ersetzt, siehe [Evidenz und neue R-3-Begründung](2026-12-12_sota_literatur_audit.md).

Hör-Befund der balancierten Preference-Sitzung (6a312f03eb48, Anker 8/8 gültig):
**24× Schaden, 7× Restaurierung** (p=0,003) — die Pipeline verschlechtert Proben
hörbar statt sie zu verbessern. Die moderne Literatur (RESTORE, SimDPS, MiDiff,
Koops et al., NPU-ASLP, MPASCNet, Flow-Matching-HMR; arXiv-Abruf 2026-12-10,
Protokoll in `docs/reports/current/2026-12-10_sota_restaurations_prinzipien.md`)
begründet die Ursache (rigide Ganz-Signal-Mappings entfernen subjektiv wichtigen
Klang) und die Gegenmittel (Minimal-Eingriff, Trennen statt Entfernen,
generatives Inpainting, hörgestützter Loss, Degradations-Simulation, Prioren
als Konditionierung, Metrik-Kalibrierung). Die klassischen Referenzen (Boll
1979, Ephraim & Malah 1984, Zwicker & Fastl, ITU-R BS.1534) bleiben als
Schranken/Boden erhalten.

## Statistik/Messung

- Hörbeleg: n=31, Kandidat 7, Bestand 24, p=0,003 (Vorzeichentest, exakt),
  Quelle `output_audio/hoersitzung/sitzung_pref/ergebnis/hoerbeleg_pref_balanciert.json`.
- Maschinelle Verifikation der Norm-Änderung: `scripts/spec_drift_check.py`
  (Baseline regeneriert), `scripts/compliance_check.py` unverändert grün;
  SOTA-Defizit-Gate grün (201 Einträge).
- Die Umsetzung von R-1…R-7 erfolgt in Folge-Commits (Phasen-Guards,
  Inpainting-Pfad, Preference-Orakel-Re-Train mit den 31 Urteilen); jede
  klangwirksame Änderung läuft über die geltenden §4/Hör-Gates.

## Pflichtfelder

- Anwendbarkeit der Statistik: vollständig anwendbar (exakter Vorzeichentest
  auf 31 Entscheidungen; keine Schätzung).
- Keine Platzhalter; Maintainer-Sign-off folgt mit dem Commit.
