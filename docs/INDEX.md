# Aurik 10 — Dokumentationsindex

Dokumentation für Aurik 10. Der aktuelle Versionsstand steht im [Changelog](../CHANGELOG.md).

## Normativer Vorrang

Bei Abweichungen zwischen Einzel-Dokumenten und Spezifikation gilt die
normative Kette aus `AGENTS.md` §1 — in dieser Reihenfolge maßgeblich:

1. `.github/copilot-instructions.md` (Gebote/Verbote, DSP-Regeln, Startup-Vertrag)
2. `.github/VERBOTEN.md` (V01–V52, Linter-Quelle)
3. `.github/instructions/` — `hoerordnung.instructions.md` (Hör-Entscheidungen)
   und Domain-Regeln (pipeline, phases, dsp, musical_goals, tests)
4. `.github/specs/` (01–22 + versionierte v10.xx; kanonischer Index: `00_SPEC_INDEX.md`)
5. `.github/GEBOTE.md` (Referenzkatalog; keine Tool-Enforcement)

## Kernfakten

- Phasen: [Produktionsmodule](../backend/core/phases/) und [Phasen-Spec](../.github/specs/06_phases_system.md)
- Musical Goals: 15 (Spec 01)
- DefectTypes: 65; [Abdeckungsprüfung](../scripts/defect_coverage_check.py) für Harness und Phasen-Zuordnung (kein Reparatur- oder Hörnachweis)

## Release-Must-Leitplanken

- Desktop-only (Linux AppImage, Windows 10/11)
- 100 % offline nach Installation
- Endnutzer-Workflow: One-Button mit Moduswahl `Restoration` oder `Studio 2026`
- Kanonischer Vertrag: Bridge -> AurikDenker.denke -> export_guard

## Startpunkte

### Fuer Anwender

- [Installations-Guide](guides/INSTALLATION.md)
- [Benutzerhandbuch](guides/USER_GUIDE.md)
- [Konfigurations-Guide](guides/CONFIGURATION.md)
- [Troubleshooting](guides/TROUBLESHOOTING.md)

### Fuer Entwicklung und Audit

- [KI-Agent Integration Guide](KI-AGENT-INTEGRATION-GUIDE.md)
- [Python API](api/PYTHON_API.md)
- [Architektur-Ueberblick](architecture/ARCHITECTURE.md)
- [Phasen-Ueberblick](architecture/PHASES_OVERVIEW.md)
- [Pipeline-Analyse](architecture/PIPELINE_FLOW_ANALYSIS.md)
- [CI/CD](CI_CD.md)
- [Testing Guide (inkl. Gate-Runbook)](development/TESTING.md)
- [GO/NO-GO-Entscheidungsprotokoll](guides/GO_NO_GO_DECISION_PROTOCOL.md)
- [Spec-Evidenzberichte](reports/spec_evidence/README.md)
- [Mess- und Auditberichte](reports/current/)

## Kanonischer Vertragsfluss (Kurz)

```text
Import (Bridge) -> Voranalyse -> AurikDenker.denke -> Holistic Gates -> export_guard
```

## Legacy-Regel

Historische Dokumente mit v2-/Server-/Docker-Produktpfaden sind nur als
`LEGACY_NON_RELEASE` zu betrachten, sofern sie nicht auf den kanonischen Vertrag
aktualisiert wurden.
