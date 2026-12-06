"""Normativ-Gate: Silent-Failure-Verbot im Produktionscode (§V6/V74 (copilot-instructions.md)).

`except Exception: pass` ohne jedes Logging macht ML→DSP-Fallbacks und Sicherheitsprüfungen unsichtbar
(Muster: PANNs-`_model_loaded`-Bug, 6 Monate unentdeckt). `scripts/audit_exception_logging.py` klassifiziert
jeden `except Exception`-Block (sowie bare `except:` und `except BaseException`) im gesamten Produktionspfad —
backend, denker, plugins, Aurik10, cli, forensics (§III.14 (copilot-instructions.md)); ❌ = nur `pass`/leer.
Stand 2026-12-03: 9 Funde in backend/ behoben; 2026-12-04: Geltungsbereich auf plugins/Aurik10/cli/forensics
erweitert (12 weitere Funde behoben) — dieses Gate hält die Null fest.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.gate_roots import PRODUCTION_DIRS, PRODUCTION_EXTRA_FILES

_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.normative
def test_audit_scope_covers_all_production_roots() -> None:
    """Der Audit-Geltungsbereich darf nicht hinter dem Produktionspfad zurückbleiben (Ungoverned-Path, K4)."""
    from scripts.audit_exception_logging import SCAN_DIRS, SCAN_FILES, SKIP_PATTERNS

    assert tuple(SCAN_DIRS) == PRODUCTION_DIRS, "SCAN_DIRS weicht vom Produktionspfad ab"
    assert tuple(SCAN_FILES) == PRODUCTION_EXTRA_FILES, "SCAN_FILES weicht vom Produktionspfad ab"
    assert "_vendor" in SKIP_PATTERNS, "Vendor-Code (Drittanbieter, MIT) bleibt unangetastet"


@pytest.mark.normative
@pytest.mark.timeout(240)
def test_no_silent_except_pass_in_production(monkeypatch: pytest.MonkeyPatch) -> None:
    """Kein `except Exception: pass` ohne Logging im gesamten Produktionspfad."""
    monkeypatch.chdir(_ROOT)  # das Audit scannt relativ zum Arbeitsverzeichnis
    from scripts.audit_exception_logging import scan_all

    result = scan_all()

    silent = [f"{f['file']}:{f['line']}" for f in result["results"] if f["classification"] == "❌"]
    assert result["files_scanned"] > 500, "Audit scannt zu wenige Dateien — Arbeitsverzeichnis/SCAN_DIRS prüfen"
    assert silent == [], "Silent-Failures (nur pass) — logger.debug(..., exc_info=True) ergänzen: " + ", ".join(silent)
