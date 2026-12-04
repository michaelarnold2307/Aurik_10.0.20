"""Normativ-Gate: Silent-Failure-Verbot im Produktionscode (§V6/V74 (copilot-instructions.md)).

`except Exception: pass` ohne jedes Logging macht ML→DSP-Fallbacks und Sicherheitsprüfungen unsichtbar
(Muster: PANNs-`_model_loaded`-Bug, 6 Monate unentdeckt). `scripts/audit_exception_logging.py` klassifiziert
jeden `except Exception`-Block in `backend/` und `denker/`; ❌ = nur `pass`/leer. Stand 2026-12-03: 9 Funde
behoben (Lyrics-Qt-Rendering, MQA-BIR, SFT-Blend, Material-Floor, 3× UV3-Sanity/Budget, Startup-Zoo, phase_42),
jetzt 0 — dieses Gate hält die Null fest. Das Audit ist bisher in keinem Hook/CI-Job verdrahtet gewesen.
"""

from __future__ import annotations

from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.normative
@pytest.mark.timeout(240)
def test_no_silent_except_pass_in_production(monkeypatch: pytest.MonkeyPatch) -> None:
    """Kein `except Exception: pass` ohne Logging in `backend/` und `denker/`."""
    monkeypatch.chdir(_ROOT)  # das Audit scannt relativ zum Arbeitsverzeichnis
    from scripts.audit_exception_logging import scan_all

    result = scan_all()

    silent = [f"{f['file']}:{f['line']}" for f in result["results"] if f["classification"] == "❌"]
    assert result["files_scanned"] > 500, "Audit scannt zu wenige Dateien — Arbeitsverzeichnis/SCAN_DIRS prüfen"
    assert silent == [], "Silent-Failures (nur pass) — logger.debug(..., exc_info=True) ergänzen: " + ", ".join(silent)
