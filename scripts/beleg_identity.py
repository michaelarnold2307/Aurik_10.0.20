"""scripts/beleg_identity.py — N8 Build-Identität für Belege (gemeinsamer Helper).

Norm-Vorschlag N8 (gebunden an §G5 (copilot-instructions.md) „gleiche Version
⇒ gleicher Output“): Jeder maschinenlesbare Beleg trägt Commit-Hash und
dirty-Flag NEBEN `version.py` — verglichen wird nur bei gleichem Hash. Dieser
Helper ist die EINE Quelle dafür; Beleg-Schreiber rufen `beleg_meta(schema=…)`
auf und bekommen den `build`-Block automatisch.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent


def build_identity(root: Path | None = None) -> dict[str, Any]:
    """Commit-Hash + dirty-Flag des Arbeitsbaums (report-only, kein Flag-Flip)."""
    root = root or _ROOT
    commit = "unbekannt"
    dirty = True
    try:
        commit = (
            subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=root,
                capture_output=True,
                text=True,
                check=False,
            ).stdout.strip()
            or "unbekannt"
        )
    except Exception:
        commit = "unbekannt"
    try:
        dirty = (
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=root,
                capture_output=True,
                text=True,
                check=False,
            ).stdout.strip()
            != ""
        )
    except Exception:
        dirty = True
    return {"commit": commit, "dirty": dirty}


def beleg_meta(schema: str, **extra: Any) -> dict[str, Any]:
    """Grundgerüst eines Belegs: Schema + Build-Identität + Zusatzfelder."""
    meta: dict[str, Any] = {"schema": schema, "build": build_identity()}
    meta.update(extra)
    return meta
