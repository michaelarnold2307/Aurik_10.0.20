"""Build-Identität für Belege (N8, §G5/§v10.802 (copilot-instructions.md)).

„Gleiche Version ⇒ gleicher Output“ ist ohne Build-ID nicht prüfbar: mehrere Code-Commits trugen dieselbe
`version.py`-Nummer, und Kampagnen-Belege verwiesen nur auf 10.14.0. Jeder Beleg (Messung, Sweep, Evidenzbericht)
trägt deshalb Commit-Hash und Dirty-Flag neben der Versionsnummer; verglichen wird nur bei gleichem Hash.

    from scripts.build_identity import build_identity
    payload["build"] = build_identity()      # {"version": "10.14.0", "commit": "<40 hex>", "dirty": False}

`dirty=True` heißt: getrackte Dateien weichen vom Commit ab — der Beleg ist dann nur als Arbeitsstand gültig.
"""

from __future__ import annotations

import logging
import re
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
_VERSION_RX = re.compile(r"""^__version__\s*=\s*["']([^"']+)["']""", re.MULTILINE)


def _git(*args: str, cwd: Path) -> str | None:
    try:
        proc = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return proc.stdout


def _version(repo_root: Path) -> str:
    """Liest die Versionsnummer aus `backend/core/version.py` (Single Source of Truth), ohne das Backend zu importieren."""
    path = repo_root / "backend" / "core" / "version.py"
    try:
        match = _VERSION_RX.search(path.read_text(encoding="utf-8"))
    except OSError:
        return "unbekannt"
    return match.group(1) if match else "unbekannt"


def build_identity(repo_root: Path = ROOT) -> dict[str, str | bool]:
    """Version, Commit-Hash und Dirty-Flag des Arbeitsstands (außerhalb von Git: commit=unbekannt)."""
    commit = (_git("rev-parse", "HEAD", cwd=repo_root) or "").strip()
    status = _git("status", "--porcelain", "--untracked-files=no", cwd=repo_root)
    if not commit:
        logger.warning("§V6 (copilot-instructions.md) Build-Identität: keine Git-Umgebung — Commit unbekannt")
    return {
        "version": _version(repo_root),
        "commit": commit or "unbekannt",
        "dirty": bool(status.strip()) if status is not None else True,
    }
