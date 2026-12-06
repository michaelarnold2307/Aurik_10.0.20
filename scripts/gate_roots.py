"""scripts/gate_roots.py — kanonischer Produktionspfad für ALLE Gates (D-K4-13, §III.16 (copilot-instructions.md)).

§G9 (copilot-instructions.md): EINE Quelle. Der „Produktionspfad“ ist die Menge der Verzeichnisse und Dateien, auf die
sich §V4/§V5/§V6/§G5 (copilot-instructions.md) beziehen. Befund 2026-12-04: sieben Gates nutzten sieben verschiedene
Wurzelmengen — Regeln liefen auf einem Teilbaum, der Rest blieb ungeprüft. Seitdem gilt:

* Jedes Gate, das den Produktionspfad prüft, nutzt diese Liste oder deckt sie vollständig ab. Der Meta-Test
  `tests/normative/test_gate_scope_covers_production_roots.py` verifiziert das fail-closed auf Dateiebene
  (Hook-Auslöser × Skript-Scope); eine bewusste Lücke steht in dessen `KNOWN_GAPS` und im SOTA-Defizit-Register
  (D-K4-13) — Lücken dürfen nur schrumpfen.
* `backend/` gilt als Ganzes (§III.14 (copilot-instructions.md)). Die Verengung auf `backend/{core,api,ml,semantic}`
  (Commit f228ee0b) nahm 33 Produktionsdateien (u. a. `backend/file_import.py`, `backend/exporter.py`,
  `backend/lyrics_guided/`) aus dem Compliance-Scope; der Substring-Meta-Test merkte das nicht. Zurückgenommen.
* Der Produktionspfad ist importabgeschlossen: `policy/`, `chain_templates/`, `batch_processor.py` und
  `start_aurik_90.py` liegen außerhalb der Wurzeln, werden aber von GUI/Backend importiert bzw. als Einstieg gestartet.

Vendor-Code (`_vendor*`), Tests, Caches und virtuelle Umgebungen gehören nie zum Produktionspfad; ebenso Trainings-
Skripte unter `*/models/` (z. B. `backend/models/*/train_*.py`) — sie liegen nicht im Signalpfad.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path

logger = logging.getLogger(__name__)

# Kanonische Produktions-Wurzeln (relativ zum Repo-Root, Präfix-Form mit „/“ für `str.startswith`).
PRODUCTION_ROOTS: tuple[str, ...] = (
    "backend/",
    "denker/",
    "forensics/",
    "plugins/",
    "Aurik10/",
    "cli/",
)
# Von Produktionscode importierte bzw. als Einstieg gestartete Module außerhalb der Wurzeln (Importabschluss).
PRODUCTION_EXTRA_DIRS: tuple[str, ...] = ("policy/", "chain_templates/")
PRODUCTION_EXTRA_FILES: tuple[str, ...] = ("batch_processor.py", "start_aurik_90.py")

# Verzeichnisnamen ohne „/“ (für `Path`/`os.walk`) und Präfixe für `str.startswith` auf relativen POSIX-Pfaden.
PRODUCTION_DIRS: tuple[str, ...] = tuple(p.rstrip("/") for p in (*PRODUCTION_ROOTS, *PRODUCTION_EXTRA_DIRS))
PRODUCTION_PREFIXES: tuple[str, ...] = (*PRODUCTION_ROOTS, *PRODUCTION_EXTRA_DIRS, *PRODUCTION_EXTRA_FILES)

# Nicht-Produktions-Wurzeln (Tests/Tools — nicht in Produktions-Gates, aber in CI)
NON_PRODUCTION_ROOTS: tuple[str, ...] = (
    "tests/",
    "scripts/",
)

# Alle Wurzeln die mindestens ein Gate abdecken sollte
ALL_ROOTS: tuple[str, ...] = PRODUCTION_ROOTS + NON_PRODUCTION_ROOTS

# Verzeichnisnamen, die unterhalb einer Wurzel nie zum Produktionspfad zählen.
EXCLUDED_DIR_NAMES: frozenset[str] = frozenset(
    {".git", "__pycache__", ".venv", ".venv_aurik", "node_modules", "models", "temp_repro", "tests"}
)


def is_vendor_path(rel_posix: str) -> bool:
    """True für mitgelieferten Drittanbieter-Code (`_vendor*`), der unverändert bleibt."""
    return any(part.startswith("_vendor") for part in rel_posix.split("/"))


def is_production_path(rel_posix: str) -> bool:
    """True, wenn der relative POSIX-Pfad im Produktionspfad liegt (Wurzel, kein Vendor/Test/Cache)."""
    if rel_posix in PRODUCTION_EXTRA_FILES:
        return True
    parts = rel_posix.split("/")
    if parts[0] not in PRODUCTION_DIRS:
        return False
    if is_vendor_path(rel_posix):
        return False
    if any(part in EXCLUDED_DIR_NAMES or part.startswith((".venv", "test_")) for part in parts[:-1]):
        return False
    return not parts[-1].startswith("test_")


def iter_production_files(repo_root: Path) -> Iterator[tuple[Path, str]]:
    """Yieldet (Pfad, relativer POSIX-Pfad) aller Python-Dateien des Produktionspfads, sortiert."""
    for directory in PRODUCTION_DIRS:
        base = repo_root / directory
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.py")):
            rel = path.relative_to(repo_root).as_posix()
            if is_production_path(rel):
                yield path, rel
    for name in PRODUCTION_EXTRA_FILES:
        path = repo_root / name
        if path.is_file():
            yield path, name
