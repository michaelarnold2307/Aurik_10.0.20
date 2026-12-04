"""Normativ-Gate §V5/§V6 (copilot-instructions.md): Produktionspfad ohne HIGH-Funde des Schwachstellen-Scanners.

Der Hook `aurik-code-weakness` blockt seit 2026-12-04 ab Schweregrad `high` (vorher nur `critical`). Dieser Test hält
dieselbe Aussage auch ohne Pre-Commit (CI) und schnell: nur die Produktionswurzeln, ohne den venv-Durchlauf des
Vollscans. Befund 2026-12-04: der Scan lief nur auf backend/ und denker/ — plugins/ (dort liegen die ML→DSP-
Fallbacks), Aurik10/, cli/ und forensics/ waren ungeprüft (54 §V6-Funde, davon u. a. ein Rausch-Ersatz in
AudioLDM2, „Mix als Stems“ in Demucs, stilles Original-Passthrough in MIIPHER-DiT).
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "audit"))

import code_weakness_scanner as scanner

_PRODUCTION_ROOTS = ("backend", "denker", "plugins", "Aurik10", "cli", "forensics")


def _production_files() -> list[tuple[Path, str]]:
    files: list[tuple[Path, str]] = []
    for top in _PRODUCTION_ROOTS:
        for path in sorted((_ROOT / top).rglob("*.py")):
            rel = path.relative_to(_ROOT).as_posix()
            parts = Path(rel).parts
            if any(p in scanner._SKIP_DIRS or p.startswith(".venv") for p in parts):
                continue
            if scanner._is_vendor_path(rel) or scanner._is_test_path(rel):
                continue
            files.append((path, rel))
    return files


@pytest.mark.normative
@pytest.mark.timeout(240)
def test_production_tree_has_no_high_v5_v6_findings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scanner, "_PER_FILE_AST_CAP", 10_000)  # kein Verdecken durch den Pro-Datei-Deckel
    files = _production_files()
    assert len(files) > 1000, "zu wenige Produktionsdateien gefunden — Wurzeln/Arbeitsverzeichnis prüfen"

    high: list[str] = []
    for path, rel in files:
        text = path.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        found = scanner._check_dither(rel, text, lines) + scanner._check_ast_rules(rel, tree, lines, {})
        high += [f"{f.rule_id} {f.file}:{f.line}  {f.evidence}" for f in found if f.severity in ("high", "critical")]

    assert not high, (
        "§V5/§V6 (copilot-instructions.md): Funde im Produktionspfad — loggen (logger.warning + Grund), float32 statt int16 schreiben oder "
        "mit `# no-log: <Grund>` begründen:\n" + "\n".join(high[:30])
    )
