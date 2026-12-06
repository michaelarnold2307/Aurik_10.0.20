"""Normativ-Gate N1 (§III.16 (copilot-instructions.md)): Gate-Abdeckung des Produktionspfads auf Dateiebene.

Befund 2026-12-04: sieben Gates prüften den „Produktionspfad“ auf sieben verschiedenen Wurzelmengen (D-K4-13). Die
erste Vereinheitlichung (Commit f228ee0b) verengte `compliance_check.DEFAULT_SRC_DIRS` dabei von `backend` auf
`backend/{core,api,ml,semantic}` — 33 Produktionsdateien (`backend/file_import.py`, `backend/exporter.py`,
`backend/lyrics_guided/` …) fielen aus dem Scope, und ein Substring-Test auf Wurzelnamen merkte es nicht. Dieser
Meta-Test misst deshalb auf Dateiebene und lässt Lücken nur schrumpfen:

* Eine „Einheit“ ist eine Produktionswurzel; `backend/` ist in seine Unterpakete (`backend/core`, `backend/ml` …)
  und die Top-Level-Dateien (`backend/(Dateien)`) zerlegt, damit eine Teilverengung sichtbar wird.
* Abdeckung eines Gates = Einheiten, in denen mindestens eine getrackte Produktionsdatei vom Gate GEPRÜFT wird
  (Skript-Scope; bei Hooks mit Dateiliste zusätzlich der `files`-/`exclude`-Filter). Der Hook-Auslöser zählt nicht:
  die CI-Parität (N2, `.github/CI_GATE_PARITY.md`) führt jedes Gate über den gesamten Baum aus.
* `KNOWN_GAPS` führt je Gate die ungeprüften Einheiten. Der Test verlangt Gleichheit: eine NEUE Lücke bricht ihn, eine
  GESCHLOSSENE ebenso (Eintrag streichen — Ratchet, nur schrumpfend). Die Lücken stehen im Register (D-K4-13).
* Der Produktionspfad ist importabgeschlossen: Importe aus Produktionscode, die außerhalb des kanonischen Pfads
  (`scripts/gate_roots.py`) landen, sind in `KNOWN_OUTSIDE_IMPORTS` geführt.
* Jedes Top-Level-Verzeichnis mit Python-Code ist klassifiziert (Produktionspfad oder bewusst außerhalb).
"""

from __future__ import annotations

import ast
import importlib
import re
import shlex
import subprocess
from functools import cache
from pathlib import Path
from typing import Any

import pytest
import yaml

from scripts.gate_roots import (
    PRODUCTION_DIRS,
    PRODUCTION_EXTRA_DIRS,
    PRODUCTION_EXTRA_FILES,
    PRODUCTION_PREFIXES,
    PRODUCTION_ROOTS,
    is_production_path,
    iter_production_files,
)

pytestmark = pytest.mark.normative

_ROOT = Path(__file__).resolve().parents[2]

# Gates, die allgemeine Produktionsregeln durchsetzen (Domänen-Gates mit Teilbaum-Zweck — calibration-guard =
# Phasen/Denker-Kalibrierung, format-string-/static-value-guard = GUI-/Backend-Werte — stehen nicht hier).
GATES: tuple[str, ...] = (
    "aurik-compliance",
    "aurik-ruff-critical-static-gate",
    "aurik-verboten-linter",
    "aurik-bug-prevention",
    "aurik-code-weakness",
    "aurik-mypy-real-bug-gate",
    "aurik-type-ignore-order",
    "aurik-language-guard",
    "aurik-symbol-duplicates",
    "aurik-wohlklang-gate",
    "aurik-layout-invariant",
    "no-production-stubs",
)

# Importabgeschlossene Extras des Produktionspfads (scripts/gate_roots.py): bisher von fast keinem Gate geprüft.
_EXTRAS = frozenset({*PRODUCTION_EXTRA_FILES, *(d.rstrip("/") for d in PRODUCTION_EXTRA_DIRS)})

# Hook-ID → ungeprüfte Einheiten (Stand 2026-12-05, gemessen). Jede Zeile ist eine bewusste, im SOTA-Defizit-Register
# (D-K4-13) geführte Lücke; Schließen = Zeile streichen.
KNOWN_GAPS: dict[str, frozenset[str]] = {
    "aurik-bug-prevention": frozenset(
        {"backend/(Dateien)", "backend/api", "backend/ml", "backend/semantic"}
        | {"backend/aurik_models", "backend/audio_analysis", "backend/lyrics_guided", "cli", "forensics"}
    )
    | _EXTRAS,
    # 21 mypy-Fehler in den Einheiten (13 var-annotated, 5 attr-defined, 2 no-any-return, 1 assignment); aurik_models
    # fällt durch die pyproject-Regex `models/` (trifft auch `backend/aurik_models/`) aus dem mypy-Lauf.
    "aurik-mypy-real-bug-gate": frozenset(
        {"backend/(Dateien)", "backend/audio_analysis", "backend/aurik_models", "policy", "batch_processor.py"}
    ),
    "aurik-language-guard": frozenset({"plugins", "cli", "forensics"}) | _EXTRAS,
    "aurik-symbol-duplicates": frozenset({"forensics"}) | _EXTRAS,
    "aurik-wohlklang-gate": frozenset({"forensics"}) | _EXTRAS,
    "aurik-layout-invariant": frozenset({"forensics"}) | _EXTRAS,
    "no-production-stubs": frozenset({"denker", "Aurik10", "cli", "forensics"}) | _EXTRAS,
}

# Skript-Scopes, die sich nicht aus einer Modul-Konstante lesen lassen (lokale Variable im Skript). Jeder Eintrag wird
# gegen den Skript-Quelltext geprüft (`test_declared_scopes_match_the_scripts`), damit er nicht still veraltet.
DECLARED_SCRIPT_SCOPE: dict[str, tuple[tuple[str, ...], str]] = {
    "aurik-bug-prevention": (
        ("backend/core/", "plugins/", "Aurik10/", "denker/"),
        ".agents/skills/bug-prevention/scan_anti_patterns.py",
    ),
    "aurik-language-guard": (("backend/", "denker/", "Aurik10/"), "scripts/pre_commit_language_guard.py"),
}

# Top-Level-Verzeichnisse mit Python-Code außerhalb des Produktionspfads (Grund = bewusste Einordnung).
NON_PRODUCTION_DIRS: dict[str, str] = {
    "tests": "Testcode",
    "scripts": "Werkzeuge/Gates/Trainings-Skripte; Produktionsimporte siehe KNOWN_OUTSIDE_IMPORTS",
    "audit": "Audit-Werkzeuge (Schwachstellen-Scanner); Produktionsimporte siehe KNOWN_OUTSIDE_IMPORTS",
    "benchmarks": "Benchmarks und AMRB-Auswertung",
    "models": "Modell-Definitionen + Trainings-Skripte (Gewichte git-ignoriert); Importe siehe KNOWN_OUTSIDE_IMPORTS",
    "golden_samples": "Referenz-/Baseline-Generatoren für Regressionstests",
    "usability": "leeres Paket",
    "rx_autopilot": "VM-/Vergleichs-Automation (RX-12-Parität), kein Produktionspfad",
    "workflow": "Paket ohne Produktionsimporte",
    "processing": "stem_based_processor ohne Produktionsimporte",
    "policy_templates": "Vorlagen + Review-Skript",
    "config": "Beispiel-Konfigurationen/settings.py ohne Produktionsimporte",
    ".agents": "Agent-Skills (bug-prevention-Hook läuft als Gate)",
}

# Produktionsimporte, die außerhalb des kanonischen Pfads landen (Stand 2026-12-05). Schichtungs-Befund: der
# Signalpfad lädt Modell-Architektur aus Trainings-Skripten (`scripts.train_witness_*`) — Register D-K4-13.
KNOWN_OUTSIDE_IMPORTS: frozenset[str] = frozenset(
    {
        "audit.feedback_optimizer",
        "audit.regression_monitor",
        "audit.release_check",
        "audit.user_feedback_analyzer",
        "models.cantus.cantus_model",
        "models.miipher_dit.dit_model",
        "models.symphonia.symphonia_model",
        "scripts.model_inventory",
        "scripts.post_pipeline_forensics",
        "scripts.train_era_crnn",
        "scripts.train_material_crnn",
        "scripts.train_witness_detektor",
        "scripts.train_witness_kopf",
        "scripts.validate_plugin",
    }
)


@cache
def _hooks() -> dict[str, dict[str, Any]]:
    cfg = yaml.safe_load((_ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    return {hook["id"]: hook for repo in cfg["repos"] for hook in repo["hooks"]}


@cache
def _tracked_python_files() -> tuple[str, ...]:
    try:
        done = subprocess.run(
            ["git", "ls-files", "-z", "--", "*.py"], cwd=_ROOT, check=True, capture_output=True, text=True
        )
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("kein Git-Checkout — Dateiebene nicht messbar")
    return tuple(name for name in done.stdout.split("\0") if name)


@cache
def _production_files() -> tuple[str, ...]:
    return tuple(rel for rel in _tracked_python_files() if is_production_path(rel))


def _unit(rel: str) -> str:
    if rel in PRODUCTION_EXTRA_FILES:
        return rel
    parts = rel.split("/")
    if parts[0] == "backend":
        return f"backend/{parts[1]}" if len(parts) > 2 else "backend/(Dateien)"
    return parts[0]


def _under(rel: str, prefixes: tuple[str, ...]) -> bool:
    return any(rel == p or rel.startswith(p.rstrip("/") + "/") for p in prefixes)


def _module_constant(module: str, name: str) -> Any:
    """Modul-Konstante per Import (die Skripte haben `__main__`-Guards; Import hat keine Nebenwirkungen)."""
    return getattr(importlib.import_module(module), name)


def _ast_literal(rel_path: str, name: str) -> Any:
    tree = ast.parse((_ROOT / rel_path).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name:
            if node.value is not None:
                return ast.literal_eval(node.value)
    raise AssertionError(f"{rel_path}: Konstante {name} nicht gefunden")


def _script_scope(gate: str, hook: dict[str, Any]) -> tuple[str, ...] | None:
    """Präfixe, die das Gate-Skript selbst prüft; None = keine Einschränkung durch das Skript."""
    if gate in DECLARED_SCRIPT_SCOPE:
        return DECLARED_SCRIPT_SCOPE[gate][0]
    if gate == "aurik-compliance":
        return tuple(_module_constant("scripts.compliance_check", "DEFAULT_SRC_DIRS"))
    if gate == "aurik-mypy-real-bug-gate":
        return tuple(_module_constant("scripts.check_mypy_real_bugs", "DEFAULT_TARGETS"))
    if gate == "aurik-type-ignore-order":
        tokens = shlex.split(hook["entry"])
        dirs = set(PRODUCTION_DIRS) | {"scripts"}
        return tuple(f"{t}/" if t in dirs else t for t in tokens if t in dirs or t in PRODUCTION_EXTRA_FILES)
    if gate == "no-production-stubs":
        return tuple(_ast_literal("tests/normative/test_no_production_stubs.py", "PRODUCTION_DIRS"))
    if gate in ("aurik-wohlklang-gate", "aurik-layout-invariant"):
        return tuple(_ast_literal("scripts/wohlklang_gate.py", "PRODUCTION_ROOTS"))
    if gate == "aurik-symbol-duplicates":
        return tuple(_ast_literal("scripts/repo_graph.py", "CODE_DIRS"))
    return None


def _checked_by_hook_filter(hook: dict[str, Any], rel: str) -> bool:
    """Hooks MIT Dateiliste prüfen nur die vom `files`-/`exclude`-Filter gewählten Dateien."""
    if not hook.get("pass_filenames", True):
        return True
    pattern, exclude = hook.get("files"), hook.get("exclude")
    if pattern and not re.search(pattern, rel):
        return False
    return not (exclude and re.search(exclude, rel))


def _checked_units(gate: str) -> frozenset[str]:
    hook = _hooks()[gate]
    scope = _script_scope(gate, hook)
    checked = set()
    for rel in _production_files():
        if scope is not None and not _under(rel, scope):
            continue
        if _checked_by_hook_filter(hook, rel):
            checked.add(_unit(rel))
    return frozenset(checked)


def _all_units() -> frozenset[str]:
    return frozenset(_unit(rel) for rel in _production_files())


def test_every_listed_gate_is_a_registered_hook() -> None:
    assert set(GATES) <= set(_hooks()), f"unbekannte Hook-IDs: {sorted(set(GATES) - set(_hooks()))}"
    assert set(KNOWN_GAPS) <= set(GATES), "KNOWN_GAPS nennt ein Gate, das nicht in GATES geführt ist"


def test_the_production_path_is_split_into_meaningful_units() -> None:
    units = _all_units()
    assert {"backend/core", "backend/(Dateien)", "plugins", "Aurik10", "denker", "cli", "forensics"} <= units
    assert "backend/file_import.py" not in units and "backend/(Dateien)" in units


@pytest.mark.parametrize("gate", GATES)
def test_gate_scope_matches_the_documented_gaps(gate: str) -> None:
    missing = _all_units() - _checked_units(gate)
    expected = KNOWN_GAPS.get(gate, frozenset())
    assert missing == expected, (
        f"{gate}: ungeprüfte Produktionseinheiten {sorted(missing)} ≠ dokumentierte Lücken {sorted(expected)}. "
        "Neue Lücke → Gate auf scripts/gate_roots.py ausdehnen oder bewusst in KNOWN_GAPS (+ Register D-K4-13) "
        "führen; geschlossene Lücke → Eintrag in KNOWN_GAPS streichen."
    )


def test_the_core_signal_path_is_checked_by_every_gate() -> None:
    """`backend/core` (der Signalpfad) ist von JEDEM Gate abgedeckt — eine Lücke dort wäre ein blinder Fleck."""
    assert all("backend/core" in _checked_units(g) for g in GATES)


def test_compliance_covers_the_top_level_backend_files_again() -> None:
    """Regress-Pin: die Verengung auf backend/{core,api,ml,semantic} (f228ee0b) darf nicht wiederkehren."""
    checked = _checked_units("aurik-compliance")
    assert {"backend/(Dateien)", "backend/lyrics_guided", "backend/aurik_models", "backend/audio_analysis"} <= checked


def test_declared_scopes_match_the_scripts() -> None:
    for gate, (prefixes, script) in DECLARED_SCRIPT_SCOPE.items():
        text = (_ROOT / script).read_text(encoding="utf-8")
        for prefix in prefixes:
            assert all(f'"{leaf}"' in text for leaf in prefix.strip("/").split("/")), (
                f"{gate}: deklarierter Scope {prefix!r} steht nicht mehr in {script} — DECLARED_SCRIPT_SCOPE nachziehen"
            )


def test_the_canonical_list_itself_is_consistent() -> None:
    assert all((_ROOT / d).is_dir() for d in PRODUCTION_DIRS), "Produktionswurzel fehlt im Repo"
    assert all((_ROOT / f).is_file() for f in PRODUCTION_EXTRA_FILES)
    assert set(PRODUCTION_PREFIXES) == {*PRODUCTION_ROOTS, *PRODUCTION_EXTRA_DIRS, *PRODUCTION_EXTRA_FILES}
    walked = {rel for _path, rel in iter_production_files(_ROOT)}
    assert set(_production_files()) <= walked, "getrackte Produktionsdateien fehlen im kanonischen Iterator"


def test_scanner_and_audit_use_the_canonical_production_path() -> None:
    import sys

    sys.path.insert(0, str(_ROOT / "audit"))
    try:
        import code_weakness_scanner as scanner
    finally:
        sys.path.remove(str(_ROOT / "audit"))
    from scripts import audit_exception_logging as audit

    assert tuple(scanner._PRODUCTION_PREFIXES) == PRODUCTION_PREFIXES
    assert tuple(audit.SCAN_DIRS) == PRODUCTION_DIRS
    assert tuple(audit.SCAN_FILES) == PRODUCTION_EXTRA_FILES


def test_every_top_level_code_directory_is_classified() -> None:
    top_level = {name.split("/")[0] for name in _tracked_python_files() if "/" in name}
    classified = {*PRODUCTION_DIRS, *NON_PRODUCTION_DIRS}
    assert top_level <= classified, (
        f"unklassifizierte Top-Level-Verzeichnisse mit Python-Code: {sorted(top_level - classified)} — in "
        "scripts/gate_roots.py (Produktionspfad) oder NON_PRODUCTION_DIRS (bewusst außerhalb) einordnen"
    )
    stale = set(NON_PRODUCTION_DIRS) - top_level
    assert not stale, f"NON_PRODUCTION_DIRS führt Verzeichnisse ohne Python-Code: {sorted(stale)}"


def _outside_imports() -> set[str]:
    tracked = _tracked_python_files()
    outside_dirs = {name.split("/")[0] for name in tracked if "/" in name} - set(PRODUCTION_DIRS)
    outside_modules = {name[:-3] for name in tracked if "/" not in name} - {f[:-3] for f in PRODUCTION_EXTRA_FILES}
    names = outside_dirs | outside_modules
    found: set[str] = set()
    for path, _rel in iter_production_files(_ROOT):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                found.update(alias.name for alias in node.names if alias.name.split(".")[0] in names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                if node.module.split(".")[0] not in names:
                    continue
                base = Path(*node.module.split("."))
                for alias in node.names:
                    is_submodule = (_ROOT / base / f"{alias.name}.py").is_file()
                    found.add(f"{node.module}.{alias.name}" if is_submodule else node.module)
    return found


def test_the_production_path_is_closed_under_imports() -> None:
    found = _outside_imports()
    assert found == KNOWN_OUTSIDE_IMPORTS, (
        f"neue Außenabhängigkeiten: {sorted(found - KNOWN_OUTSIDE_IMPORTS)}; "
        f"behobene (aus KNOWN_OUTSIDE_IMPORTS streichen): {sorted(KNOWN_OUTSIDE_IMPORTS - found)}. "
        "Produktionscode importiert nur aus dem kanonischen Produktionspfad (scripts/gate_roots.py) — "
        "Modul dorthin verlegen oder bewusst führen (Register D-K4-13)."
    )
