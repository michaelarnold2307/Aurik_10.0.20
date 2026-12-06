"""Ratchet-Baselines — Zahlen dürfen nur sinken (N6/N10/N11/N12, §G9 (copilot-instructions.md)).

Ein Ratchet hält einen bekannten Bestand an Schulden fest und verbietet jeden Zuwachs. Er ersetzt weder die Regel noch
den Abbau — er verhindert, dass der Bestand unbemerkt wächst, während Einzelfälle abgebaut werden. Gemessen wird
deterministisch aus dem Quelltext (AST/Regex, keine Laufzeit); die Baseline liegt in
`tests/normative/ratchet_baselines.json` (ein Schlüssel je Zeile, zeilenweise mergebar; bewusst nicht unter `data/`,
das `.gitignore` ausschließt).

Ratchets:
  live_ram       Live-RAM-/Swap-Lesestellen im Produktionspfad (§G5 (copilot-instructions.md) Last-Unabhängigkeit, N6)
  unseeded_rng   ungeseedete Generator-Konstruktionen im Produktionspfad (§G5 (copilot-instructions.md), N6)
  type_ignore    `# type: ignore` ohne Begründung bzw. mit `[misc]` im Produktionspfad (N10)
  v6_pegel       Handler, die einen Fallback nennen, ihn aber nur auf debug/info melden (§V6 (copilot-instructions.md), N5)
  vacuous_tests  Tests ohne erkennbare Prüfung bzw. `assert True` (N12)
  bridge         doppelt definierte und verwaiste öffentliche Bridge-Funktionen (§G9 (copilot-instructions.md), N11)

Nutzung:
  python scripts/ratchet_baselines.py --check    # Exit 1 bei Zuwachs; meldet Spielraum zum Senken
  python scripts/ratchet_baselines.py --write    # Baseline auf den aktuellen Stand setzen (nur nach Abbau!)
  python scripts/ratchet_baselines.py --json     # aktuelle Messung ausgeben
"""

from __future__ import annotations

import argparse
import ast
import json
import logging
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

try:
    from scripts.gate_roots import iter_production_files
except ImportError:  # Standalone-Aufruf (sys.path[0] = scripts/)
    from gate_roots import iter_production_files

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
BASELINE_PATH = ROOT / "tests" / "normative" / "ratchet_baselines.json"
SCHEMA = "aurik.ratchets/1"

LIVE_RAM_RX = re.compile(r"virtual_memory\(\)\.(?:available|percent)|\.available\s*/|swap_memory\(\)")
TYPE_IGNORE_RX = re.compile(r"#\s*type:\s*ignore(\[[^\]]*\])?\s*(.*)$")
_RNG_CONSTRUCTORS = frozenset({"default_rng", "RandomState", "Random", "SeedSequence"})
BRIDGE_MODULES = (
    "bridge.py",
    "bridge_core.py",
    "bridge_audio.py",
    "bridge_quality.py",
    "bridge_pipeline.py",
    "bridge_export.py",
    "bridge_cache.py",
    "bridge_infrastructure.py",
    "bridge_calibration_data.py",
)
_ASSERT_LIKE_PREFIXES = ("assert", "check", "verify", "expect", "validate", "ensure")
_ASSERT_LIKE_NAMES = frozenset({"fail", "raises", "warns", "approx", "skip", "xfail", "importorskip"})
_CONTEXT_CHECKS = frozenset({"raises", "warns", "assertRaises", "assertWarns", "catch_warnings"})


def _call_name(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return ""


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _parse(text: str) -> ast.AST | None:
    try:
        return ast.parse(text)
    except SyntaxError:
        return None


# ── Messungen ────────────────────────────────────────────────────────────────────────────────────────────────────


def measure_live_ram(files: list[tuple[str, str]]) -> dict[str, int]:
    """Lesestellen je Datei (Kommentarzeilen ausgenommen); `files` = (relativer Pfad, Text)."""
    counts: dict[str, int] = {}
    for rel, text in files:
        hits = sum(1 for line in text.splitlines() if not line.lstrip().startswith("#") and LIVE_RAM_RX.search(line))
        if hits:
            counts[rel] = hits
    return counts


def measure_unseeded_rng(trees: list[tuple[str, ast.AST]]) -> dict[str, int]:
    """Generator-Konstruktionen ohne Seed (`default_rng()`, `RandomState()`, `Random()`, `…(None)`)."""
    counts: dict[str, int] = {}
    for rel, tree in trees:
        hits = 0
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or _call_name(node) not in _RNG_CONSTRUCTORS:
                continue
            no_args = not node.args and not node.keywords
            none_arg = (
                len(node.args) == 1
                and not node.keywords
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value is None
            )
            hits += int(no_args or none_arg)
        if hits:
            counts[rel] = hits
    return counts


def measure_type_ignore(files: list[tuple[str, str]]) -> dict[str, dict[str, int]]:
    """`# type: ignore` ohne Begründung (nichts hinter dem Code) bzw. mit `[misc]` je Datei."""
    no_reason: Counter[str] = Counter()
    misc: Counter[str] = Counter()
    for rel, text in files:
        for line in text.splitlines():
            match = TYPE_IGNORE_RX.search(line)
            if not match:
                continue
            reason = (match.group(2) or "").strip().lstrip("#").strip()
            if not reason:
                no_reason[rel] += 1
            if match.group(1) and "misc" in match.group(1):
                misc[rel] += 1
    return {"no_reason": dict(sorted(no_reason.items())), "misc": dict(sorted(misc.items()))}


def measure_v6_pegel(trees: list[tuple[str, ast.AST, list[str]]]) -> dict[str, int]:
    """Handler mit Fallback-Meldung nur auf debug/info (§V6 (copilot-instructions.md), N5) — gezählt über den Scanner."""
    sys.path.insert(0, str(ROOT / "audit"))
    try:
        from code_weakness_scanner import low_level_fallback_handlers
    finally:
        sys.path.pop(0)
    counts: dict[str, int] = {}
    for rel, tree, lines in trees:
        hits = len(low_level_fallback_handlers(tree, lines))
        if hits:
            counts[rel] = hits
    return counts


def _has_check(fn: ast.AST) -> bool:
    for node in ast.walk(fn):
        if isinstance(node, (ast.Assert, ast.Raise)):
            return True
        if isinstance(node, ast.Call):
            name = _call_name(node)
            low = name.lower()
            if low.startswith(_ASSERT_LIKE_PREFIXES) or low in _ASSERT_LIKE_NAMES or "assert" in low:
                return True
        if isinstance(node, ast.With):
            for item in node.items:
                expr = item.context_expr
                if isinstance(expr, ast.Call) and _call_name(expr) in _CONTEXT_CHECKS:
                    return True
    return False


def _is_assert_true(fn: ast.AST) -> bool:
    return any(
        isinstance(node, ast.Assert) and isinstance(node.test, ast.Constant) and node.test.value is True
        for node in ast.walk(fn)
    )


def measure_vacuous_tests(trees: list[tuple[str, ast.AST]]) -> dict[str, dict[str, int]]:
    """Testfunktionen ohne erkennbare Prüfung (AST-Heuristik) bzw. mit `assert True`, je Datei."""
    no_assertion: Counter[str] = Counter()
    assert_true: Counter[str] = Counter()
    for rel, tree in trees:
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                if not _has_check(node):
                    no_assertion[rel] += 1
                if _is_assert_true(node):
                    assert_true[rel] += 1
    return {"no_assertion": dict(sorted(no_assertion.items())), "assert_true": dict(sorted(assert_true.items()))}


def measure_bridge(api_dir: Path, reference_texts: list[tuple[str, str]]) -> dict[str, Any]:
    """Doppelt definierte (bridge.py + Schwestermodul) und verwaiste öffentliche Bridge-Funktionen."""
    defs: dict[str, set[str]] = {}
    for module in BRIDGE_MODULES:
        path = api_dir / module
        if not path.is_file():
            continue
        tree = _parse(_read(path))
        if tree is None:
            continue
        for node in getattr(tree, "body", []):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
                defs.setdefault(node.name, set()).add(module)
    public = sorted(name for name, modules in defs.items() if "bridge.py" in modules)
    duplicates = {name: sorted(defs[name] - {"bridge.py"}) for name in public if len(defs[name]) > 1}
    outside = "\n".join(text for rel, text in reference_texts if not Path(rel).name.startswith("bridge"))
    orphans = sorted(name for name in public if not re.search(rf"\b{re.escape(name)}\b", outside))
    return {"public_functions": len(public), "duplicates": duplicates, "orphans": orphans}


# ── Gesamtmessung ───────────────────────────────────────────────────────────────────────────────────────────────


def measure_all(repo_root: Path = ROOT) -> dict[str, Any]:
    """Misst alle Ratchets in einem Durchlauf über Produktionspfad, Tests und Bridge."""
    prod: list[tuple[str, str]] = []
    prod_trees: list[tuple[str, ast.AST]] = []
    prod_trees_lines: list[tuple[str, ast.AST, list[str]]] = []
    for path, rel in iter_production_files(repo_root):
        text = _read(path)
        prod.append((rel, text))
        tree = _parse(text)
        if tree is not None:
            prod_trees.append((rel, tree))
            prod_trees_lines.append((rel, tree, text.splitlines()))

    test_trees: list[tuple[str, ast.AST]] = []
    reference: list[tuple[str, str]] = list(prod)
    for path in sorted((repo_root / "tests").rglob("*.py")) if (repo_root / "tests").is_dir() else []:
        rel = path.relative_to(repo_root).as_posix()
        text = _read(path)
        reference.append((rel, text))
        if Path(rel).name.startswith("test_"):
            tree = _parse(text)
            if tree is not None:
                test_trees.append((rel, tree))
    for path in sorted((repo_root / "scripts").glob("*.py")) if (repo_root / "scripts").is_dir() else []:
        reference.append((path.relative_to(repo_root).as_posix(), _read(path)))

    return {
        "schema": SCHEMA,
        "live_ram": measure_live_ram(prod),
        "unseeded_rng": measure_unseeded_rng(prod_trees),
        "type_ignore": measure_type_ignore(prod),
        "v6_pegel": measure_v6_pegel(prod_trees_lines),
        "vacuous_tests": measure_vacuous_tests(test_trees),
        "bridge": measure_bridge(repo_root / "backend" / "api", reference),
    }


# ── Vergleich ───────────────────────────────────────────────────────────────────────────────────────────────────


def _compare_counts(name: str, current: dict[str, int], baseline: dict[str, int]) -> tuple[list[str], int]:
    """Regressionen (Zuwachs/neue Datei) und der Spielraum (Summe der Unterschreitungen)."""
    regressions = [
        f"{name}: {key} {baseline.get(key, 0)} → {value}"
        for key, value in sorted(current.items())
        if value > baseline.get(key, 0)
    ]
    slack = sum(max(0, base - current.get(key, 0)) for key, base in baseline.items())
    return regressions, slack


def compare(current: dict[str, Any], baseline: dict[str, Any]) -> tuple[list[str], dict[str, int]]:
    """Vergleicht Messung und Baseline; Rückgabe: (Regressionen, Spielraum je Ratchet)."""
    regressions: list[str] = []
    slack: dict[str, int] = {}
    for name in ("live_ram", "unseeded_rng", "v6_pegel"):
        reg, sl = _compare_counts(name, current.get(name, {}), baseline.get(name, {}))
        regressions += reg
        slack[name] = sl
    for name in ("type_ignore", "vacuous_tests"):
        total_slack = 0
        for part, now in current.get(name, {}).items():
            reg, sl = _compare_counts(f"{name}.{part}", now, baseline.get(name, {}).get(part, {}))
            regressions += reg
            total_slack += sl
        slack[name] = total_slack
    cur_bridge, base_bridge = current.get("bridge", {}), baseline.get("bridge", {})
    base_dups = base_bridge.get("duplicates", {})
    for func, modules in sorted(cur_bridge.get("duplicates", {}).items()):
        new = sorted(set(modules) - set(base_dups.get(func, [])))
        if new:
            regressions.append(f"bridge: {func} jetzt auch in {', '.join(new)} definiert")
    for func in sorted(set(cur_bridge.get("orphans", [])) - set(base_bridge.get("orphans", []))):
        regressions.append(f"bridge: {func} ist verwaist (kein Aufrufer, kein Test)")
    slack["bridge"] = (
        sum(len(mods) for mods in base_dups.values())
        - sum(len(mods) for mods in cur_bridge.get("duplicates", {}).values())
        + len(set(base_bridge.get("orphans", [])) - set(cur_bridge.get("orphans", [])))
    )
    return regressions, slack


def load_baseline(path: Path = BASELINE_PATH) -> dict[str, Any]:
    if not path.is_file():
        return {}
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def render(measurement: dict[str, Any]) -> str:
    """Zeilenweise Serialisierung (ein Schlüssel je Zeile) — mergebar und diff-freundlich."""
    return json.dumps(measurement, indent=1, ensure_ascii=False, sort_keys=True) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ratchet-Baselines messen und prüfen")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Exit 1 bei Zuwachs gegenüber der Baseline")
    mode.add_argument("--write", action="store_true", help="Baseline auf den aktuellen Stand setzen")
    mode.add_argument("--json", action="store_true", help="aktuelle Messung ausgeben")
    args = parser.parse_args(argv)

    current = measure_all()
    if args.json:
        sys.stdout.write(render(current))
        return 0
    if args.write:
        BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
        BASELINE_PATH.write_text(render(current), encoding="utf-8")
        sys.stdout.write(f"Baseline geschrieben: {BASELINE_PATH.relative_to(ROOT)}\n")
        return 0
    regressions, slack = compare(current, load_baseline())
    for line in regressions:
        sys.stdout.write(f"REGRESSION {line}\n")
    free = {name: value for name, value in slack.items() if value}
    if free:
        sys.stdout.write(f"Spielraum zum Senken der Baseline (--write nach dem Abbau): {free}\n")
    return 1 if regressions else 0


if __name__ == "__main__":
    raise SystemExit(main())
