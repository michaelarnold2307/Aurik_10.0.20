"""CI-Parität der Pre-Commit-Gates (N2, §III.16 (copilot-instructions.md), AGENTS.md §2).

Befund 2026-12-04: Von 55 lokalen Gates lief nur eine Handvoll real in CI — wer `--no-verify`, `SKIP=` oder einen
Worktree ohne installierte Hooks nutzte, umging den Rest unbemerkt (und eine rote CI blieb unbemerkt, weil kein Gate
sie vorab zeigte). Seitdem gilt: jedes Gate hat in `.github/CI_GATE_PARITY.md` genau eine Zeile — CI-Tier `ci-lite`
(schnell, jeder Push/PR) oder `nightly` (langsam), oder `lokal` mit begründeter Lücke (Anzahl nur sinkend).

Dieses Skript hat zwei Aufgaben:
  --check   prüft die Ledger-Zeilen gegen `.pre-commit-config.yaml` und die Workflows (fail-closed)
  --run     führt die Gates eines Tiers mit ihren Hook-Befehlen aus — dieselbe Definition wie Pre-Commit, kein
            zweites Regelwerk (Dateiauswahl über `files`/`exclude`; ohne Filter alle getrackten `.py`-Dateien)

Nutzung:
  python scripts/ci_gate_parity_check.py --check
  python scripts/ci_gate_parity_check.py --run --tier ci-lite [--only HOOK_ID ...] [--json PFAD]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shlex
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
LEDGER = Path(".github/CI_GATE_PARITY.md")
PRE_COMMIT_CONFIG = Path(".pre-commit-config.yaml")
TIERS: tuple[str, ...] = ("ci-lite", "nightly", "lokal")
WORKFLOW_FOR_TIER: dict[str, Path] = {
    "ci-lite": Path(".github/workflows/ci-lite.yml"),
    "nightly": Path(".github/workflows/nightly-quality.yml"),
}
# Grund-Vokabular für Gates, die nicht in CI laufen können (Zeilen-Notiz beginnt mit einer dieser Vokabeln).
LOKAL_REASONS: tuple[str, ...] = ("braucht-lokale-evidenz", "zu-schwer", "git-lokal", "commit-stage")
# Ratchet: Anzahl der Gates ohne CI-Pfad darf nur sinken.
MAX_LOKAL = 7
CHUNK_SIZE = 1000
_PYTHON_ENTRIES = frozenset({".venv_aurik/bin/python", "python3", "python"})


@dataclass(frozen=True)
class LedgerRow:
    hook_id: str
    tier: str
    execution: str
    note: str


@dataclass(frozen=True)
class HookResult:
    hook_id: str
    status: str
    seconds: float
    tail: tuple[str, ...]


def load_hooks(root: Path = ROOT) -> list[dict[str, Any]]:
    """Alle lokalen Hooks mit echtem Befehl (die `echo "ok"`-Platzhalter sind keine Gates)."""
    cfg = yaml.safe_load((root / PRE_COMMIT_CONFIG).read_text(encoding="utf-8"))
    hooks: list[dict[str, Any]] = []
    for repo in cfg["repos"]:
        if repo.get("repo") != "local":
            continue
        for hook in repo["hooks"]:
            if not str(hook["entry"]).lstrip().startswith("echo"):
                hooks.append(hook)
    return hooks


def parse_ledger(text: str) -> dict[str, LedgerRow]:
    """Liest die Markdown-Tabelle `| Hook-ID | Tier | Ausführung | Notiz |` (Kopf- und Trennzeile werden übersprungen)."""
    rows: dict[str, LedgerRow] = {}
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) < 4 or cells[0].lower().startswith("hook-id") or set(cells[0]) <= {"-", ":", " "}:
            continue
        hook_id = cells[0].strip("`")
        rows[hook_id] = LedgerRow(hook_id, cells[1], cells[2], cells[3])
    return rows


def select_files(hook: dict[str, Any], tracked: list[str]) -> list[str]:
    """Dateiauswahl wie Pre-Commit (`files`/`exclude`); ohne Filter nur Python-Dateien."""
    pattern, exclude = hook.get("files"), hook.get("exclude")
    selected = []
    for name in tracked:
        if pattern and not re.search(pattern, name):
            continue
        if not pattern and not name.endswith(".py"):
            continue
        if exclude and re.search(exclude, name):
            continue
        selected.append(name)
    return selected


def build_argv(hook: dict[str, Any], python: str, extra_args: list[str] | None = None) -> list[str]:
    """Hook-Befehl als argv: venv-Interpreter → CI-Interpreter, danach Hook-`args` und CI-Zusatzargumente."""
    tokens = shlex.split(str(hook["entry"]))
    if tokens and tokens[0] in _PYTHON_ENTRIES:
        tokens[0] = python
    return [*tokens, *[str(arg) for arg in hook.get("args") or []], *(extra_args or [])]


def _hook_script(hook: dict[str, Any]) -> str | None:
    """Erste `.py`-/`.sh`-Datei des Befehls (für die Workflow-Verdrahtungsprüfung)."""
    for token in shlex.split(str(hook["entry"])):
        if token.endswith((".py", ".sh")):
            return token
    return None


def check(root: Path = ROOT) -> list[str]:
    """Konsistenz Ledger ↔ Hooks ↔ Workflows; leere Liste = in Ordnung."""
    problems: list[str] = []
    ledger_path = root / LEDGER
    if not ledger_path.is_file():
        return [f"Ledger fehlt: {LEDGER}"]
    rows = parse_ledger(ledger_path.read_text(encoding="utf-8"))
    hooks = load_hooks(root)
    by_id: dict[str, list[dict[str, Any]]] = {}
    for hook in hooks:
        by_id.setdefault(hook["id"], []).append(hook)

    for hook_id in sorted(set(by_id) - set(rows)):
        problems.append(f"{hook_id}: Hook ohne Zeile in {LEDGER} (Tier ci-lite/nightly/lokal festlegen)")
    for hook_id in sorted(set(rows) - set(by_id)):
        problems.append(f"{hook_id}: Ledger-Zeile ohne Hook in {PRE_COMMIT_CONFIG}")

    workflows = {tier: (root / path).read_text(encoding="utf-8") for tier, path in WORKFLOW_FOR_TIER.items()}
    lokal = 0
    for hook_id, row in sorted(rows.items()):
        if hook_id not in by_id:
            continue
        if row.tier not in TIERS:
            problems.append(f"{hook_id}: unbekannter Tier {row.tier!r} (erlaubt: {', '.join(TIERS)})")
            continue
        if row.tier == "lokal":
            lokal += 1
            if row.execution != "—":
                problems.append(f"{hook_id}: lokal braucht Ausführung „—“, nicht {row.execution!r}")
            if not row.note.startswith(LOKAL_REASONS):
                problems.append(f"{hook_id}: lokal braucht eine Begründung aus {', '.join(LOKAL_REASONS)}")
            continue
        runnable = [h for h in by_id[hook_id] if h.get("language") != "pygrep"]
        if len(runnable) != len(by_id[hook_id]):
            problems.append(f"{hook_id}: pygrep-Hooks sind im Runner nicht ausführbar — Tier lokal (commit-stage)")
        if row.execution == "runner":
            needle = f"ci_gate_parity_check.py --run --tier {row.tier}"
            if needle not in workflows[row.tier]:
                problems.append(f"{hook_id}: Workflow {WORKFLOW_FOR_TIER[row.tier]} ruft `{needle}` nicht auf")
        elif row.execution.startswith("direkt:"):
            workflow = (root / ".github" / "workflows" / row.execution.split(":", 1)[1]).read_text(encoding="utf-8")
            scripts = {Path(s).name for h in by_id[hook_id] if (s := _hook_script(h))}
            if not any(name in workflow for name in scripts):
                problems.append(f"{hook_id}: Workflow {row.execution} führt {sorted(scripts)} nicht aus")
        else:
            problems.append(
                f"{hook_id}: Ausführung muss `runner` oder `direkt:<workflow>.yml` sein, nicht {row.execution!r}"
            )
    if lokal > MAX_LOKAL:
        problems.append(f"{lokal} Gates nur lokal > Ratchet MAX_LOKAL={MAX_LOKAL} — Lücken dürfen nicht wachsen")
    return problems


def tracked_files(root: Path = ROOT) -> list[str]:
    done = subprocess.run(["git", "ls-files", "-z"], cwd=root, check=True, capture_output=True, text=True)
    return [name for name in done.stdout.split("\0") if name]


def run_hook(
    hook: dict[str, Any],
    root: Path,
    python: str,
    tracked: list[str],
    extra_args: list[str] | None = None,
    timeout: float = 1500.0,
) -> HookResult:
    """Führt einen Hook über den gesamten Baum aus (Dateiliste in Blöcken wie Pre-Commit)."""
    hook_id = hook["id"]
    files = select_files(hook, tracked)
    if not files and not hook.get("always_run") and (hook.get("pass_filenames", True) or hook.get("files")):
        return HookResult(hook_id, "keine-dateien", 0.0, ())
    argv = build_argv(hook, python, extra_args)
    chunks = (
        [files[i : i + CHUNK_SIZE] for i in range(0, len(files), CHUNK_SIZE)]
        if hook.get("pass_filenames", True)
        else [[]]
    )
    env = {**os.environ, "AURIK_FORCE_CPU": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    start = time.monotonic()
    tail: list[str] = []
    status = "pass"
    for chunk in chunks or [[]]:
        try:
            proc = subprocess.run(
                [*argv, *chunk], cwd=root, capture_output=True, text=True, timeout=timeout, env=env, check=False
            )
        except subprocess.TimeoutExpired:
            status = "timeout"
            break
        if proc.returncode != 0:
            status = f"fail({proc.returncode})"
            tail = (proc.stdout + proc.stderr).strip().splitlines()[-15:]
            break
    return HookResult(hook_id, status, round(time.monotonic() - start, 1), tuple(tail))


def run_tier(tier: str, only: list[str] | None, root: Path = ROOT, python: str = sys.executable) -> list[HookResult]:
    rows = parse_ledger((root / LEDGER).read_text(encoding="utf-8"))
    hooks = load_hooks(root)
    tracked = tracked_files(root)
    results: list[HookResult] = []
    for hook in hooks:
        row = rows.get(hook["id"])
        if row is None or row.tier != tier or row.execution != "runner":
            continue
        if only and hook["id"] not in only:
            continue
        extra = shlex.split(row.note) if row.note.startswith("--") else None
        result = run_hook(hook, root, python, tracked, extra)
        results.append(result)
        print(f"{result.hook_id:<40} {result.status:<14} {result.seconds:>7.1f}s", flush=True)
        for line in result.tail:
            print(f"    {line}", flush=True)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CI-Parität der Pre-Commit-Gates (N2)")
    parser.add_argument("--check", action="store_true", help="Ledger gegen Hooks und Workflows prüfen")
    parser.add_argument("--run", action="store_true", help="Gates eines Tiers ausführen")
    parser.add_argument("--tier", choices=("ci-lite", "nightly"), help="Tier für --run")
    parser.add_argument("--only", nargs="*", help="nur diese Hook-IDs ausführen")
    parser.add_argument("--json", help="Ergebnis zusätzlich als JSON schreiben")
    args = parser.parse_args(argv)

    if args.check:
        problems = check()
        for problem in problems:
            print(f"❌ {problem}")
        print("CI-Parität: in Ordnung." if not problems else f"CI-Parität: {len(problems)} Verstoß/Verstöße.")
        return 1 if problems else 0
    if args.run:
        if not args.tier:
            parser.error("--run braucht --tier")
        results = run_tier(args.tier, args.only)
        if args.json:
            Path(args.json).write_text(
                json.dumps([asdict(r) for r in results], indent=1, ensure_ascii=False), encoding="utf-8"
            )
        failed = [r.hook_id for r in results if r.status not in ("pass", "keine-dateien")]
        print(f"{len(results)} Gates, {len(failed)} nicht bestanden" + (f": {', '.join(failed)}" if failed else ""))
        return 1 if failed else 0
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
