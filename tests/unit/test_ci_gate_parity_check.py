"""Tests der CI-Parität (N2): Ledger ↔ Pre-Commit-Hooks ↔ Workflows und der Tier-Runner."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from scripts import ci_gate_parity_check as parity

_CONFIG = textwrap.dedent(
    """\
    repos:
      - repo: local
        hooks:
          - id: demo-fast
            name: demo
            entry: python -c "import sys; sys.exit(0)"
            language: system
            pass_filenames: false
            always_run: true
          - id: demo-slow
            name: demo
            entry: python -c "import sys; sys.exit(0)"
            language: system
            pass_filenames: false
            always_run: true
          - id: demo-local
            name: demo
            entry: python -c "import sys; sys.exit(0)"
            language: system
          - id: hygiene
            name: placeholder
            entry: echo "ok"
            language: system
    """
)
_LEDGER = textwrap.dedent(
    """\
    | Hook-ID | Tier | Ausführung | Notiz |
    |---|---|---|---|
    | demo-fast | ci-lite | runner | — |
    | demo-slow | nightly | runner | — |
    | demo-local | lokal | — | git-lokal: nur lokaler Zustand |
    """
)


def _repo(tmp_path: Path, ledger: str = _LEDGER, config: str = _CONFIG) -> Path:
    (tmp_path / ".github" / "workflows").mkdir(parents=True)
    (tmp_path / ".pre-commit-config.yaml").write_text(config, encoding="utf-8")
    (tmp_path / ".github" / "CI_GATE_PARITY.md").write_text(ledger, encoding="utf-8")
    (tmp_path / ".github" / "workflows" / "ci-lite.yml").write_text(
        "run: python scripts/ci_gate_parity_check.py --run --tier ci-lite\n", encoding="utf-8"
    )
    (tmp_path / ".github" / "workflows" / "nightly-quality.yml").write_text(
        "run: python scripts/ci_gate_parity_check.py --run --tier nightly\n", encoding="utf-8"
    )
    return tmp_path


def test_the_real_ledger_is_consistent_with_hooks_and_workflows() -> None:
    assert parity.check() == []


def test_the_lokal_ratchet_equals_the_ledger_count() -> None:
    """Wer eine lokale Lücke schließt, senkt MAX_LOKAL im selben Commit (Ratchet — nur sinkend)."""
    rows = parity.parse_ledger((parity.ROOT / parity.LEDGER).read_text(encoding="utf-8"))
    assert sum(row.tier == "lokal" for row in rows.values()) == parity.MAX_LOKAL


def test_the_placeholder_hooks_are_not_gates() -> None:
    ids = {hook["id"] for hook in parity.load_hooks()}
    assert "check-docstring-first" not in ids and "aurik-compliance" in ids


def test_parse_ledger_skips_header_and_separator() -> None:
    rows = parity.parse_ledger(_LEDGER)
    assert set(rows) == {"demo-fast", "demo-slow", "demo-local"}
    assert rows["demo-local"] == parity.LedgerRow("demo-local", "lokal", "—", "git-lokal: nur lokaler Zustand")


def test_a_consistent_synthetic_repo_has_no_problems(tmp_path: Path) -> None:
    assert parity.check(_repo(tmp_path)) == []


def test_a_hook_without_a_ledger_row_is_reported(tmp_path: Path) -> None:
    ledger = "\n".join(line for line in _LEDGER.splitlines() if "demo-slow" not in line)
    problems = parity.check(_repo(tmp_path, ledger=ledger))
    assert any("demo-slow" in p and "ohne Zeile" in p for p in problems)


def test_a_ledger_row_without_a_hook_is_reported(tmp_path: Path) -> None:
    problems = parity.check(_repo(tmp_path, ledger=_LEDGER + "| ghost | ci-lite | runner | — |\n"))
    assert any("ghost" in p and "ohne Hook" in p for p in problems)


def test_an_unknown_tier_is_reported(tmp_path: Path) -> None:
    problems = parity.check(_repo(tmp_path, ledger=_LEDGER.replace("| nightly |", "| wochenende |")))
    assert any("unbekannter Tier" in p for p in problems)


def test_a_lokal_row_needs_a_vocabulary_reason(tmp_path: Path) -> None:
    problems = parity.check(_repo(tmp_path, ledger=_LEDGER.replace("git-lokal: nur lokaler Zustand", "weil halt")))
    assert any("Begründung" in p for p in problems)


def test_a_runner_row_needs_the_workflow_call(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    (root / ".github" / "workflows" / "nightly-quality.yml").write_text("run: echo nichts\n", encoding="utf-8")
    problems = parity.check(root)
    assert any("demo-slow" in p and "ruft" in p for p in problems)


def test_direct_rows_need_the_script_in_the_workflow(tmp_path: Path) -> None:
    config = _CONFIG.replace('python -c "import sys; sys.exit(0)"', "python scripts/demo_gate.py", 1)
    ledger = _LEDGER.replace("| demo-fast | ci-lite | runner | — |", "| demo-fast | ci-lite | direkt:ci-lite.yml | — |")
    root = _repo(tmp_path, ledger=ledger, config=config)
    assert any("demo_gate.py" in p for p in parity.check(root))
    (root / ".github" / "workflows" / "ci-lite.yml").write_text("run: python scripts/demo_gate.py\n", encoding="utf-8")
    assert parity.check(root) == []


def test_the_lokal_count_may_not_exceed_the_ratchet(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(parity, "MAX_LOKAL", 0)
    assert any("Ratchet" in p for p in parity.check(_repo(tmp_path)))


def test_select_files_follows_the_hook_filter() -> None:
    tracked = ["backend/a.py", "plugins/_vendor_x/b.py", "plugins/c.py", "docs/readme.md", "scripts/d.py"]
    hook = {"files": r"^(backend|plugins)/.*\.py$", "exclude": r"^plugins/_vendor"}
    assert parity.select_files(hook, tracked) == ["backend/a.py", "plugins/c.py"]
    assert parity.select_files({}, tracked) == [
        "backend/a.py",
        "plugins/_vendor_x/b.py",
        "plugins/c.py",
        "scripts/d.py",
    ]


def test_build_argv_swaps_the_interpreter_and_appends_args() -> None:
    hook = {"entry": ".venv_aurik/bin/python scripts/x.py --flag", "args": ["--a"]}
    assert parity.build_argv(hook, "/ci/python", ["--all"]) == ["/ci/python", "scripts/x.py", "--flag", "--a", "--all"]
    bash = {"entry": "bash -c 'exit 0'"}
    assert parity.build_argv(bash, "/ci/python") == ["bash", "-c", "exit 0"]


def test_run_hook_reports_pass_fail_and_skips(tmp_path: Path) -> None:
    ok = {"id": "ok", "entry": 'python -c "import sys; sys.exit(0)"', "pass_filenames": False, "always_run": True}
    bad = {"id": "bad", "entry": "python -c \"import sys; print('kaputt'); sys.exit(3)\"", "pass_filenames": False}
    skipped = {"id": "skip", "entry": "python -c pass", "files": r"\.py$"}
    assert parity.run_hook(ok, tmp_path, sys.executable, []).status == "pass"
    failed = parity.run_hook(bad, tmp_path, sys.executable, [])
    assert failed.status == "fail(3)" and "kaputt" in failed.tail
    assert parity.run_hook(skipped, tmp_path, sys.executable, ["README.md"]).status == "keine-dateien"


def test_run_hook_passes_the_files_in_chunks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(parity, "CHUNK_SIZE", 2)
    hook = {
        "id": "chunky",
        "entry": "python -c \"import sys; open('calls.log', 'a').write(str(len(sys.argv) - 1) + '\\\\n')\"",
        "files": r"\.py$",
    }
    result = parity.run_hook(hook, tmp_path, sys.executable, ["a.py", "b.py", "c.py", "d.py", "e.py", "x.txt"])
    assert result.status == "pass"
    assert (tmp_path / "calls.log").read_text(encoding="utf-8").split() == ["2", "2", "1"]


def test_run_tier_runs_only_the_runner_rows_of_that_tier(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = _repo(tmp_path)
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.org"]
    subprocess.run([*git, "init", "-q"], cwd=root, check=True)
    subprocess.run([*git, "add", "-A"], cwd=root, check=True)
    subprocess.run([*git, "commit", "-q", "-m", "init"], cwd=root, check=True)
    results = parity.run_tier("ci-lite", None, root=root)
    assert [r.hook_id for r in results] == ["demo-fast"] and results[0].status == "pass"
    assert "demo-fast" in capsys.readouterr().out
