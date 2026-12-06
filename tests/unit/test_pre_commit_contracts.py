"""Regression tests for real, fail-closed pre-commit checks."""

from __future__ import annotations

import re
import runpy
import shlex
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


def _configured_hooks():
    config = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    return [(repo["repo"], hook) for repo in config["repos"] for hook in repo["hooks"]]


def test_standard_hooks_resolve_to_real_upstream_checks() -> None:
    required = {
        "check-toml",
        "check-json",
        "check-ast",
        "check-merge-conflict",
        "check-case-conflict",
        "check-docstring-first",
        "check-executables-have-shebangs",
        "check-shebang-scripts-are-executable",
        "check-added-large-files",
        "debug-statements",
        "detect-private-key",
        "fix-byte-order-marker",
        "mixed-line-ending",
        "no-commit-to-branch",
    }
    hooks = {hook["id"]: (repo, hook) for repo, hook in _configured_hooks()}
    for hook_id in sorted(required):
        assert hook_id in hooks, f"Missing standard check: {hook_id}"
        repo, hook = hooks[hook_id]
        assert repo == "https://github.com/pre-commit/pre-commit-hooks", hook_id
        assert "entry" not in hook, f"Standard check overridden: {hook_id}"
    assert hooks["check-yaml"][1]["args"] == ["--allow-multiple-documents"]
    assert "--allow-multiple-documents" not in hooks["snyk-guard"][1].get("args", [])


@pytest.mark.parametrize(
    ("hook_id", "paths"),
    [
        (
            "aurik-compliance",
            ["cli/aurik_cli.py", "scripts/compliance_check.py", ".github/copilot-instructions.md"],
        ),
        (
            "aurik-mypy-real-bug-gate",
            [
                "denker/aurik_denker.py",
                "forensics/medium_detector.py",
                "scripts/check_mypy_real_bugs.py",
                "pyproject.toml",
            ],
        ),
        (
            "aurik-horordnung-calibration",
            [
                "backend/core/dsp/interaural_cues.py",
                "backend/core/dsp/audibility_targets.py",
                ".github/instructions/hoerordnung.instructions.md",
            ],
        ),
        (
            "aurik-coverage-gate",
            [
                ".github/copilot-instructions.md",
                "scripts/release_must_coverage_check.py",
                "tests/normative/test_new.py",
            ],
        ),
        (
            "snyk-guard",
            ["requirements/requirements_aurik.txt", "requirements/requirements_dev.txt", "pyproject.toml"],
        ),
        (
            "aurik-gate-contract-tests",
            ["scripts/erstelle_schadens_proben.py", "scripts/wohlklang_ordnungs_sweep.py"],
        ),
    ],
)
def test_rule_and_consumer_changes_trigger_the_gate(hook_id: str, paths: list[str]) -> None:
    hook = next(hook for _, hook in _configured_hooks() if hook["id"] == hook_id)
    for path in paths:
        assert hook.get("always_run") or re.search(hook.get("files", ""), path), (hook_id, path)
        assert not re.search(hook.get("exclude", r"^$"), path), (hook_id, path)
        if not path.endswith(".py"):
            assert "python" not in hook.get("types", []), (hook_id, path)


@pytest.mark.parametrize(
    ("codes", "expected_exit", "expected_commands"),
    [
        ([0], 0, ["test"]),
        ([1, 0, 0], 1, ["test", "fix", "test"]),
        ([1, 1], 1, ["test", "fix"]),
        ([1, 0, 1], 1, ["test", "fix", "test"]),
        ([1, 0, 2], 1, ["test", "fix", "test"]),
        ([2], 1, ["test"]),
        ([3], 1, ["test"]),
    ],
)
def test_snyk_guard_follows_verified_cli_exit_codes(monkeypatch, codes, expected_exit, expected_commands) -> None:
    results = iter(codes)
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs.get("shell", False)))
        return subprocess.CompletedProcess(command, next(results), stdout="Simulated scan result")

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(ROOT / "scripts" / "snyk_guard.py"), run_name="__main__")
    assert exc.value.code == expected_exit
    commands = [shlex.split(command)[1] if isinstance(command, str) else command[1] for command, _ in calls]
    assert commands == expected_commands
    assert all(not shell and isinstance(command, list) for command, shell in calls)


def test_missing_snyk_executable_cannot_release_commit(monkeypatch, capsys) -> None:
    def missing_cli(*args, **kwargs):
        raise FileNotFoundError("snyk unavailable")

    monkeypatch.setattr(subprocess, "run", missing_cli)
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(ROOT / "scripts" / "snyk_guard.py"), run_name="__main__")
    assert exc.value.code != 0
    assert "snyk unavailable" in capsys.readouterr().out


def test_snyk_import_does_not_run_external_commands(monkeypatch) -> None:
    def unexpected_scan(*args, **kwargs):
        pytest.fail("Import must not trigger an external scan")

    monkeypatch.setattr(subprocess, "run", unexpected_scan)
    runpy.run_path(str(ROOT / "scripts" / "snyk_guard.py"), run_name="inspection")
