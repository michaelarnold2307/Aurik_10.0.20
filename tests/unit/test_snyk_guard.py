"""Regression tests for the fail-closed Snyk dependency guard."""

from scripts import snyk_guard


def test_clean_scan_passes_and_scans_all_projects(monkeypatch, capsys) -> None:
    calls = []

    def fake_run(command, cwd=None):
        calls.append((command, cwd))
        return 0, "No vulnerabilities found"

    monkeypatch.setattr(snyk_guard, "run", fake_run)

    assert snyk_guard.main() == 0
    assert len(calls) == 1
    assert calls[0][0] == [
        "snyk",
        "test",
        "--all-projects",
        "--exclude=.venv_aurik,models",
        "--fail-fast",
        f"--command={snyk_guard.sys.executable}",
        "--severity-threshold=high",
    ]
    assert "No high-severity vulnerabilities detected." in capsys.readouterr().out


def test_vulnerabilities_fail_without_mutating_the_worktree(monkeypatch, capsys) -> None:
    calls = []

    def fake_run(command, cwd=None):
        calls.append(command)
        return 1, "Vulnerabilities found"

    monkeypatch.setattr(snyk_guard, "run", fake_run)

    assert snyk_guard.main() == 1
    assert len(calls) == 1
    assert "remediate them before proceeding" in capsys.readouterr().err


def test_scan_errors_fail_closed(monkeypatch, capsys) -> None:
    calls = []

    def fake_run(command, cwd=None):
        calls.append(command)
        return 2, "SNYK-0005 Authentication error"

    monkeypatch.setattr(snyk_guard, "run", fake_run)

    assert snyk_guard.main() == 1
    assert len(calls) == 1
    assert "check CLI installation and authentication" in capsys.readouterr().err
