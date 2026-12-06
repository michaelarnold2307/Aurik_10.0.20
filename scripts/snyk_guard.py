"""Run the Snyk dependency gate without modifying the working tree."""

import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path


def run(cmd: Sequence[str], cwd: str | None = None) -> tuple[int, str]:
    result = subprocess.run(
        cmd,
        cwd=cwd,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return result.returncode, result.stdout


def main() -> int:
    command = [
        "snyk",
        "test",
        "--all-projects",
        "--exclude=.venv_aurik,models",
        "--fail-fast",
        f"--command={sys.executable}",
        "--severity-threshold=high",
    ]
    print("Running Snyk security scan…")
    ret, output = run(command, cwd=str(Path.cwd()))
    print(output)
    if ret == 0:
        print("No high-severity vulnerabilities detected.")
        return 0
    if ret == 1:
        print("Snyk found high-severity vulnerabilities; remediate them before proceeding.", file=sys.stderr)
    else:
        print(f"Snyk scan failed with exit code {ret}; check CLI installation and authentication.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
