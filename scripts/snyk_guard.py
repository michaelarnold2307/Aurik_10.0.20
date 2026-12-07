"""Snyk Guard for pre-commit.
Runs `snyk test --all-projects` (alle Manifests, alle Severities — vollständige Issue-Ausgabe).
If vulnerabilities are found, attempts an automatic fix with `snyk fix`.
Scan errors block the commit. Automatic fixes must be reviewed and staged before retrying.
"""

import subprocess
from pathlib import Path


def run(cmd: list[str], cwd: Path) -> tuple[int, str]:
    try:
        result = subprocess.run(
            cmd,
            cwd=cwd,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        return result.returncode, result.stdout
    except OSError as exc:
        return 2, str(exc)


def main() -> int:
    cwd = Path.cwd()
    test_command = ["snyk", "test", "--all-projects"]
    print("Snyk-Sicherheitspruefung wird ausgefuehrt.")
    ret, out = run(test_command, cwd)
    print(out)
    if ret == 0:
        print("Keine Schwachstellen erkannt.")
        return 0
    if ret != 1:
        print(f"Snyk-Pruefung nicht abgeschlossen (Exit {ret}); Commit blockiert.")
        return 1

    print("Schwachstellen erkannt; automatische Reparatur wird versucht.")
    ret_fix, out_fix = run(["snyk", "fix"], cwd)
    print(out_fix)
    if ret_fix != 0:
        print(f"Snyk-Reparatur fehlgeschlagen (Exit {ret_fix}); Commit blockiert.")
        return 1

    ret_retest, out_retest = run(test_command, cwd)
    print(out_retest)
    if ret_retest != 0:
        print(f"Snyk-Nachpruefung nicht bestanden (Exit {ret_retest}); Commit blockiert.")
        return 1
    print("Nachpruefung bestanden; Reparaturen pruefen, stagen und Commit erneut ausfuehren.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
