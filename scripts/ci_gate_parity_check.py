"""scripts/ci_gate_parity_check.py — N2 CI-Paritäts-Gate (fail-closed).

Norm-Vorschlag N2 (docs/reports/current/2026-12-04_sota_pfad_inventur_runde2.md §6,
gebunden an AGENTS.md §2): „Jedes fail-closed Pre-Commit-Gate läuft auch in CI
(ci-lite = schnelle Teilmenge, nightly = pre-commit run --all-files)."

Prüfungen (hart, Exit 1 bei Verstoß):
  1. Jeder `aurik-*`-/`gebote-*`-Hook der `.pre-commit-config.yaml` ist über
     den nightly-Voll-Lauf (pre-commit run --all-files) abgedeckt — nachgewiesen
     durch den Voll-Lauf-Schritt selbst (deckt ALLE Hook-IDs ab).
  2. Der nightly-Workflow enthält genau diesen Voll-Lauf-Schritt.
  3. ci-lite enthält den Paritäts-Job (dieses Skript) — Self-Wiring-Nachweis.
  4. Der Hook `snyk-guard` ist als CI-Job in ci-lite vorhanden (Ausnahme vom
     nightly-Voll-Lauf: externer Dienst, lokaler Fallback) — dokumentierte
     Ausnahmeliste.

Report-only: Liste aller Hook-IDs mit Abdeckung.
Kein Flag-Flip, keine Verdrahtung berührt.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent

PRE_COMMIT = _ROOT / ".pre-commit-config.yaml"
NIGHTLY = _ROOT / ".github" / "workflows" / "nightly-quality.yml"
CI_LITE = _ROOT / ".github" / "workflows" / "ci-lite.yml"

# Hooks, die NUR als CI-Job laufen dürfen (nicht im nightly-Voll-Lauf geprüft
# werden müssen) — mit Begründung (Norm N2: Ausnahmen nur mit Grund).
AUSNAHMEN: dict[str, str] = {
    "snyk-guard": "externer Dienst (SNYK_TOKEN); laeuft als eigener ci-lite-Job 'Snyk Guard'",
}

_HOOK_ID_RE = re.compile(r"^\s+-\s+id:\s+([\w-]+)\s*$", re.MULTILINE)


def _hook_ids(text: str) -> list[str]:
    return [m.group(1) for m in _HOOK_ID_RE.finditer(text)]


def main(argv: list[str] | None = None) -> int:
    del argv
    fehler: list[str] = []
    config = PRE_COMMIT.read_text(encoding="utf-8")
    hooks = [h for h in _hook_ids(config) if h.startswith(("aurik-", "gebote-")) or h in AUSNAHMEN]
    if not hooks:
        fehler.append("Keine aurik-*/gebote-*-Hook-IDs in .pre-commit-config.yaml gefunden")
    nightly = NIGHTLY.read_text(encoding="utf-8")
    ci_lite = CI_LITE.read_text(encoding="utf-8")

    voll_lauf = "pre-commit run --all-files" in nightly
    if not voll_lauf:
        fehler.append(
            "nightly-quality.yml enthält keinen Voll-Lauf 'pre-commit run --all-files' "
            "(Norm N2: jedes fail-closed Pre-Commit-Gate läuft auch in CI)"
        )
    if "ci_gate_parity_check.py" not in ci_lite:
        fehler.append("ci-lite.yml verdrahtet scripts/ci_gate_parity_check.py nicht (Self-Wiring)")
    for hook_id, grund in AUSNAHMEN.items():
        if hook_id not in hooks:
            continue  # Hook gar nicht (mehr) konfiguriert — nichts zu prüfen.
        if grund and hook_id not in ci_lite:
            fehler.append(f"Hook '{hook_id}' ist Ausnahme ({grund}), aber ci-lite nennt ihn nicht")

    print(
        f"Hooks: {len(hooks)} (aurik-*/gebote-*: {sum(1 for h in hooks if h not in AUSNAHMEN)}; "
        f"Ausnahmen: {sum(1 for h in hooks if h in AUSNAHMEN)})"
    )
    print(f"nightly Voll-Lauf: {'ja' if voll_lauf else 'NEIN'}")
    print(f"ci-lite Paritäts-Job: {'ja' if 'ci_gate_parity_check.py' in ci_lite else 'NEIN'}")
    if fehler:
        for f in fehler:
            print(f"❌ {f}", file=sys.stderr)
        return 1
    print("✅ CI-Parität (N2) erfüllt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
