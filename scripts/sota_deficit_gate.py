"""SOTA-Defizit-Register-Gate (fail-closed) — §G8/§III.13 (copilot-instructions.md).

Prüft `.github/SOTA_DEFICIT_REGISTER.md` gegen die Akzeptanzkriterien des
Roadmap-Arbeitspakets WP-0 und ergänzt einen Domänen-Abgleich gegen das
kuratierte Modell-Manifest (§G9 (copilot-instructions.md) — eine Quelle):

  (a) Statuswechsel: Status ``geschlossen`` nur mit **existierendem** Beleg-Pfad.
  (b) Domäne ``musik``/``sprache``/``gemischt`` nur mit konkreter, prüfbarer
      Evidenz (§III.13 (copilot-instructions.md) Evidenzpflicht — kein Urteil
      ohne Beleg; ``unbekannt`` ist die ehrliche Angabe).
  (c) Defizit-Klasse ohne Klassendeklaration oder ohne Registereintrag.
  (P) Pfad-Vollständigkeit (K4-„Ungoverned-Path"-Prüfung der SOTA-Definition je
      Pfad, `.github/WETTBEWERBS_PARITAET.md`): jedes deployte Modellverzeichnis
      unter `models/` (≥ 1 Artefakt, ohne Archive) hat (P1) eine Zeile in
      `.github/ML_MODEL_DOMAIN_REGISTRY.md` und (P2) einen Abschnitt in
      `.github/ML_ARTIFACT_FINGERPRINTS.md` (§III.13, §G9 (copilot-instructions.md)).

Zusätzlich muss **jeder** Eintrag mindestens einen auflösbaren Repo-Pfad in
Backticks zitieren — die unbelegte Domänen-Behauptung ist genau der Defekt,
den dieses Gate verhindert (§V7 (copilot-instructions.md) — Ursache statt
Symptom).

Nutzung:
  python scripts/sota_deficit_gate.py             # fail-closed (Exit 1 bei Verstoß)
  python scripts/sota_deficit_gate.py --json      # Maschinen-Ausgabe
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
REGISTER = ROOT / ".github" / "SOTA_DEFICIT_REGISTER.md"
DOMAIN_REGISTRY_REL = Path(".github") / "ML_MODEL_DOMAIN_REGISTRY.md"
FINGERPRINTS_REL = Path(".github") / "ML_ARTIFACT_FINGERPRINTS.md"

REQUIRED_CLASSES: tuple[str, ...] = ("K0", "K1", "K2", "K3", "K4")
STATUS_ENUM: tuple[str, ...] = ("offen", "in-arbeit", "geschlossen", "bewusst-akzeptiert")
DOMAIN_ENUM: tuple[str, ...] = (
    "musik",
    "sprache",
    "gemischt",
    "audio-allgemein",
    "unueberwacht",
    "unbekannt",
    "—",
)
# Domänen, deren Behauptung eine konkrete Evidenz erzwingt (§III.13 (copilot-instructions.md)).
EVIDENCE_DOMAINS: tuple[str, ...] = ("musik", "sprache", "gemischt")
GENERIC_EVIDENCE_MARKER = "nicht einzeln belegt"
_MIN_ACCEPT_BEGRUENDUNG = 20

# §D-K3-105-Nebenbefund (2026-11-16): `{1,2}` machte jede ID ab D-…-100
# unsichtbar — die Zeilen D-K3-100…D-K3-105 wurden stillschweigend übersprungen,
# und das fail-closed Gate meldete "keine Verstöße". Drei Stellen sind erlaubt.
ENTRY_ID_RE = re.compile(r"^D-K(\d)-\d{1,3}$")
BACKTICK_RE = re.compile(r"`([^`]+)`")
PATHISH_RE = re.compile(r"^[\w./-]+$")
SEPARATOR_RE = re.compile(r":?-{3,}:?")
REGISTRY_ROW_RE = re.compile(r"^\|\s*\*{0,2}`([^`]+)`\*{0,2}\s*\|", re.MULTILINE)
FINGERPRINT_HEADING_RE = re.compile(r"^### `([^`]+)`", re.MULTILINE)

HEADER_CELLS: tuple[str, ...] = ("ID", "Artefakt", "Klasse", "Domäne", "Evidenz", "Status", "Blocker", "Beleg")

FLAG_DATEI_REL = Path("backend") / "core" / "music_model_flags.py"
PARITY_REL = Path(".github") / "WETTBEWERBS_PARITAET.md"
PHASEN_REL = Path("backend") / "core" / "phases"


@dataclass(frozen=True)
class RegisterEntry:
    """Ein Registereintrag `D-<Klasse>-<n>` mit allen Pflichtzellen."""

    id: str
    artifact: str
    klass: str
    domain: str
    evidence: str
    status: str
    blocker: str
    beleg: str
    line_no: int


def _cells(line: str) -> list[str]:
    """Zerlegt eine Markdown-Tabellenzeile in ihre Zellen."""
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _is_separator(cells: list[str]) -> bool:
    """Erkennt die `| --- | --- |`-Trennzeile einer Markdown-Tabelle."""
    meaningful = [c for c in cells if c]
    return bool(meaningful) and all(SEPARATOR_RE.fullmatch(c) for c in meaningful)


def parse_register(text: str) -> tuple[list[RegisterEntry], list[str]]:
    """Liest Einträge und deklarierte Defizit-Klassen aus dem Register.

    Rückgabe: ``(entries, declared_classes)``.

    Raises:
        ValueError: wenn eine Eintragszeile nicht genau ``HEADER_CELLS`` Zellen hat.
    """
    entries: list[RegisterEntry] = []
    declared: list[str] = []
    for line_no, raw in enumerate(text.splitlines(), 1):
        if not raw.lstrip().startswith("|"):
            continue
        cells = _cells(raw)
        if _is_separator(cells) or len(cells) < 3:
            continue
        head = cells[0]
        if head in REQUIRED_CLASSES:
            declared.append(head)
            continue
        if not ENTRY_ID_RE.match(head):
            continue
        if len(cells) != len(HEADER_CELLS):
            raise ValueError(f"Zeile {line_no}: Eintrag {head} hat {len(cells)} Zellen, erwartet {len(HEADER_CELLS)}")
        artifact, klass, domain, evidence, status, blocker, beleg = cells[1:]
        entries.append(RegisterEntry(head, artifact, klass, domain, evidence, status, blocker, beleg, line_no))
    return entries, declared


def _backtick_paths(text: str) -> list[str]:
    """Liefert pfad-artige Backtick-Token aus einem Zellentext."""
    return [tok for tok in BACKTICK_RE.findall(text) if "/" in tok and PATHISH_RE.match(tok)]


def _path_exists(token: str, root: Path) -> bool:
    """Prüft einen repo-relativen Pfad (Datei oder Verzeichnis) auf Existenz."""
    return (root / token).exists()


def _has_resolvable_path(text: str, root: Path) -> bool:
    """Wahr, wenn mindestens ein zitierter Backtick-Pfad tatsächlich existiert."""
    return any(_path_exists(tok, root) for tok in _backtick_paths(text))


def _first_path(cell: str) -> str | None:
    """Erster zitierter Pfad einer Zelle (Primär-Artefakt)."""
    paths = _backtick_paths(cell)
    return paths[0] if paths else None


def entry_evidence_ok(entry: RegisterEntry, root: Path = ROOT) -> bool:
    """Wahr, wenn der Eintrag mindestens einen auflösbaren Repo-Pfad zitiert
    (§G8 (copilot-instructions.md))."""
    return _has_resolvable_path(" ".join((entry.artifact, entry.evidence, entry.beleg)), root)


def domain_evidence_ok(entry: RegisterEntry, root: Path = ROOT) -> bool:
    """Wahr, wenn die Domänen-Behauptung konkret belegt ist (§III.13 Evidenzpflicht).

    Nur für Domänen mit Behauptungs-Charakter (``EVIDENCE_DOMAINS``);
    ``unbekannt``/``—`` sind immer zulässig, weil sie nichts behaupten.
    """
    if entry.domain not in EVIDENCE_DOMAINS:
        return True
    if GENERIC_EVIDENCE_MARKER in entry.evidence:
        return False
    return _has_resolvable_path(entry.evidence, root)


def _curated_domains() -> dict[str, str]:
    """Kuratierte Modell-Domänen aus dem Manifest (§G9 (copilot-instructions.md)).

    Ohne Import (fehlende Umgebung) entfällt der Abgleich mit Warnung —
    §V6 (copilot-instructions.md): kein stilles Degradieren.
    """
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    try:
        from scripts.model_inventory import domain_report
    except Exception as exc:  # pragma: no cover - nur bei defekter Umgebung
        logger.warning(
            "model_inventory nicht importierbar (%s) — Domänen-Abgleich entfällt (§V6 (copilot-instructions.md))",
            exc,
        )
        return {}
    return {path: entry["domain"] for path, entry in domain_report()["models"].items()}


def validate(
    entries: list[RegisterEntry],
    declared_classes: list[str],
    root: Path = ROOT,
    curated_domains: dict[str, str] | None = None,
) -> list[str]:
    """Prüft Registereinträge; Rückgabe = Liste der Verstöße (leer = sauber)."""
    problems: list[str] = []
    if curated_domains is None:
        curated_domains = _curated_domains()

    declared = set(declared_classes)
    for klass in REQUIRED_CLASSES:
        if klass not in declared:
            problems.append(f"(c) Defizit-Klasse {klass} fehlt in der Klassentabelle")
        if not any(e.klass == klass for e in entries):
            problems.append(f"(c) Defizit-Klasse {klass} hat keinen Registereintrag")

    counts: dict[str, int] = {}
    for entry in entries:
        counts[entry.id] = counts.get(entry.id, 0) + 1
    for eid, n in sorted(counts.items()):
        if n > 1:
            problems.append(f"(ID) doppelte Eintrags-ID {eid} ({n}×)")

    for entry in entries:
        where = f"{entry.id} (Zeile {entry.line_no})"
        id_match = ENTRY_ID_RE.match(entry.id)
        if id_match and f"K{id_match.group(1)}" != entry.klass:
            problems.append(f"(ID) {where}: ID-Klasse K{id_match.group(1)} ≠ Spalte Klasse {entry.klass}")
        if not all(
            (entry.artifact, entry.klass, entry.domain, entry.evidence, entry.status, entry.blocker, entry.beleg)
        ):
            problems.append(f"(Zelle) {where}: leere Pflichtzelle")
            continue
        if entry.status not in STATUS_ENUM:
            problems.append(f"(Status) {where}: unbekannter Status '{entry.status}'")
        if entry.domain not in DOMAIN_ENUM:
            problems.append(f"(Domäne) {where}: unbekannte Domäne '{entry.domain}'")

        if not entry_evidence_ok(entry, root):
            problems.append(f"(Evidenz) {where}: kein auflösbarer Repo-Pfad zitiert (§G8 (copilot-instructions.md))")
        if entry.domain in EVIDENCE_DOMAINS and not domain_evidence_ok(entry, root):
            hint = (
                "mit generischer Evidenz"
                if GENERIC_EVIDENCE_MARKER in entry.evidence
                else "ohne konkreten, existierenden Beleg-Pfad"
            )
            problems.append(
                f"(b) {where}: Domäne '{entry.domain}' {hint} — Evidenzpflicht §III.13 (copilot-instructions.md)"
            )
        if entry.status == "geschlossen" and not _has_resolvable_path(entry.beleg, root):
            problems.append(f"(a) {where}: Status 'geschlossen' ohne existierenden Beleg-Pfad")
        if entry.status == "bewusst-akzeptiert" and len(entry.blocker) < _MIN_ACCEPT_BEGRUENDUNG:
            problems.append(f"(Blocker) {where}: 'bewusst-akzeptiert' braucht eine Begründung im Blocker-Feld")

        primary = _first_path(entry.artifact)
        if primary and primary in curated_domains and curated_domains[primary] != entry.domain:
            problems.append(
                f"(§G9 (copilot-instructions.md)) {where}: Domäne '{entry.domain}' widerspricht dem kuratierten "
                f"Manifest ('{curated_domains[primary]}' für {primary})"
            )
    return problems


def deployed_model_dirs(models_dir: Path) -> list[str]:
    """Deployte Modellverzeichnisse: ≥ 1 Artefakt, ohne Archive (``_*``) und versteckte (``.*``).

    Das Artefakt-Kriterium kommt aus ``scripts.model_artifact_probe`` (§G9 (copilot-instructions.md) — eine Quelle
    für „was ist ein Modellartefakt"). Leere Job-Verzeichnisse (nur ``.train_job.lock``)
    verlangen keine Domänen-Aussage.
    """
    if not models_dir.is_dir():
        return []
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from scripts.model_artifact_probe import SKIP_DIRS, is_artifact_candidate

    names: list[str] = []
    for directory in sorted(p for p in models_dir.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))):
        if any(
            is_artifact_candidate(item) and not any(part in SKIP_DIRS for part in item.parts)
            for item in directory.rglob("*")
        ):
            names.append(directory.name)
    return names


def registry_dirs(text: str) -> set[str]:
    """Modellverzeichnisse mit eigener Tabellenzeile in der Domänen-Registry (erste Zelle)."""
    found: set[str] = set()
    for token in REGISTRY_ROW_RE.findall(text):
        cleaned = token.strip()
        if cleaned.startswith("models/"):
            cleaned = cleaned[len("models/") :]
        found.add(cleaned.split("/")[0])
    return found


def _b3_flag_names(root: Path) -> set[str]:
    """Flag-Namen aus allen B3-Objektivbeschluss-Belegen (Feld ``flag``)."""
    names: set[str] = set()
    verzeichnis = root / "docs" / "reports" / "current"
    if not verzeichnis.is_dir():
        return names
    for p in sorted(verzeichnis.glob("b3_objektivbeschluss_*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        flag = data.get("flag")
        if isinstance(flag, str) and flag:
            names.add(flag)
    return names


def validate_flag_coverage(root: Path = ROOT) -> list[str]:
    """K4-Vollständigkeits-Prüfung (P3): jeder ``use_*``-Schalter ist gebucht.

    Kriterium (D-K4-12): Der Schalter-Name erscheint wörtlich in mindestens
    einer der drei kanonischen Buchungs-Quellen:
      * `.github/SOTA_DEFICIT_REGISTER.md` (Register-Zeile),
      * `.github/WETTBEWERBS_PARITAET.md` (Paritäts-Zeile),
      * ``docs/reports/current/b3_objektivbeschluss_*.json`` — Feld ``flag``
        (maschineller B3-Beschluss-Beleg; auch ABGELEHNT zählt als Buchung,
        der Beschluss belegt den Schalter namentlich).

    Schalter-Enumeration über ``scripts/flag_wirkung_gate.definiere_flags``
    (§G9 (copilot-instructions.md) — eine Quelle). Ohne lokale Flag-Datei
    (CI-Checkout ohne backend) gibt es nichts zu prüfen.
    """
    flag_datei = root / FLAG_DATEI_REL
    if not flag_datei.is_file():
        return []
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    try:
        from scripts.flag_wirkung_gate import definiere_flags
    except Exception as exc:  # pragma: no cover - nur bei defekter Umgebung
        logger.warning(
            "flag_wirkung_gate nicht importierbar (%s) — P3 entfällt (§V6 (copilot-instructions.md))",
            exc,
        )
        return []
    flags = definiere_flags(flag_datei)
    if not flags:
        return []

    register_rel = REGISTER.relative_to(ROOT)
    register_path = root / register_rel
    register_text = register_path.read_text(encoding="utf-8") if register_path.is_file() else ""
    parity_path = root / PARITY_REL
    parity_text = parity_path.read_text(encoding="utf-8") if parity_path.is_file() else ""
    b3_flags = _b3_flag_names(root)

    problems: list[str] = []
    for flag in flags:
        gebucht = flag in register_text or flag in parity_text or flag in b3_flags
        if not gebucht:
            problems.append(
                f"(P3) Schalter `{flag}`: keine Register-Zeile, Paritäts-Zeile oder "
                f"B3-Beschluss-Beleg — Buchungs-Pflicht (D-K4-12)"
            )
    return problems


def validate_phase_coverage(root: Path = ROOT) -> list[str]:
    """K4-Vollständigkeits-Prüfung (P4): jedes Phase-Modul ist gebucht.

    Kriterium (D-K4-12, Phasen-Entsprechung): Der Modul-Name
    (``phase_XX_…`` ohne ``.py``) erscheint wörtlich in mindestens einer der
    drei kanonischen Buchungs-Quellen (Register, Parität, B3-Beschluss-/Mess-
    Belege). Enumeration = ``backend/core/phases/phase_*.py``. Ohne lokales
    Phasen-Verzeichnis (CI-Checkout ohne backend) gibt es nichts zu prüfen.
    """
    phasen_dir = root / PHASEN_REL
    if not phasen_dir.is_dir():
        return []
    phasen = sorted(p.name[:-3] for p in phasen_dir.glob("phase_*.py"))
    if not phasen:
        return []
    register_path = root / REGISTER.relative_to(ROOT)
    register_text = register_path.read_text(encoding="utf-8") if register_path.is_file() else ""
    parity_path = root / PARITY_REL
    parity_text = parity_path.read_text(encoding="utf-8") if parity_path.is_file() else ""
    b3_text = _b3_beleg_text(root)
    problems: list[str] = []
    for phase in phasen:
        gebucht = phase in register_text or phase in parity_text or phase in b3_text
        if not gebucht:
            problems.append(
                f"(P4) Phase `{phase}`: keine Register-Zeile, Paritäts-Zeile oder "
                f"B3-Beschluss-Beleg — Buchungs-Pflicht (D-K4-12)"
            )
    return problems


def _b3_beleg_text(root: Path) -> str:
    """Rohtext aller B3-Beschluss- und Mess-Belege (Namen-Suche)."""
    verzeichnis = root / "docs" / "reports" / "current"
    if not verzeichnis.is_dir():
        return ""
    teile: list[str] = []
    for muster in ("b3_objektivbeschluss_*.json", "b3_stufenmessung_*.json"):
        for p in sorted(verzeichnis.glob(muster)):
            try:
                teile.append(p.read_text(encoding="utf-8"))
            except OSError:
                continue
    return "\n".join(teile)


def validate_path_coverage(root: Path = ROOT) -> list[str]:
    """K4-Vollständigkeits-Prüfung (P1/P2): jeder deployte Modellpfad ist governed.

    Ein Pfad ohne Domänen-Zeile oder ohne Fingerabdruck ist ein „Ungoverned-Path-Defizit"
    der SOTA-Definition je Pfad — er wird nicht still geduldet (§III.13 (copilot-instructions.md),
    §G9 (copilot-instructions.md), §V7 (copilot-instructions.md)). Ohne lokale Modelle (z. B.
    CI-Checkout) gibt es nichts zu prüfen.
    """
    dirs = deployed_model_dirs(root / "models")
    if not dirs:
        return []
    problems: list[str] = []
    for rel, label in ((DOMAIN_REGISTRY_REL, "P1"), (FINGERPRINTS_REL, "P2")):
        path = root / rel
        if not path.is_file():
            problems.append(f"({label}) {rel.as_posix()} fehlt — Pfad-Vollständigkeit nicht prüfbar")
            continue
        text = path.read_text(encoding="utf-8")
        covered = registry_dirs(text) if label == "P1" else set(FINGERPRINT_HEADING_RE.findall(text))
        how = (
            "Domäne evidenzbasiert nachtragen (§III.13/§G9 (copilot-instructions.md))"
            if label == "P1"
            else "python scripts/model_artifact_probe.py --dirs <name> (merged) bzw. Vollauf (§III.13 (copilot-instructions.md))"
        )
        for name in dirs:
            if name not in covered:
                problems.append(
                    f"({label}) models/{name}: keine Zeile/kein Abschnitt in {rel.as_posix()} — "
                    f"Ungoverned-Path (K4); {how}"
                )
    return problems


def audit(register_path: Path = REGISTER, root: Path = ROOT) -> dict:
    """Führt die komplette Register-Prüfung aus (maschinenlesbares Ergebnis)."""
    register_path = Path(register_path)
    if not register_path.is_file():
        return {
            "register": str(register_path),
            "entries": 0,
            "classes": [],
            "violations": [f"(Format) Register fehlt: {register_path}"],
        }
    text = register_path.read_text(encoding="utf-8")
    try:
        entries, declared = parse_register(text)
    except ValueError as exc:
        return {"register": str(register_path), "entries": 0, "classes": [], "violations": [f"(Format) {exc}"]}
    violations = (
        validate(entries, declared, root=root)
        + validate_path_coverage(root)
        + validate_flag_coverage(root)
        + validate_phase_coverage(root)
    )
    return {
        "register": str(register_path),
        "entries": len(entries),
        "classes": sorted(set(declared)),
        "violations": violations,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI-Einstieg; Exit 1 bei Verstößen (fail-closed)."""
    parser = argparse.ArgumentParser(description="SOTA-Defizit-Register-Gate (WP-0)")
    parser.add_argument("--register", default=str(REGISTER), help="Pfad zum Defizit-Register")
    parser.add_argument("--json", action="store_true", help="Ergebnis als JSON ausgeben")
    parser.add_argument("--quiet", action="store_true", help="Nur Exit-Code, keine Ausgabe")
    args = parser.parse_args(argv)

    result = audit(Path(args.register))
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif not args.quiet:
        print(f"SOTA-Defizit-Register: {result['entries']} Einträge, Klassen {', '.join(result['classes']) or '—'}")
        if result["violations"]:
            for violation in result["violations"]:
                print(f"  ❌ {violation}")
        else:
            print("  ✅ keine Verstöße")
    return 1 if result["violations"] else 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    raise SystemExit(main())
