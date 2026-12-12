"""Aurik 10.0.0 — Compliance-Check (VERBOTEN-Regeln aus copilot-instructions.md)
=========================================================================
Prüft alle Python-Quelldateien auf verbotene Muster aus der Ruleset-Tabelle.
Exit 0 = clean, Exit 1 = Verstöße gefunden.

Verwendung:
    python scripts/compliance_check.py                  # alle SRC_DIRS
    python scripts/compliance_check.py backend/core/    # nur ein Verzeichnis
    python scripts/compliance_check.py --fix-fstrings   # auch f-string Logger prüfen
"""

import argparse
import ast
import io as _io
import logging
import re
import sys
import tokenize
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Zieldirectories (Produktion) — Tests, Scripts, Models werden nie geprüft
# ---------------------------------------------------------------------------
# §G9 (copilot-instructions.md) D-K4-13: kanonische Wurzelliste (scripts/gate_roots.py)
DEFAULT_SRC_DIRS = [
    "backend/core",
    "backend/api",
    "backend/ml",
    "backend/semantic",
    "denker",
    "forensics",
    "plugins",
    "Aurik10",
    "cli",
]

EXCLUDE_DIRS = {
    "models",
    ".venv_aurik",
    "build",
    "dist",
    "__pycache__",
    "output_audio",
    "sessions",
    "logs",
    "data",
    "golden_samples",
    "tests",
    "scripts",
    "benchmarks",
    "audit",
}

# ---------------------------------------------------------------------------
# Regel-Definition
# ---------------------------------------------------------------------------


@dataclass
class Rule:
    """Compliance-Regel (VERBOTEN-Eintrag) mit Regex-Pattern und Schwere."""

    id: str
    description: str
    # Regex-Pattern (compiled), bei Match = Verletzung
    pattern: re.Pattern
    # Wenn True: Match in String- und Kommentar-Kontext NICHT zählen
    skip_in_strings: bool = True
    # Pfade die für diese Regel explizit ausgenommen sind (relativ oder Substring)
    allow_in: list[str] = field(default_factory=list)
    # Schwere: "error" blockiert CI, "warning" nur Hinweis
    severity: str = "error"


RULES: list[Rule] = [
    # R01 — print() in Produktion
    Rule(
        id="R01",
        description="print() verboten — logger.info() verwenden",
        pattern=re.compile(r"\bprint\s*\("),
        allow_in=["__main__", "aurik_cli"],  # CLI-Einstiegspunkte ausgenommen
        severity="error",
    ),
    # R02 — sf.read() direkt
    Rule(
        id="R02",
        description="sf.read() verboten — load_audio_file() aus backend.file_import verwenden",
        pattern=re.compile(r"\bsf\.read\s*\((?!.*BytesIO)"),
        allow_in=["backend/file_import.py", "aurik_cli"],  # kanonische Implementierung + CLI-Tool
        severity="error",
    ),
    # R03 — soundfile.read() direkt
    Rule(
        id="R03",
        description="soundfile.read() verboten — load_audio_file() verwenden",
        pattern=re.compile(r"\bsoundfile\.read\s*\((?!.*BytesIO)"),
        allow_in=["backend/file_import.py"],
        severity="error",
    ),
    # R04 — librosa.load() direkt
    Rule(
        id="R04",
        description="librosa.load() verboten — load_audio_file() verwenden",
        pattern=re.compile(r"\blibrosa\.load\s*\((?!.*BytesIO)"),
        allow_in=["backend/file_import.py"],
        severity="error",
    ),
    # R05 — CUDA map_location ohne ml_device_manager
    Rule(
        id="R05",
        description='map_location="cuda" ohne ml_device_manager — get_torch_device() verwenden',
        pattern=re.compile(r'map_location\s*=\s*["\']cuda["\']'),
        allow_in=["backend/core/ml_device_manager.py"],
        severity="error",
    ),
    # R06 — .to("cuda") / .cuda() ohne ml_device_manager
    Rule(
        id="R06",
        description='.to("cuda") / .cuda() ohne ml_device_manager — get_torch_device() verwenden',
        pattern=re.compile(r'\.to\s*\(\s*["\']cuda["\']\s*\)|\.cuda\s*\(\s*\)'),
        allow_in=["backend/core/ml_device_manager.py"],
        severity="error",
    ),
    # R07 — pesq() Metrik
    Rule(
        id="R07",
        description="pesq() verboten — PQS-MOS / VERSA / SingMOS verwenden",
        pattern=re.compile(r"\bpesq\s*\("),
        severity="error",
    ),
    # R08 — dnsmos / nisqa
    Rule(
        id="R08",
        description="dnsmos() / nisqa() verboten — PQS-MOS / VERSA / SingMOS verwenden",
        pattern=re.compile(r"\b(dnsmos|nisqa)\s*[\(\.]"),
        severity="error",
    ),
    # R09 — scipy.signal.wiener() primär eingesetzt
    Rule(
        id="R09",
        description="scipy.signal.wiener() als primärer Denoiser verboten — OMLSA/DeepFilterNet verwenden",
        pattern=re.compile(r"\bscipy\.signal\.wiener\s*\("),
        severity="warning",  # Nur Warning: legitim als Fallback-Fallback
    ),
    # R10 — plm.try_allocate (falsche Budget-API)
    Rule(
        id="R10",
        description="plm.try_allocate() verboten — ml_memory_budget.try_allocate() verwenden",
        pattern=re.compile(r"\bplm\.try_allocate\s*\("),
        severity="error",
    ),
    # R11 — Backend importiert Aurik10 (Architektur-Verletzung)
    Rule(
        id="R11",
        description="Backend darf nicht aus Aurik10 importieren (Architektur-Trennung)",
        pattern=re.compile(r"from\s+Aurik10[.\s]|import\s+Aurik10"),
        allow_in=["Aurik10/", "tests/", "scripts/"],
        severity="error",
    ),
    # R12 — griffinlim als letzter Rekonstruktions-Schritt
    Rule(
        id="R12",
        description="griffinlim() als Phase-Endschritt verboten — PGHI/Vocos verwenden",
        pattern=re.compile(r"\bgriffin_?lim\s*\("),
        allow_in=["backend/core/dsp/pghi.py", "backend/core/dsp/phase_reconstruction.py"],  # dort als Fallback OK
        severity="warning",
    ),
    # R13 — RMS/Peak Normalisierung (statt LUFS)
    Rule(
        id="R13",
        description="RMS/Peak-Normalisierung verboten — LUFS ITU-R BS.1770-5 verwenden",
        pattern=re.compile(r"normalize_rms\s*\(|normalize_peak\s*\(|rms_normalize\s*\(|peak_normalize\s*\("),
        severity="warning",
    ),
    # R15 — MediumClassifier.classify_medium() (statt MediumDetector.detect())
    Rule(
        id="R15",
        description=(
            "MediumClassifier.classify_medium() verboten — "
            "MediumDetector.detect(audio, sr, file_ext=...) verwenden (§6.7)"
        ),
        pattern=re.compile(r"\bMediumClassifier\(\)|\bmedium_classifier\s*\.\s*classify_medium\s*\("),
        allow_in=["backend/core/medium_classifier.py"],  # Implementierungs-Datei ausgeschlossen
        severity="error",
    ),
    # R16 — LPC-Ordnung < 10 explizit gesetzt
    # BUG-FIX v10.0.0: Formant-Analyse auf schmalem Vokalband (200–3400 Hz) benötigt
    # lpc_order=14 (ITU-T P.501: 7 Polpaare für F1–F3). Breitband-LPC (0–24 kHz)
    # verwendet 30–40. Schwelle auf 10 gesenkt um beide Anwendungsfälle zu erlauben.
    Rule(
        id="R16",
        description=(
            "LPC-Ordnung < 10 verboten — für Breitband-LPC (0–24 kHz) Ord. 30–40 verwenden; "
            "Schmalband-Formant-Analyse (ITU-T P.501) min. 12"
        ),
        pattern=re.compile(r"\blpc_order\s*=\s*[1-9]\b|order\s*=\s*[1-9]\b.*lpc"),
        severity="error",
    ),
    # R17 — SongCal-Bounds 0.0 / 2.0 (falsche Clip-Grenzen)
    Rule(
        id="R17",
        description="SongCal np.clip(scalar, 0.0, 2.0) verboten — global_scalar∈[0.50,1.50], family_scalar∈[0.30,1.80]",
        pattern=re.compile(
            r"np\.clip\s*\(.*scalar.*,\s*0\.0\s*,\s*2\.0\s*\)|np\.clip\s*\(.*,\s*0\.0\s*,\s*2\.0\s*\).*scalar"
        ),
        allow_in=["backend/core/song_calibration"],
        severity="warning",
    ),
    # R18 — warnings.warn() in Produktionscode (Meldungen landen in stderr, nie im App-Log)
    Rule(
        id="R18",
        description="warnings.warn() verboten — logger.warning(...) verwenden (DeprecationWarning-Aufrufe ausgenommen)",
        pattern=re.compile(r"\bwarnings\.warn\s*\((?!.*DeprecationWarning)(?!.*FutureWarning)(?!.*PendingDeprecation)"),
        allow_in=[
            "scripts/",
            "tests/",
            "audit/",
            "benchmarks/",
            "backend/core/evaluation/quality_control.py",  # DeprecationWarning (module-level)
            "backend/core/dsp/gpu_pipeline.py",
        ],  # DeprecationWarning (module-level)
        severity="warning",
    ),
    # R14 — f-string in logger-Aufrufen (Performance + Lazy-Evaluation)
    Rule(
        id="R14",
        description='logger.*(f"...") — %-Formatierung verwenden: logger.info("%s", val)',
        pattern=re.compile(r'\blogger\.(debug|info|warning|error|critical)\s*\(\s*f["\']'),
        severity="warning",
    ),
    # R19 — Fork-basiertes Prozess-Spawning (Fork-Safety, §III.14 copilot-instructions.md)
    Rule(
        id="R19",
        description=(
            "Fork-basiertes Prozess-Spawning verboten (§III.14 copilot-instructions.md) — "
            'multiprocessing.get_context("spawn") verwenden; fork() eines multithreaded '
            "Prozesses vererbt verklemmte Kind-Locks (v7-Deadlock-Befund 2026-11-17)"
        ),
        pattern=re.compile(
            r"\bmp\.Process\s*\(|\bmultiprocessing\.Process\s*\(|"
            r"\bmp\.Pool\s*\(|\bmultiprocessing\.Pool\s*\(|"
            r"(?<![\w.])Pool\(processes=|"
            r"\bProcessPoolExecutor\s*\((?!.*mp_context)|"
            r"\bos\.fork\s*\(|"
            r"get_context\(\s*[\"']fork[\"']"
        ),
        severity="error",
    ),
    # R20 — globaler np.random-Aufruf im Verarbeitungspfad (Determinismus, §G5 (copilot-instructions.md))
    Rule(
        id="R20",
        description=(
            "Globaler np.random.<fn>() verboten (§G5 (copilot-instructions.md): Zufall mit fixem Seed, pro "
            "Session — nicht global) — np.random.default_rng(<fester Seed>) verwenden; Aufrufe unter "
            '`if __name__ == "__main__"` und in Test-/Demo-Funktionen sind ausgenommen'
        ),
        # Nur Dokumentation — der Scan ist AST-basiert (_scan_r20_global_rng).
        pattern=re.compile(r"\b(?:np|numpy)\.random\.(?:rand|randn|random|normal|uniform|choice|randint)\s*\("),
        allow_in=[
            # Begründete Ausnahmen (Audit 2026-12-03): kein Verarbeitungspfad bzw. ohne Output-Einfluss.
            "Aurik10/ui/modern_window.py",  # Blindtest-Randomisierung der GUI
            "backend/core/dsp/aurik_deesser_pro/hf_masknet.py",  # Trainingsdaten-Synthese
            "backend/core/forensics/dataset_generator.py",  # Datensynthese
            "backend/core/forensics/training/",  # Trainings-Pipeline
            "backend/core/musical_goals/perceptual_validator.py",  # A/B-Stichprobenwahl, verändert weder Score noch Audio
            "backend/core/onnx/quantizer.py",  # Quantisierungs-Validierung (Tooling)
            "backend/core/onnx/runtime.py",  # Warmup-Eingabe ohne Output-Einfluss
            "backend/core/optimization/",  # Trainings-/Experimentier-Framework (UV3: kein Laufzeitpfad)
            "plugins/mert_quality_gate.py",  # Warmup-Eingabe ohne Output-Einfluss
        ],
        severity="error",
    ),
    # R21 — torch-RNG im Verarbeitungspfad (Determinismus, §G5 (copilot-instructions.md))
    Rule(
        id="R21",
        description=(
            "torch.<fn>() ohne generator= im Verarbeitungspfad verboten (§G5 (copilot-instructions.md): "
            "Zufall mit fixem Seed, pro Session — nicht global) — torch.Generator mit fixem Seed verwenden; "
            "Aufrufe unter `if __name__ == '__main__'` und in Test-/Demo-Funktionen sind ausgenommen"
        ),
        # Nur Dokumentation — der Scan ist AST-basiert (_scan_r21_torch_rng).
        pattern=re.compile(r"\btorch\.(?:randn|rand|randint|randperm|normal|uniform|bernoulli|dropout)\s*\("),
        allow_in=[
            # Begründete Ausnahmen (Audit 2026-12-03): kein Verarbeitungspfad bzw. ohne Output-Einfluss.
            "plugins/_vendor_muq/",  # Vendor-Code (unverändert kopiert, MIT)
            "tests/",
            "scripts/",
        ],
        severity="error",
    ),
    # R22 — §V6 (copilot-instructions.md) Pegel-Klassen (D-K3-139, Norm-Vorschlag N5):
    # ML→DSP-Fallback MUSS logger.warning() + Begründung haben (§V6 (copilot-instructions.md)).
    Rule(
        id="R22",
        description=(
            "§V6 (copilot-instructions.md) Pegel-Klassen (D-K3-139): ML→DSP-Fallback MUSS logger.warning() + Begründung "
            "haben (§V6 (copilot-instructions.md): Silent-Failure-Verbot) — Fallback-Pfade ohne "
            "warning-Log sind verboten"
        ),
        pattern=re.compile(r"\b(?:fallback|Ersatzpfad|ersatzpfad)\b"),
        allow_in=[
            "tests/",
            "scripts/",
            "plugins/_vendor_muq/",
        ],
        severity="warning",
    ),
    # R23 — Live-RAM-/Swap-Lesestellen im Verarbeitungspfad (§G5 (copilot-instructions.md), D-K3-152, N6)
    Rule(
        id="R23",
        description=(
            "Live-RAM-/Swap-Lesestelle im Verarbeitungspfad braucht den Marker `# NOTFALL: <Grund>` im "
            "±3-Zeilen-Fenster (§G5 (copilot-instructions.md): Last-Unabhängigkeit — Phasen-Teilnahme und "
            "Speicher-Entscheidungen hängen nur von Maschinen-Konstanten + Input ab; Live-Notbremsen sind "
            "Überlebensbereich)"
        ),
        # Nur Dokumentation — der Scan prüft das Marker-Fenster (_scan_r23_live_ram).
        pattern=re.compile(r"\b(?:swap_memory\s*\(|virtual_memory\s*\(\s*\)(?!\s*\.total)|MemAvailable)"),
        allow_in=[
            "tests/",
            "scripts/",
            "plugins/_vendor_muq/",
            # D-K3-136: Ressourcen-Monitor ist Nicht-Verarbeitungs-Stelle (liefert Telemetrie, entscheidet keine Phase)
            "backend/core/adaptive_resource_manager.py",
        ],
        severity="warning",
    ),
]

# ---------------------------------------------------------------------------
# Scanner
# ---------------------------------------------------------------------------


@dataclass
class Violation:
    """Einzelner Compliance-Verstoß mit Datei, Zeilennummer und Regelreferenz."""

    rule_id: str
    severity: str
    file: str
    line: int
    text: str
    description: str


def _get_string_literal_lines(source: str) -> set[int]:
    """Gibt die Zeilennummern zurück, die vollständig innerhalb von String-Literalen
    (Docstrings, mehrzeilige Strings) liegen — mittels tokenize."""
    string_lines: set[int] = set()
    try:
        tokens = tokenize.generate_tokens(_io.StringIO(source).readline)
        for tok_type, _, tok_start, tok_end, _tok_line in tokens:
            if tok_type == tokenize.STRING:
                for lineno in range(tok_start[0], tok_end[0] + 1):
                    string_lines.add(lineno)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        logger.debug("Stiller optionaler Ausnahmefall ignoriert", exc_info=True)
    return string_lines


def _is_in_comment_or_string(line: str, match_start: int) -> bool:
    """Heuristic: true wenn Match in einem Inline-Kommentar (#...) liegt."""
    before = line[:match_start]
    # Alles nach # ist Kommentar (außer innerhalb eines Strings — Näherung)
    if "#" in before:
        # Prüfe ob # innerhalb eines String-Literals liegt (vereinfacht)
        single = before.count("'") % 2
        double = before.count('"') % 2
        if not single and not double:
            return True  # # ist außerhalb von Strings → Kommentar
    return False


def _should_skip_file(path: Path, allow_in: list[str]) -> bool:
    """Gibt True zurück, wenn der Pfad in der Ausnahmeliste (allow_in) enthalten ist."""
    path_str = path.as_posix()
    return any(allowed in path_str for allowed in allow_in)


def _scan_r18_warnings(content: str, path_str: str, rule: Rule) -> list[Violation]:
    """Detect non-deprecation warnings.warn calls, including multiline calls."""
    try:
        tree = ast.parse(content)
    except SyntaxError as exc:
        lines = content.splitlines()
        lineno = exc.lineno or 1
        return [
            Violation(
                rule_id=rule.id,
                severity="error",
                file=path_str,
                line=lineno,
                text=lines[lineno - 1].rstrip() if lineno <= len(lines) else "",
                description=f"Unable to parse source for R18 warning checks: {exc.msg}",
            )
        ]

    lines = content.splitlines()
    exempt_categories = {"DeprecationWarning", "FutureWarning", "PendingDeprecationWarning"}
    violations = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (
            isinstance(func, ast.Attribute)
            and func.attr == "warn"
            and isinstance(func.value, ast.Name)
            and func.value.id == "warnings"
        ):
            continue

        category = next((keyword.value for keyword in node.keywords if keyword.arg == "category"), None)
        if category is None and len(node.args) > 1:
            category = node.args[1]
        category_name = (
            category.id
            if isinstance(category, ast.Name)
            else (category.attr if isinstance(category, ast.Attribute) else None)
        )
        if category_name in exempt_categories:
            continue

        lineno = node.lineno
        violations.append(
            Violation(
                rule_id=rule.id,
                severity=rule.severity,
                file=path_str,
                line=lineno,
                text=lines[lineno - 1].rstrip() if lineno <= len(lines) else "",
                description=rule.description,
            )
        )
    return violations


_R21_TORCH_FUNCS = frozenset(
    {
        "randn",
        "rand",
        "randint",
        "randperm",
        "normal",
        "uniform",
        "bernoulli",
        "dropout",
    }
)
_R21_DEMO_NAME_RE = re.compile(r"(^|_)(test|demo|example|selftest|self_test|smoke|benchmark|sanity|main)($|_)", re.I)


def _scan_r21_torch_rng(content: str, path_str: str, rule: Rule) -> list[Violation]:
    """Torch-RNG-Aufrufe ohne ``generator=`` im Verarbeitungspfad.

    Unparsbare Quelle meldet R18 bereits fail-closed — hier kein Doppelalarm.
    """
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return []
    lines = content.splitlines()
    forbidden = {f"torch.{fn}" for fn in _R21_TORCH_FUNCS}
    violations: list[Violation] = []

    def visit(node: ast.AST, skip: bool) -> None:
        for child in ast.iter_child_nodes(node):
            is_main_block = isinstance(child, ast.If) and _is_main_guard(child)
            is_demo_function = isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and bool(
                _R21_DEMO_NAME_RE.search(child.name)
            )
            child_skip = skip or is_main_block or is_demo_function
            if not child_skip and isinstance(child, ast.Call) and _dotted_name(child.func) in forbidden:
                # Prüfe ob generator= Parameter vorhanden ist
                has_generator = any(kw.arg == "generator" for kw in child.keywords if kw.arg)
                if not has_generator:
                    lineno = child.lineno
                    violations.append(
                        Violation(
                            rule_id=rule.id,
                            severity=rule.severity,
                            file=path_str,
                            line=lineno,
                            text=lines[lineno - 1].rstrip() if lineno <= len(lines) else "",
                            description=rule.description,
                        )
                    )
            visit(child, child_skip)

    visit(tree, False)
    return violations


_R20_RNG_FUNCS = frozenset(
    {
        "rand",
        "randn",
        "random",
        "random_sample",
        "sample",
        "normal",
        "uniform",
        "choice",
        "randint",
        "shuffle",
        "permutation",
        "standard_normal",
        "exponential",
        "laplace",
        "beta",
        "binomial",
        "poisson",
    }
)
# Funktionsnamen, deren Inhalt Selbsttest/Demo ist (kein Verarbeitungspfad).
_R20_DEMO_NAME_RE = re.compile(r"(^|_)(test|demo|example|selftest|self_test|smoke|benchmark|sanity|main)($|_)", re.I)


def _dotted_name(node: ast.AST) -> str:
    """Punkt-Name eines Attribut-/Name-Knotens (``np.random.rand``); sonst leer."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return ""


def _is_main_guard(node: ast.If) -> bool:
    """``if __name__ == "__main__":``."""
    test = node.test
    return (
        isinstance(test, ast.Compare)
        and isinstance(test.left, ast.Name)
        and test.left.id == "__name__"
        and any(isinstance(c, ast.Constant) and c.value == "__main__" for c in test.comparators)
    )


def _scan_r20_global_rng(content: str, path_str: str, rule: Rule) -> list[Violation]:
    """Globale ``np.random.<fn>()``-Ziehungen außerhalb von ``__main__``-Blöcken und Test-/Demo-Funktionen.

    Unparsbare Quelle meldet R18 bereits fail-closed — hier kein Doppelalarm.
    """
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return []
    lines = content.splitlines()
    forbidden = {f"{mod}.random.{fn}" for mod in ("np", "numpy") for fn in _R20_RNG_FUNCS}
    violations: list[Violation] = []

    def visit(node: ast.AST, skip: bool) -> None:
        for child in ast.iter_child_nodes(node):
            is_main_block = isinstance(child, ast.If) and _is_main_guard(child)
            is_demo_function = isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and bool(
                _R20_DEMO_NAME_RE.search(child.name)
            )
            child_skip = skip or is_main_block or is_demo_function
            if not child_skip and isinstance(child, ast.Call) and _dotted_name(child.func) in forbidden:
                lineno = child.lineno
                violations.append(
                    Violation(
                        rule_id=rule.id,
                        severity=rule.severity,
                        file=path_str,
                        line=lineno,
                        text=lines[lineno - 1].rstrip() if lineno <= len(lines) else "",
                        description=rule.description,
                    )
                )
            visit(child, child_skip)

    visit(tree, False)
    return violations


_R23_NOTFALL_MARKER = "# NOTFALL:"
_R23_FENSTER = 3


def _scan_r23_live_ram(content: str, path_str: str, rule: Rule) -> list[Violation]:
    """R23: Live-RAM-/Swap-Lesestellen ohne `# NOTFALL: <Grund>` im ±3-Zeilen-Fenster (Report, Ratchet-Test erzwingt)."""
    lines = content.splitlines()
    string_lines = _get_string_literal_lines(content)
    violations: list[Violation] = []
    for lineno, line in enumerate(lines, start=1):
        if not rule.pattern.search(line) or lineno in string_lines or line.lstrip().startswith("#"):
            continue
        lo, hi = max(0, lineno - 1 - _R23_FENSTER), min(len(lines), lineno + _R23_FENSTER)
        if any(_R23_NOTFALL_MARKER in nachbar for nachbar in lines[lo:hi]):
            continue
        violations.append(
            Violation(
                rule_id=rule.id,
                severity=rule.severity,
                file=path_str,
                line=lineno,
                text=line.rstrip(),
                description=rule.description,
            )
        )
    return violations


def scan_file(path: Path, rules: list[Rule], check_fstrings: bool = True) -> list[Violation]:
    """Scannt eine einzelne Python-Datei auf VERBOTEN-Regelverstöße und gibt alle Violations zurück."""
    violations: list[Violation] = []
    try:
        content = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return violations

    lines = content.splitlines()
    path_str = path.as_posix()

    # Zeilen, die in String-Literalen liegen (Docstrings etc.) → nicht prüfen
    string_lines = _get_string_literal_lines(content)

    for rule in rules:
        if rule.id == "R14" and not check_fstrings:
            continue
        if _should_skip_file(path, rule.allow_in):
            continue

        # Für R11: nur in backend/ prüfen
        if rule.id == "R11" and "backend/" not in path_str:
            continue

        if rule.id == "R18":
            violations.extend(_scan_r18_warnings(content, path_str, rule))
            continue

        if rule.id == "R20":
            violations.extend(_scan_r20_global_rng(content, path_str, rule))
            continue

        if rule.id == "R21":
            violations.extend(_scan_r21_torch_rng(content, path_str, rule))
            continue

        if rule.id == "R23":
            violations.extend(_scan_r23_live_ram(content, path_str, rule))
            continue

        for lineno, line in enumerate(lines, start=1):
            m = rule.pattern.search(line)
            if not m:
                continue
            # Kommentar-Zeilen und Doctest-Prompts überspringen
            stripped = line.lstrip()
            if stripped.startswith("#") or stripped.startswith(">>>"):
                continue
            # Zeilen innerhalb von String-Literalen / Docstrings überspringen
            if lineno in string_lines:
                continue
            # Docstrings / Kommentar nach Code (Heuristik)
            if rule.skip_in_strings and _is_in_comment_or_string(line, m.start()):
                continue
            violations.append(
                Violation(
                    rule_id=rule.id,
                    severity=rule.severity,
                    file=path_str,
                    line=lineno,
                    text=line.rstrip(),
                    description=rule.description,
                )
            )

    return violations


def collect_python_files(roots: list[Path]) -> list[Path]:
    """Sammelt alle Python-Dateien in den Wurzelverzeichnissen (ohne EXCLUDE_DIRS)."""
    files: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        if root.is_file() and root.suffix == ".py":
            files.append(root)
            continue
        for p in root.rglob("*.py"):
            # Ausschlüsse
            parts = set(p.parts)
            if parts & EXCLUDE_DIRS:
                continue
            # _vendor_* = unverändert kopierter Drittanbieter-Code (MIT, LICENSE
            # beiliegend) — wie in aurik_verboten_linter.py SKIP_DIRS ausgenommen
            # (R01-print()-Fund in plugins/_vendor_muq/modules/rvq.py:152, 2026-09-21).
            if any(part.startswith("_vendor_") for part in p.parts):
                continue
            files.append(p)
    return sorted(files)


# ---------------------------------------------------------------------------
# Ausgabe
# ---------------------------------------------------------------------------

RESET = "\033[0m"
RED = "\033[0;31m"
YELLOW = "\033[0;33m"
GREEN = "\033[0;32m"
BOLD = "\033[1m"


def report(violations: list[Violation], show_warnings: bool = True) -> int:
    """Gibt Verstöße farbig aus und gibt den Exit-Code zurück (0 = clean, 1 = Errors)."""
    errors = [v for v in violations if v.severity == "error"]
    warnings = [v for v in violations if v.severity == "warning"]

    if not violations:
        print(f"{GREEN}{BOLD}✅ Compliance-Check bestanden — keine Verstöße.{RESET}")
        return 0

    if errors:
        print(f"\n{RED}{BOLD}❌ COMPLIANCE ERRORS ({len(errors)}){RESET}")
        for v in errors:
            print(f"  {RED}[{v.rule_id}] {v.file}:{v.line}{RESET}")
            print(f"        {v.description}")
            print(f"        {BOLD}{v.text.strip()}{RESET}")

    if warnings and show_warnings:
        print(f"\n{YELLOW}{BOLD}⚠  COMPLIANCE WARNINGS ({len(warnings)}){RESET}")
        for v in warnings:
            print(f"  {YELLOW}[{v.rule_id}] {v.file}:{v.line}{RESET}")
            print(f"        {v.description}")
            print(f"        {v.text.strip()}{RESET}")

    print()
    print(f"  Errors  : {len(errors)}")
    print(f"  Warnings: {len(warnings)}")
    print()

    if errors:
        print(f"{RED}CI-Gate: FAILED — {len(errors)} Fehler müssen behoben werden.{RESET}")
        return 1

    print(f"{YELLOW}CI-Gate: PASSED (nur Warnings — non-blocking){RESET}")
    return 0


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    """Einstiegspunkt: Parst Argumente, scannt Quelldateien und gibt den Exit-Code zurück."""
    parser = argparse.ArgumentParser(description="Aurik 10.0.0 Compliance-Check (VERBOTEN-Regeln)")
    parser.add_argument(
        "paths",
        nargs="*",
        help="Zu prüfende Verzeichnisse/Dateien (default: alle SRC_DIRS)",
    )
    parser.add_argument(
        "--fix-fstrings",
        action="store_true",
        help="Auch f-string Logger (R14) als Warnings ausgeben",
    )
    parser.add_argument(
        "--errors-only",
        action="store_true",
        help="Nur Errors ausgeben, Warnings unterdrücken",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Nur Zusammenfassung, keine Details",
    )
    args = parser.parse_args(argv)

    # Pfade auflösen
    if args.paths:
        roots = [Path(p) for p in args.paths]
    else:
        base = Path(__file__).parent.parent  # Workspace-Root
        roots = [base / d for d in DEFAULT_SRC_DIRS]

    files = collect_python_files(roots)
    if not files:
        print(f"{YELLOW}Keine Python-Dateien gefunden in: {roots}{RESET}")
        return 0

    print(f"Aurik 10.0.0 Compliance-Check — {len(files)} Dateien")
    print("=" * 60)

    all_violations: list[Violation] = []
    for f in files:
        all_violations.extend(scan_file(f, RULES, check_fstrings=args.fix_fstrings))

    if args.summary:
        errors = sum(1 for v in all_violations if v.severity == "error")
        warnings = sum(1 for v in all_violations if v.severity == "warning")
        print(f"Errors: {errors}  Warnings: {warnings}")
        return 1 if errors else 0

    return report(all_violations, show_warnings=not args.errors_only)


if __name__ == "__main__":
    sys.exit(main())
