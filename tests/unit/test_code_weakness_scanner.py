"""Tests für den statischen Code-Schwachstellen-Scanner (audit/code_weakness_scanner.py).

Golden-Tests pro Regel: Jede Regel muss ihre Ziel-Schwachstelle zuverlässig
melden (True Positive) und saubere Gegenbeispiele NICHT melden (kein
False Positive). Zusätzlich: Unterdrückungs-Transparenz (suppressed-Zähler).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Scanner liegt unter audit/ — für Import verfügbar machen
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "audit"))

from code_weakness_scanner import low_level_fallback_handlers, scan_workspace


def _write(tmp: Path, rel: str, content: str) -> None:
    p = tmp / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")


def _rules(workspace: Path) -> dict[str, list]:
    result = scan_workspace(workspace)
    out: dict[str, list] = {}
    for f in result.findings:
        out.setdefault(f.rule_id, []).append(f)
    return out


def test_bridge_import_flagged_in_cli(tmp_path: Path) -> None:
    _write(tmp_path, "cli/tool.py", "from backend.core.unified_restorer_v3 import UnifiedRestorerV3\n")
    rules = _rules(tmp_path)
    assert rules.get("bridge_import_violation"), "CLI-Direktimport muss gemeldet werden"
    assert rules["bridge_import_violation"][0].severity == "critical"


def test_bridge_import_not_flagged_via_bridge_or_elsewhere(tmp_path: Path) -> None:
    _write(tmp_path, "cli/tool.py", "from backend.api.bridge import get_restorer_classes\n")
    _write(tmp_path, "backend/core/mod.py", "from backend.core.foo import Bar\n")
    _write(tmp_path, "denker/plan.py", "from backend.core.foo import Bar\n")
    assert "bridge_import_violation" not in _rules(tmp_path)


def test_dither_missing_flagged_without_context(tmp_path: Path) -> None:
    _write(tmp_path, "backend/core/dsp/x.py", "audio = audio.astype(np.int16)\n")
    rules = _rules(tmp_path)
    assert rules.get("dither_missing_int_conversion"), "nacktes astype(int16) muss gemeldet werden"


def test_dither_not_flagged_with_context(tmp_path: Path) -> None:
    _write(tmp_path, "backend/core/dsp/x.py", "audio = dither_powr3(audio).astype(np.int16)\n")
    assert "dither_missing_int_conversion" not in _rules(tmp_path)


def test_silent_fallback_flagged_and_logged_not(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "backend/core/ml_router.py",
        "try:\n    x = ml()\nexcept Exception:\n    return 0.5\n",
    )
    assert "silent_fallback_no_log" in _rules(tmp_path)
    _write(
        tmp_path,
        "backend/core/ml_router.py",
        "try:\n    x = ml()\nexcept Exception:\n    logger.warning('fallback')\n    return 0.5\n",
    )
    assert "silent_fallback_no_log" not in _rules(tmp_path)


def test_bare_except_flagged(tmp_path: Path) -> None:
    _write(tmp_path, "backend/core/mod.py", "try:\n    x = f()\nexcept:\n    return 1\n")
    rules = _rules(tmp_path)
    assert rules.get("bare_except"), "bare except muss gemeldet werden"
    assert rules["bare_except"][0].severity == "medium"


def test_module_logger_missing_flagged(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "backend/core/mod.py",
        "def f():\n    try:\n        x = g()\n    except Exception:\n        return None\n",
    )
    assert "module_logger_missing" in _rules(tmp_path)
    _write(
        tmp_path,
        "backend/core/mod.py",
        "import logging\nlogger = logging.getLogger(__name__)\ndef f():\n    try:\n        x = g()\n    except Exception:\n        return None\n",
    )
    assert "module_logger_missing" not in _rules(tmp_path)


def test_nan_inf_guard_missing_flagged(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "backend/core/phases/phase_99_test.py",
        "import numpy as np\ndef process(audio):\n    return audio * 2.0\n",
    )
    assert "nan_inf_guard_missing" in _rules(tmp_path)
    _write(
        tmp_path,
        "backend/core/phases/phase_99_test.py",
        "import numpy as np\ndef process(audio):\n    return np.nan_to_num(audio * 2.0)\n",
    )
    assert "nan_inf_guard_missing" not in _rules(tmp_path)


def test_determinism_wallclock_in_decision_flagged(tmp_path: Path) -> None:
    """§G5 (copilot-instructions.md): Wall-Clock in Entscheidungslogik ist der Verstoß (nicht jede Messung)."""
    _write(
        tmp_path,
        "backend/core/mod.py",
        "import time\ndef keep(ts):\n    now = time.time()\n    if now - ts > 86400:\n        return False\n    return True\n",
    )
    rules = _rules(tmp_path)
    assert rules.get("determinism_time_usage"), "Wall-Clock im Vergleich muss gemeldet werden"
    assert rules["determinism_time_usage"][0].severity == "medium"
    assert rules["determinism_time_usage"][0].line == 3


def test_determinism_measurement_not_flagged(tmp_path: Path) -> None:
    """Messung/Zeitstempel sind kein §G5-Verstoß — aber transparent unterdrückt."""
    _write(
        tmp_path,
        "backend/core/mod.py",
        "import time\ndef run():\n    t0 = time.time()\n    do_work()\n    return time.time() - t0\n",
    )
    result = scan_workspace(tmp_path)
    assert "determinism_time_usage" not in {f.rule_id for f in result.findings}
    assert result.suppressed.get("determinism_time_usage", 0) >= 2


def test_determinism_persisted_timestamp_not_flagged(tmp_path: Path) -> None:
    """Persistierte Zeitstempel MÜSSEN Wall-Clock bleiben (monotonic wäre prozesslokal)."""
    _write(
        tmp_path,
        "backend/core/mod.py",
        "import time\ndef state():\n    return {'timestamp': time.time(), 'start_time': time.time()}\n",
    )
    assert "determinism_time_usage" not in _rules(tmp_path)


def test_print_in_production_aggregated(tmp_path: Path) -> None:
    _write(tmp_path, "backend/core/mod.py", "print(1)\nprint(2)\nprint(3)\n")
    rules = _rules(tmp_path)
    assert rules.get("print_in_production"), "≥3 print() müssen aggregiert gemeldet werden"
    # 2 Treffer unter Schwelle → nur suppressed
    _write(tmp_path, "backend/core/mod.py", "print(1)\nprint(2)\n")
    result = scan_workspace(tmp_path)
    assert "print_in_production" not in {f.rule_id for f in result.findings}
    assert result.suppressed.get("print_in_production", 0) >= 1


def test_print_only_in_comments_not_flagged(tmp_path: Path) -> None:
    """Prosa ist kein Code: auskommentierte print()-Zeilen sind kein Befund."""
    _write(
        tmp_path,
        "backend/core/dsp/mod.py",
        '# print(f"a")\n#     print(f"b")\n# print(f"c")\n# print(f"d")\n',
    )
    result = scan_workspace(tmp_path)
    assert "print_in_production" not in {f.rule_id for f in result.findings}
    assert "print_in_production" not in result.suppressed


def test_print_in_docstring_not_flagged(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "backend/core/dsp/mod.py",
        'def f() -> None:\n    """Nutze print(1), print(2), print(3) im Debugger."""\n    return None\n',
    )
    assert "print_in_production" not in _rules(tmp_path)


def test_print_in_tool_script_excluded(tmp_path: Path) -> None:
    """backend/core/scripts/ sind Werkzeuge — stdout ist dort die Schnittstelle."""
    _write(tmp_path, "backend/core/scripts/lint_x.py", "print(1)\nprint(2)\nprint(3)\nprint(4)\n")
    assert "print_in_production" not in _rules(tmp_path)


def test_ast_cap_suppressed_counted(tmp_path: Path) -> None:
    # 5 bare excepts: 3 gemeldet (AST-Cap), 2 im suppressed-Zähler sichtbar
    body = "".join("try:\n    x = f()\nexcept:\n    return 1\n" for _ in range(5))
    _write(tmp_path, "backend/core/mod.py", body)
    result = scan_workspace(tmp_path)
    bare = [f for f in result.findings if f.rule_id == "bare_except"]
    assert len(bare) == 3, f"AST-Cap greift bei 3: {len(bare)}"
    assert result.suppressed.get("bare_except", 0) >= 2, "unterdrückte AST-Befunde müssen gezählt werden"


def test_critical_sorted_first_despite_max_findings(tmp_path: Path) -> None:
    # Viele Low-Befunde + ein CRITICAL: bei max_findings=1 darf nur das CRITICAL bleiben
    for i in range(5):
        _write(tmp_path, f"backend/core/mod_{i}.py", "print(1)\nprint(2)\nprint(3)\n")
    _write(tmp_path, "cli/tool.py", "from backend.core.unified_restorer_v3 import UnifiedRestorerV3\n")
    result = scan_workspace(tmp_path, max_findings=1)
    assert len(result.findings) == 1
    assert result.findings[0].severity == "critical"
    assert result.suppressed.get("truncated_max_findings", 0) >= 1


def test_bridge_import_in_comment_not_flagged(tmp_path: Path) -> None:
    """§V4 (copilot-instructions.md) ist CRITICAL: ein Kommentar/Docstring darf keinen Block auslösen."""
    _write(
        tmp_path,
        "cli/tool.py",
        '"""Verboten (§V4 (copilot-instructions.md)): from backend.core.unified_restorer_v3 import UnifiedRestorerV3"""\n'
        "# import backend.core.audio_utils\n"
        "from backend.api.bridge import get_restorer_classes\n",
    )
    assert "bridge_import_violation" not in _rules(tmp_path)


def test_silent_fallback_accepts_underscore_logger(tmp_path: Path) -> None:
    """§V6 (copilot-instructions.md) ist erfüllt, wenn überhaupt geloggt wird — auch als _logger/LOGGER."""
    _write(
        tmp_path,
        "backend/core/mod.py",
        "try:\n    x = ml()\nexcept Exception as e:\n    _logger.warning('Fallback: %s', e)\n    return None\n",
    )
    assert "silent_fallback_no_log" not in _rules(tmp_path)
    _write(
        tmp_path,
        "backend/core/mod.py",
        "try:\n    x = ml()\nexcept Exception as e:\n    LOGGER.error('Fallback: %s', e)\n    return None\n",
    )
    assert "silent_fallback_no_log" not in _rules(tmp_path)


def test_handler_without_any_log_call_flagged(tmp_path: Path) -> None:
    """Ohne jeden Log-Aufruf bleibt der Fallback stumm → Befund (§V6 (copilot-instructions.md))."""
    _write(
        tmp_path,
        "backend/core/mod.py",
        "def run(audio):\n    try:\n        return work(audio)\n    except Exception:\n        return audio\n",
    )
    assert "silent_fallback_no_log" in _rules(tmp_path)


def test_audit_facade_counts_as_logging(tmp_path: Path) -> None:
    """Verifizierte Audit-Fassade (`_audit_log`) erfüllt §V6 (copilot-instructions.md).

    2026-10-05 geprüft: alle `_audit_log`-Definitionen im Repo delegieren an
    einen echten Logger (logger.error/warning/info bzw. _logger.*). Die Regel
    meldete sie vorher fälschlich als stumm.
    """
    _write(
        tmp_path,
        "backend/core/mod.py",
        "import logging\nlogger = logging.getLogger(__name__)\n"
        'def _audit_log(level, message):\n    {"error": logger.error}.get(level, logger.info)(message)\n'
        "def run(audio):\n    try:\n        return work(audio)\n"
        "    except Exception as e:\n        _audit_log('error', str(e))\n        return audio\n",
    )
    assert "silent_fallback_no_log" not in _rules(tmp_path)


def test_walltime_clock_mismatch_detected(tmp_path: Path) -> None:
    """Persistierter Wall-Clock-Wert vs. time.monotonic() → Epochen-Mismatch."""
    _write(
        tmp_path,
        "backend/core/mod.py",
        "import time\ndef store(fp):\n    fp.last_updated = time.time()\n    return fp\n"
        "def load(fp):\n    if time.monotonic() - fp.last_updated > 86400:\n        return None\n    return fp\n",
    )
    rules = _rules(tmp_path)
    assert rules.get("walltime_clock_mismatch"), "Epochen-Mismatch muss gemeldet werden"
    assert rules["walltime_clock_mismatch"][0].severity == "high"


def test_walltime_clock_consistent_not_flagged(tmp_path: Path) -> None:
    """Konsistente Uhr (Dauer-Messung mit perf_counter) ist kein Befund."""
    _write(
        tmp_path,
        "backend/core/mod.py",
        "import time\ndef run():\n    t0 = time.perf_counter()\n    work()\n    return time.perf_counter() - t0\n",
    )
    assert "walltime_clock_mismatch" not in _rules(tmp_path)


def test_wallclock_ttl_housekeeping_classified(tmp_path: Path) -> None:
    """TTL-Ablauf im Datei-Haushalt: kein §G5-Verstoß, aber sichtbar ausgewiesen."""
    _write(
        tmp_path,
        "backend/core/mod.py",
        "import os\nimport time\ndef cleanup_expired(max_age_days=7):\n"
        "    cutoff = time.time() - max_age_days * 86400\n    removed = 0\n"
        "    for name in os.listdir('.'):\n        if os.path.getmtime(name) < cutoff:\n"
        "            os.remove(name)\n            removed += 1\n    return removed\n",
    )
    rules = _rules(tmp_path)
    assert "determinism_time_usage" not in rules, "TTL-Haushalt ist kein Audio-Determinismus-Verstoß"
    assert rules.get("wallclock_ttl_housekeeping"), "TTL-Haushalt muss sichtbar bleiben"


def test_module_logger_in_comment_does_not_count(tmp_path: Path) -> None:
    """Ein auskommentiertes getLogger() entlastet das Modul nicht."""
    _write(
        tmp_path,
        "backend/core/mod.py",
        "# logger = logging.getLogger(__name__)\ndef f():\n    try:\n        x = g()\n    except Exception:\n        return None\n",
    )
    assert "module_logger_missing" in _rules(tmp_path)


def test_nan_guard_token_in_docstring_does_not_count(tmp_path: Path) -> None:
    """§0a verlangt echten Schutz-Code, keinen Docstring-Hinweis."""
    _write(
        tmp_path,
        "backend/core/phases/phase_98_demo.py",
        'import numpy as np\ndef process(audio):\n    """Nutzt früher np.nan_to_num()."""\n    return audio * 2.0\n',
    )
    assert "nan_inf_guard_missing" in _rules(tmp_path)


def test_dither_docstring_example_not_flagged(tmp_path: Path) -> None:
    """§V5 (copilot-instructions.md) prüft Audio-Quantisierung im Code, nicht Docstring-Beispiele."""
    _write(
        tmp_path,
        "backend/core/dsp/x.py",
        'def f(audio):\n    """Historisch: audio.astype(np.int16) ohne Dither."""\n    return audio\n',
    )
    assert "dither_missing_int_conversion" not in _rules(tmp_path)


# ── §V5/§V6 gelten für ALLE Produktionswurzeln (2026-12-04, §III.14 (copilot-instructions.md)) ──────────────
_SILENT_FALLBACK = (
    "def run(audio):\n    try:\n        return work(audio)\n    except Exception:\n        return audio\n"
)


@pytest.mark.parametrize("root", ["plugins", "Aurik10/ui", "cli", "forensics"])
def test_silent_fallback_scope_covers_all_production_roots(tmp_path: Path, root: str) -> None:
    """Die ML→DSP-Fallbacks liegen in plugins/ — der §V6-Scan darf nicht bei backend/ und denker/ enden."""
    _write(tmp_path, f"{root}/mod.py", _SILENT_FALLBACK)
    assert "silent_fallback_no_log" in _rules(tmp_path)


def test_silent_fallback_not_scanned_outside_production_roots(tmp_path: Path) -> None:
    _write(tmp_path, "tools/mod.py", _SILENT_FALLBACK)
    assert "silent_fallback_no_log" not in _rules(tmp_path)


@pytest.mark.parametrize(
    "call", ['self._warn_once("k", "Fallback %s", exc)', 'self._activate_fallback(f"Fehler: {exc}")']
)
def test_warn_and_activate_fallback_facades_count_as_logging(tmp_path: Path, call: str) -> None:
    """`_warn_once`/`_activate_fallback` delegieren verifiziert an `logger.warning` (Cantus/Symphonia)."""
    _write(
        tmp_path,
        "plugins/p.py",
        f"def run(self, audio):\n    try:\n        return work(audio)\n    except Exception as exc:\n        {call}\n        return audio\n",
    )
    assert "silent_fallback_no_log" not in _rules(tmp_path)


def test_pure_fallback_computation_does_not_count_as_logging(tmp_path: Path) -> None:
    """`_dsp_fallback_output()` berechnet nur ein Ergebnis — kein Logging-Nachweis (sonst Falsch-Negativ)."""
    _write(
        tmp_path,
        "plugins/p.py",
        "def run(self, audio):\n    try:\n        return work(audio)\n"
        "    except Exception:\n        return self._dsp_fallback_output(audio)\n",
    )
    assert "silent_fallback_no_log" in _rules(tmp_path)


def test_exception_propagated_via_return_is_not_silent(tmp_path: Path) -> None:
    """`except … as exc: return False, f"…{exc}"` meldet den Fehler an den Aufrufer — kein stiller Fallback."""
    _write(
        tmp_path,
        "backend/core/mod.py",
        'def check(x):\n    try:\n        return validate(x)\n    except Exception as exc:\n        return False, f"ungültig: {exc}"\n',
    )
    assert "silent_fallback_no_log" not in _rules(tmp_path)
    # Gebunden, aber verworfen → bleibt ein Befund
    _write(
        tmp_path,
        "backend/core/mod.py",
        "def check(x):\n    try:\n        return validate(x)\n    except Exception as exc:\n        return None\n",
    )
    assert "silent_fallback_no_log" in _rules(tmp_path)


def test_no_log_marker_requires_reason(tmp_path: Path) -> None:
    """`# no-log: <Grund>` ist die begründete Ausnahme (Konvention von scripts/audit_exception_logging.py)."""
    handler = "def f(v):\n    try:\n        return float(v)\n    except ValueError:{marker}\n        return 0.0\n"
    _write(tmp_path, "backend/core/mod.py", handler.format(marker="  # no-log: Zahlen-Sanitizer"))
    assert "silent_fallback_no_log" not in _rules(tmp_path)
    _write(tmp_path, "backend/core/mod.py", handler.format(marker="  # no-log:"))
    assert "silent_fallback_no_log" in _rules(tmp_path), "ohne Begründung zählt die Marke nicht"
    _write(tmp_path, "backend/core/mod.py", handler.format(marker=""))
    assert "silent_fallback_no_log" in _rules(tmp_path)


def test_dither_scope_and_cast_arguments(tmp_path: Path) -> None:
    """§V5 (copilot-instructions.md) gilt auch in plugins/ und für `astype(np.int16, copy=False)`."""
    _write(tmp_path, "plugins/p.py", "x = (audio * 32767.0).astype(np.int16, copy=False)\n")
    assert "dither_missing_int_conversion" in _rules(tmp_path)


def test_v5_exempt_marker_with_category_and_reason_frees_the_cast(tmp_path: Path) -> None:
    """N3: Nicht-Audio-Casts sind nur über geschlossene Kategorien mit Grund freigestellt."""
    for category in ("index", "maske", "hash", "analyse"):
        _write(
            tmp_path,
            "plugins/p.py",
            f"e = np.diff(m.astype(np.int8))  # v5-exempt: {category} — kein Audio, nie hörbar\n",
        )
        assert "dither_missing_int_conversion" not in _rules(tmp_path), category


@pytest.mark.parametrize(
    "comment",
    [
        "# v5-exempt: laut — Kategorie existiert nicht",
        "# v5-exempt: maske",
        "# v5-exempt: maske —",
        "# §V5 (copilot-instructions.md): Masken-Cast, kein Audio — Dither entfällt",
    ],
)
def test_v5_exemption_needs_a_closed_category_and_a_reason(tmp_path: Path, comment: str) -> None:
    """Freie Kommentare, unbekannte Kategorien und fehlende Gründe stellen den Cast NICHT mehr frei."""
    _write(tmp_path, "plugins/p.py", f"e = np.diff(m.astype(np.int8))  {comment}\n")
    assert "dither_missing_int_conversion" in _rules(tmp_path)


def test_v5_exempt_marker_two_lines_away_counts_but_not_further(tmp_path: Path) -> None:
    near = "# v5-exempt: maske — Binärmaske\nx = 1\ne = np.diff(m.astype(np.int8))\n"
    far = "# v5-exempt: maske — Binärmaske\nx = 1\ny = 2\nz = 3\ne = np.diff(m.astype(np.int8))\n"
    _write(tmp_path, "plugins/p.py", near)
    assert "dither_missing_int_conversion" not in _rules(tmp_path)
    _write(tmp_path, "plugins/p.py", far)
    assert "dither_missing_int_conversion" in _rules(tmp_path)


def test_dither_word_in_comment_is_no_context_but_dither_code_is(tmp_path: Path) -> None:
    """N3: Nur echter Dither-CODE im Fenster entlastet — das Wort „dither“ im Kommentar nicht."""
    _write(tmp_path, "backend/core/dsp/x.py", "audio = audio.astype(np.int16)  # dither kommt später\n")
    assert "dither_missing_int_conversion" in _rules(tmp_path)
    _write(tmp_path, "backend/core/dsp/x.py", "audio = quantize_to_int(audio, 16)\nraw = audio.astype(np.int16)\n")
    assert "dither_missing_int_conversion" not in _rules(tmp_path)


def test_ritual_dither_comment_is_a_finding(tmp_path: Path) -> None:
    """N3: Der Ritual-Kommentar ist verboten — er stand an 33 Stellen auch an Nicht-Export-Pfaden."""
    _write(tmp_path, "plugins/p.py", "x = 1  # §V5 (copilot-instructions.md) Dither applied at export level\n")
    assert "ritual_dither_comment" in _rules(tmp_path)
    _write(tmp_path, "tests/t.py", "x = 1  # Dither applied at export level\n")  # Tests sind kein Produktionspfad
    assert len(_rules(tmp_path)["ritual_dither_comment"]) == 1


_LOW_LEVEL_HANDLER = (
    "def f():\n    try:\n        g()\n    except Exception as exc:\n"
    '        logger.{level}("Torch-Kern nicht verfügbar: %s — ONNX-CPU-Pfad", exc)\n'
)


@pytest.mark.parametrize(("level", "flagged"), [("debug", True), ("info", True), ("warning", False)])
def test_fallback_message_logged_below_warning_is_listed(level: str, flagged: bool) -> None:
    """N5: Ein Handler, der den Ersatzpfad nennt, ihn aber nur auf debug/info meldet, ist ein Pegel-Befund."""
    import ast

    source = _LOW_LEVEL_HANDLER.format(level=level)
    hits = low_level_fallback_handlers(ast.parse(source), source.splitlines())
    assert bool(hits) is flagged


def test_fallback_log_level_marker_needs_a_reason() -> None:
    import ast

    with_reason = _LOW_LEVEL_HANDLER.replace(
        "except Exception as exc:", "except Exception as exc:  # log-level: Best-Effort-Probe, kein Qualitätspfad"
    ).format(level="debug")
    without_reason = _LOW_LEVEL_HANDLER.replace(
        "except Exception as exc:", "except Exception as exc:  # log-level:"
    ).format(level="debug")
    assert low_level_fallback_handlers(ast.parse(with_reason), with_reason.splitlines()) == []
    assert low_level_fallback_handlers(ast.parse(without_reason), without_reason.splitlines()) != []


def test_module_logger_required_in_plugins(tmp_path: Path) -> None:
    _write(tmp_path, "plugins/p.py", "def f():\n    try:\n        g()\n    except Exception:\n        pass\n")
    assert "module_logger_missing" in _rules(tmp_path)
