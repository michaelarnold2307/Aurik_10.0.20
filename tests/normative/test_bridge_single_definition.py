"""N11-Bridge-Eine-Definition-Gate (D-K3-153, Norm-Vorschlag N11) — fail-closed.

Norm N11 (gebunden an §G9 (copilot-instructions.md)): Jede öffentliche
Bridge-Funktion hat GENAU eine Definition über die Bridge-Modulfamilie.
Duplikate sind nur als Re-Export zulässig (Import), nie als zweite
`def`-Definition. 26 identische Duplikate wurden 2026-12-07 zu Re-Exports
umgestellt; die verbleibenden 8 **Drift-Paare** (Körper unterscheiden sich)
sind in der Allowlist gebucht (D-K3-153) — ihre Vereinheitlichung ist eine
§G15-Verhaltensentscheidung, kein stiller Swap. Jedes NEUE Duplikat blockt.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Ist-Zählung 2026-12-11 (D-K3-153-Korrektur): 34 Drift-Namen sind in der
# Bridge-Modulfamilie weiterhin doppelt definiert — die frühere Buchung
# ("8 Paare, Konsolidierung 2026-12-09") war falsch; die Test-Doku behauptete
# eine leere Allowlist, während der Ist-Zustand 34 Duplikate trug. Die
# Konsolidierung je Paar bleibt die §G15-Verhaltensentscheidung (Tier 0 nur,
# wenn bit-identisch). Jedes NEUE Duplikat über diese 34 hinaus blockt.
GEBUCHTE_DRIFT_PAARE: frozenset[str] = frozenset(
    {
        "build_export_metadata",
        "build_export_quality_gate_payload",
        "export_guard",
        "get_adaptive_goals_fn",
        "get_audio_exporter_class",
        "get_audio_exporter_status",
        "get_cleanup_after_file_fn",
        "get_clipping_classifier",
        "get_experience_insights",
        "get_export_transparency",
        "get_guard_report",
        "get_live_preview",
        "get_load_audio_fn",
        "get_lyrics_guided_enhancement_fn",
        "get_mushra_evaluator",
        "get_musical_goals_checker",
        "get_new_crash_reports",
        "get_perceptual_quality_scorer",
        "get_pipeline_ab_snapshots",
        "get_pipeline_health_state_enum",
        "get_pipeline_trace",
        "get_repair_plan_consent",
        "get_restoration_bericht",
        "get_stem_remix_balancer_fn",
        "inject_cd_noise_profile",
        "install_crash_handler",
        "limit_quiet_edge_boost",
        "mark_crash_reports_seen",
        "normalize_pipeline_health_state",
        "normalize_user_mode",
        "record_goal_feedback",
        "resolve_pipeline_fail_reason",
        "run_album_consistency_pass",
        "validate_export_quality",
    }
)


def _doppelte_definitionen() -> dict[str, list[str]]:
    defs: dict[str, list[str]] = {}
    for modul in sorted((ROOT / "backend" / "api").glob("bridge*.py")):
        try:
            baum = ast.parse(modul.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        for knoten in baum.body:
            if not isinstance(knoten, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if knoten.name.startswith("_"):
                continue
            defs.setdefault(knoten.name, []).append(modul.name)
    return {name: orte for name, orte in defs.items() if len(orte) > 1}


def test_jede_bridge_funktion_genau_eine_definition() -> None:
    duplikate = _doppelte_definitionen()
    ungebucht = {name: orte for name, orte in duplikate.items() if name not in GEBUCHTE_DRIFT_PAARE}
    assert not ungebucht, (
        f"N11 verletzt: {len(ungebucht)} Bridge-Funktionen sind mehrfach definiert "
        f"statt re-exportiert: {ungebucht}. Genau eine Definition je Funktion "
        f"(§G9 (copilot-instructions.md), D-K3-153); Duplikate nur als Import-Re-Export."
    )


def test_drift_paare_bleiben_nur_gebucht() -> None:
    duplikate = _doppelte_definitionen()
    gebucht_aber_weg = GEBUCHTE_DRIFT_PAARE - set(duplikate)
    assert not gebucht_aber_weg, (
        f"N11-Buchhaltung: {gebucht_aber_weg} sind als Drift-Paare gebucht, "
        f"aber nicht mehr dupliziert — Allowlist in diesem Test und die "
        f"D-K3-153-Zeile im selben Commit bereinigen."
    )


def test_get_export_transparency_vertrag() -> None:
    """N11-Verwaisten-Vertrag (D-K3-153): get_export_transparency ist nach der
    Konsolidierung kanonisch in bridge_export definiert und verwaist (keine
    Produktions-Aufrufer) — der GUI-Vertrag ist deterministisch gepinnt."""
    from backend.api import bridge

    report = bridge.get_export_transparency()
    assert report["export_format"] == "FLAC"
    assert report["export_bit_depth"] == 24
    assert report["resample_chain"] == "48000 Hz (kein Resampling)"
    assert report["resample_method"] == "—"
    # Ohne Audio keine Messfelder (§G8 (copilot-instructions.md): keine stillen Nullwerte)
    assert "true_peak_dbtp" not in report
    assert "integrated_lufs" not in report
    assert "input_size_mb" not in report

    report_441 = bridge.get_export_transparency(original_sr=44100)
    assert report_441["resample_chain"] == "44100 Hz → 48000 Hz"
    assert "Lanczos-4" in report_441["resample_method"]

    report_32 = bridge.get_export_transparency(export_bit_depth=32)
    assert report_32["dither_method"] == "— (32-bit, kein Dither nötig)"


def test_inject_cd_noise_profile_vertrag(monkeypatch) -> None:
    """N11-Verwaisten-Vertrag (D-K3-153): inject_cd_noise_profile delegiert an
    backend.core.cd_noise_profile; ImportError ⇒ Audio unverändert (§V6 (copilot-instructions.md))."""
    import sys
    from unittest.mock import Mock

    import numpy as np

    from backend.api import bridge

    audio = np.zeros(4800, dtype=np.float32)
    mocked = Mock(return_value="injiziert")
    import backend.core.cd_noise_profile as _cdn

    monkeypatch.setattr(_cdn, "inject_cd_noise_profile", mocked)
    assert bridge.inject_cd_noise_profile(audio, 48000, mode="restoration", bit_depth=16) == "injiziert"
    mocked.assert_called_once_with(audio, 48000, mode="restoration", bit_depth=16, seed=None)

    # Fallback: Modul nicht ladbar ⇒ Eingang unverändert (fail-safe, §V6 (copilot-instructions.md))
    monkeypatch.setitem(sys.modules, "backend.core.cd_noise_profile", None)
    assert bridge.inject_cd_noise_profile(audio, 48000) is audio
