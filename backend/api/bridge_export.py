"""Aurik 10 — Bridge: Export-Guard (§3.1 Spec 08)
===================================================
Export-Absicherung für Frontend/CLI → Backend-Core.

Enthält:
  - export_guard (NaN/Inf-frei, [-1,1] geclippt) — PFLICHT vor jedem sf.write
  - Export-Transparenz (§v10.700 A5): Resample-Kette, True-Peak, LUFS, Dateigröße
  - validate_export_quality (chroma_correlation ≥ 0.80 catastrophic check)
  - build_export_quality_gate_payload (export_workflow-compatible payload)
  - build_export_metadata (ExportMetadata mit fidelity_guards Telemetrie)

Referenz: AGENTS.md §1 (Normative Kette), .github/copilot-instructions.md §V4 Bridge-Verbot.
"""

# pylint: disable=import-outside-toplevel
# cspell:disable

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


def _coerce_dict_str_any(raw: Any) -> dict[str, Any]:
    """Normalisiert optionale Metadaten auf ein dict[str, Any]."""
    return dict(raw) if isinstance(raw, dict) else {}


def _coerce_list_any(raw: Any) -> list[Any]:
    """Normalisiert optionale Metadaten auf eine Liste."""
    return list(raw) if isinstance(raw, list) else []


def _defect_audibility_evidence(meta: dict[str, Any]) -> dict[str, Any] | None:
    report = meta.get("defect_residual_audibility")
    if not isinstance(report, dict):
        report = meta.get("audibility_gate")
    return dict(report) if isinstance(report, dict) else None


def _export_level_dbfs(audio: np.ndarray) -> float:
    """§2.45a: Über laute Frames mitteln, ohne gegenphasige Kanäle auszulöschen."""
    from backend.core.audio_layout import to_samples_first

    frames = to_samples_first(np.asarray(audio))
    if not frames.size:
        return float("nan")
    gated_power = total_power = 0.0
    gated_samples = 0
    for start in range(0, len(frames), 2048):
        block = frames[start : start + 2048].astype(np.float64, copy=False)
        power = float(np.sum(block * block))
        if not np.isfinite(power):
            return float("nan")
        total_power += power
        if power / block.size + 1e-12 > 1e-5:  # −50 dBFS
            gated_power += power
            gated_samples += block.size
    mean_power = gated_power / gated_samples if gated_samples else total_power / frames.size
    return float(10.0 * np.log10(mean_power + 1e-12))


def _compute_export_signal_signature(audio: np.ndarray, sr: int) -> dict[str, float]:
    """Berechnet die Signalmerkmale des materialadaptiven Exportprofils."""
    from backend.core.audio_layout import to_samples_first

    arr = np.nan_to_num(np.asarray(audio, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    arr = to_samples_first(arr)
    if len(arr) < 128:
        return {"crest_db": 0.0, "hf_ratio": 0.0, "transient_ratio": 0.0, "micro_dynamic_db": 0.0}

    arr64 = arr.reshape(len(arr), -1).astype(np.float64, copy=False)
    peak = float(np.max(np.abs(arr64)) + 1e-12)
    rms = float(np.sqrt(np.mean(arr64 * arr64) + 1e-12))
    crest_db = float(20.0 * np.log10(max(peak / max(rms, 1e-8), 1e-8)))
    n_fft = min(16384, len(arr64))
    hf_ratio = 0.0
    if n_fft >= 512:
        spectrum = np.abs(np.fft.rfft(arr64[:n_fft] * np.hanning(n_fft)[:, None], axis=0)) ** 2
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / max(sr, 1))
        hf_ratio = float(np.clip(np.sum(spectrum[freqs >= 6000.0]) / (np.sum(spectrum) + 1e-12), 0.0, 1.0))

    delta = np.diff(arr64, axis=0, prepend=arr64[:1])
    diff = np.sqrt(np.mean(delta * delta, axis=1))
    transient_thr = max(float(np.percentile(diff, 99.0)), 1e-6)
    frame_rms_db = []
    for start in range(0, len(arr64) - 2048 + 1, 2048):
        chunk = arr64[start : start + 2048]
        frame_rms_db.append(10.0 * np.log10(np.mean(chunk * chunk) + 1e-12))
    micro_dynamic_db = np.percentile(frame_rms_db, 95) - np.percentile(frame_rms_db, 5) if frame_rms_db else 0.0
    return {
        "crest_db": float(np.clip(crest_db, 0.0, 40.0)),
        "hf_ratio": hf_ratio,
        "transient_ratio": float(np.mean(diff > transient_thr)),
        "micro_dynamic_db": float(np.clip(micro_dynamic_db, 0.0, 60.0)),
    }


def _compute_export_gate_adjustment(
    material_key: str, signal_signature: dict[str, float], result_obj: object
) -> tuple[float, float, str]:
    historical = {"wax_cylinder", "shellac", "wire_recording", "lacquer_disc", "vinyl", "tape", "reel_tape", "cassette"}
    modern = {"cd_digital", "dat", "lossless", "aac", "mp3_high", "streaming"}
    risk = 0.24 if material_key in historical else 0.0
    if signal_signature["crest_db"] >= 18.0:
        risk += 0.12
    if signal_signature["transient_ratio"] >= 0.01:
        risk += 0.12
    if signal_signature["micro_dynamic_db"] >= 14.0:
        risk += 0.08
    if signal_signature["hf_ratio"] <= 0.02 and material_key in historical:
        risk += 0.06
    notes = _coerce_dict_str_any(getattr(result_obj, "stage_notes", None))
    profile = _coerce_dict_str_any(notes.get("exzellenz_recovery_profile"))
    risk = float(np.clip(risk + float(profile.get("preserve_signal") or 0.0) * 0.20, 0.0, 1.0))
    if material_key in modern and risk <= 0.15:
        return 0.02, -0.4, f"modern_stable(risk={risk:.2f})"
    if risk >= 0.45:
        return -0.03, 0.8, f"fragile_or_transient_risk(risk={risk:.2f})"
    return 0.0, 0.0, f"neutral(risk={risk:.2f})"


# §2.54: Diagnostischer QE-Referenzwert und zulässiger Pegelabfall in dB.
_EXPORT_REFERENCES = {
    "mp3_low": (0.33, 5.0),
    "mp3_high": (0.40, 4.0),
    "aac": (0.38, 4.0),
    "streaming": (0.38, 4.0),
    "shellac": (0.35, 5.5),
    "wax_cylinder": (0.32, 6.0),
    "wire_recording": (0.34, 6.0),
    "cassette": (0.38, 4.5),
    "tape": (0.42, 4.5),
    "reel_tape": (0.42, 4.0),
    "vinyl": (0.45, 3.5),
    "lacquer_disc": (0.42, 4.0),
    "minidisc": (0.45, 3.5),
    "cd_digital": (0.55, 2.5),
    "dat": (0.55, 2.5),
    "lossless": (0.55, 2.5),
}


def _export_context_with_measurement(result: object, reference_audio: np.ndarray | None, sr: int) -> dict[str, Any]:
    raw_meta = getattr(result, "metadata", None)
    meta = _coerce_dict_str_any(raw_meta)
    if reference_audio is None:
        return meta
    restored = np.asarray(getattr(result, "audio", result))
    material = getattr(result, "material", None) or getattr(result, "material_type", "")
    key = str(getattr(material, "value", material) or "").lower().rsplit(".", 1)[-1]
    signature = _compute_export_signal_signature(restored, sr)
    qe_delta, level_delta, profile = _compute_export_gate_adjustment(key, signature, result)
    qe, level = _EXPORT_REFERENCES.get(key, (0.45, 4.0))
    drop = _export_level_dbfs(reference_audio) - _export_level_dbfs(restored)
    logger.info("Ausgabe-Gate-Profil: %s · Material=%s · Pegelabfall=%.2f dB", profile, key, drop)
    measured = {
        "export_gate_profile": profile,
        "export_gate_material": key,
        "export_gate_level_drop_db": drop if np.isfinite(drop) else None,
        "export_gate_signal_signature": signature,
        "export_gate_thresholds": {
            "quality_estimate": float(np.clip(qe + qe_delta, 0.25, 0.70)),
            "level_drop_db": float(np.clip(level + level_delta, 1.5, 8.5)),
        },
    }
    meta.update(measured)
    if isinstance(raw_meta, dict):
        raw_meta.update(measured)
    return meta


# ---------------------------------------------------------------------------
# Export-Guard (PFLICHT vor jedem sf.write / AudioExporter.export)
# ---------------------------------------------------------------------------


def export_guard(audio: np.ndarray) -> np.ndarray:
    """Stellt sicher, dass Audio NaN/Inf-frei und auf [-1, 1] geclippt ist.

    Muss vor jedem ``sf.write()`` oder ``AudioExporter.export()`` aufgerufen
    werden. Entspricht der Numerischen Robustheit-Pflicht (§3.1 Spec 08).

    Args:
        audio: Audio-Array (float32 oder float64).

    Returns:
        Bereinigtes Audio (float32, kein NaN/Inf, Werte ∈ [-1, 1]).
    """
    audio = np.asarray(audio, dtype=np.float32)
    audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
    audio = np.clip(audio, -1.0, 1.0)
    return audio


# ---------------------------------------------------------------------------
# Export-Transparenz (§v10.700 A5) — Resample-Kette, True-Peak, LUFS, Dateigröße
# ---------------------------------------------------------------------------


def get_export_transparency(
    input_path: str = "",
    output_path: str = "",
    output_audio: np.ndarray | None = None,
    output_sr: int = 48000,
    original_audio: np.ndarray | None = None,
    original_sr: int = 48000,
    export_bit_depth: int = 24,
    export_format: str = "FLAC",
    dither_method: str = "TPDF + Noise-Shaping (Fehlerrückführung)",
) -> dict[str, Any]:
    """§v10.700 A5: Export-Transparenz — berechnet Export-Metadaten für die GUI.

    Liefert: Resample-Kette, True-Peak, LUFS, Dateigröße vorher/nachher, Dither.
    Kann von CLI und GUI nach dem Export aufgerufen werden.
    """
    import os
    from pathlib import Path

    _report: dict[str, Any] = {
        "resample_chain": f"{original_sr} Hz → {output_sr} Hz"
        if original_sr != output_sr
        else f"{original_sr} Hz (kein Resampling)",
        "resample_method": "Lanczos-4 (scipy.signal.resample_poly)" if original_sr != output_sr else "—",
        "export_format": export_format,
        "export_bit_depth": export_bit_depth,
        "dither_method": dither_method if export_bit_depth < 32 else "— (32-bit, kein Dither nötig)",
    }

    # True-Peak
    if output_audio is not None:
        try:
            from backend.core.audio_exporter import _approx_true_peak

            _tp_db = float(_approx_true_peak(output_audio, output_sr))
            _report["true_peak_dbtp"] = round(_tp_db, 2)
            _report["true_peak_ok"] = _tp_db <= -1.0  # EBU R128: ≤ -1 dBTP
        except Exception as _tp_exc:
            logger.warning("§G93 bridge: True-Peak-Messung fehlgeschlagen → None: %s", _tp_exc, exc_info=True)
            _report["true_peak_dbtp"] = None
            _report["true_peak_ok"] = None

    # LUFS
    if output_audio is not None:
        try:
            mono = output_audio if output_audio.ndim == 1 else output_audio.mean(axis=-1)
            rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2)) + 1e-12)
            _lufs_approx = float(20.0 * np.log10(rms)) - 0.0  # RMS ≈ LUFS für stationäre Signale
            _report["integrated_lufs"] = round(_lufs_approx, 1)
        except Exception as _lufs_exc:
            logger.warning("§G93 bridge: LUFS-Messung fehlgeschlagen → None: %s", _lufs_exc, exc_info=True)
            _report["integrated_lufs"] = None

    # Dateigröße
    if input_path and Path(input_path).exists():
        _report["input_size_mb"] = round(os.path.getsize(input_path) / (1024 * 1024), 2)
        _report["input_size_label"] = f"{_report['input_size_mb']:.1f} MB"
    if output_path and Path(output_path).exists():
        _report["output_size_mb"] = round(os.path.getsize(output_path) / (1024 * 1024), 2)
        _report["output_size_label"] = f"{_report['output_size_mb']:.1f} MB"
        if "input_size_mb" in _report:
            _delta = _report["output_size_mb"] - _report["input_size_mb"]
            _report["size_delta_label"] = f"{_report['input_size_label']} → {_report['output_size_label']}"

    return _report


# ---------------------------------------------------------------------------
# validate_export_quality — chroma_correlation ≥ 0.80 catastrophic check
# ---------------------------------------------------------------------------


def validate_export_quality(result: object) -> tuple[bool, list[str]]:
    """Validiert export quality based on RestorationResult fields.

    Delegates to :func:`backend.exporter.validate_export_quality`.
    Returns ``(passed, warnings)`` — *passed* is False only on catastrophic
    tonal shift (chroma < 0.80).
    """
    try:
        from backend.exporter import validate_export_quality as _veq

        return _veq(result)  # type: ignore[no-any-return]
    except Exception as exc:
        logger.warning("validieren_Ausgabe_quality nicht verfuegbar -> §0c degraded: %s", exc)
        return False, ["Bridge-Export-Gate nicht verfügbar — Export erfolgt degraded (§0c)"]


# ---------------------------------------------------------------------------
# build_export_quality_gate_payload — export_workflow-compatible payload
# ---------------------------------------------------------------------------


def _resolve_export_gate_outcome(
    result: object,
    validation: tuple[bool, list[str]],
    meta: dict[str, Any],
    fail_reasons: list[Any],
    fqf: dict[str, Any],
) -> tuple[bool, list[str], str, str]:
    """§0c: Ein vorgelagertes OK kann ein späteres Export-Veto nicht aufheben."""
    passed, warnings = validation
    status = str(meta.get("degradation_status") or "").strip().lower()
    reason = str(meta.get("fail_reason") or "")
    typed_status = getattr(result, "degradation_status", None)
    if status in {"", "ok"} and isinstance(typed_status, str):
        status = typed_status.strip().lower()
    typed_reason = getattr(result, "fail_reason", None)
    if not reason and isinstance(typed_reason, str):
        reason = typed_reason
    drop = meta.get("export_gate_level_drop_db")
    limit = _coerce_dict_str_any(meta.get("export_gate_thresholds")).get("level_drop_db")
    if "export_gate_level_drop_db" in meta and (not isinstance(drop, (int, float)) or not np.isfinite(drop)):
        warnings = [*warnings, "KRITISCH: Pegelprüfung nicht möglich — leeres oder nicht endliches Audio"]
        passed = False
    elif isinstance(drop, (int, float)) and isinstance(limit, (int, float)) and drop > limit:
        warnings = [*warnings, f"KRITISCH: Pegelabfall={drop:.2f}dB>{limit:.1f}dB"]
        passed = False
    floor = str(fqf.get("status") or "").strip().lower()
    floor_failed = bool(fqf.get("triggered")) and floor in {"recovered", "degraded", "failed", "fail"}
    if not reason and fail_reasons:
        first = fail_reasons[0]
        reason = str(first.get("error_code") or "QUALITY_GATE_FAILED") if isinstance(first, dict) else str(first)
    if not passed and not reason and warnings:
        reason = next((warning for warning in warnings if warning.startswith("KRITISCH:")), warnings[0])
    if floor_failed and not reason:
        reason = str(fqf.get("reason") or "fallback_quality_floor_triggered")

    if status in {"", "ok", "recovered"}:
        if not passed or (floor_failed and floor != "recovered"):
            status = "degraded"
        elif floor_failed or status == "recovered":
            status = "recovered"
        elif fail_reasons:
            status = "degraded"
        else:
            status = status or "ok"
    passed = passed and status == "ok"
    if not passed and reason and reason not in warnings:
        warnings = [reason, *warnings]
    return passed, warnings, status, reason


def build_export_quality_gate_payload(
    result: object, *, reference_audio: np.ndarray | None = None, sr: int = 48000
) -> dict[str, Any]:
    """Erstellt export_workflow-compatible quality_gate payload from a result object.

    This is the canonical bridge-side payload builder used by frontend/CLI callers
    before calling ``backend.core.export_workflow.export_audio``.
    """
    meta = _export_context_with_measurement(result, reference_audio, sr)

    fail_reasons: list[Any] = _coerce_list_any(meta.get("fail_reasons"))
    fqf = _coerce_dict_str_any(meta.get("fallback_quality_floor"))
    passed, warnings, degradation_status, primary_fail_reason = _resolve_export_gate_outcome(
        result, validate_export_quality(result), meta, fail_reasons, fqf
    )
    _export_gate_thresholds_raw = meta.get("export_gate_thresholds")
    export_gate_thresholds = _coerce_dict_str_any(_export_gate_thresholds_raw)
    _export_gate_signal_signature_raw = meta.get("export_gate_signal_signature")
    export_gate_signal_signature = _coerce_dict_str_any(_export_gate_signal_signature_raw)
    audibility_report = _defect_audibility_evidence(meta)

    fqf_status = str(fqf.get("status", "")).strip().lower()
    fqf_attempts_raw = fqf.get("attempts", 0)
    fqf_attempts = int(fqf_attempts_raw) if isinstance(fqf_attempts_raw, (int, float)) else 0

    # §D-K3-105: derselbe EINE Ableitungspfad wie der kanonische Builder
    # (`build_export_quality_gate_payload` in bridge.py) — kein zweites Regelwerk
    # (§G9 (copilot-instructions.md)). Lazy-Import, weil bridge.py dieses Modul
    # nicht kennt; ein Fehlschlag bleibt fail-safe — §V6 (copilot-instructions.md).
    try:
        from backend.api.bridge import _export_gate_kontext as _gate_kontext_fn

        _gate_ctx = _gate_kontext_fn(
            result,
            meta,
            _coerce_dict_str_any(getattr(result, "stage_notes", None)),
            str(degradation_status or "").strip().lower(),
        )
    except Exception as _gate_ctx_exc:
        logger.warning(
            "bridge_export.py: Gate-Kontext nicht auflösbar — Export-Gate bleibt ohne Profil: %s", _gate_ctx_exc
        )
        _gate_ctx = {
            "profile": "",
            "profile_source": "absent",
            "material": "",
            "material_source": "absent",
            "preserve_signal": 0.0,
            "thresholds": export_gate_thresholds,
            "thresholds_source": "export_gate_meta" if export_gate_thresholds else "absent",
        }
    export_gate_profile = str(_gate_ctx["profile"])
    export_gate_material = str(_gate_ctx["material"])
    export_gate_preserve_signal = float(_gate_ctx["preserve_signal"])
    _export_gate_thresholds_source = str(_gate_ctx["thresholds_source"])

    # §GO/NO-GO (§0c-Kopplung): Deterministischer Hör-Verdict aus den
    # vorhandenen Proxies — degradiert den Export bei NO_GO, BLOCKIERT NIE
    # (bestmögliches sicheres Ergebnis wird immer exportiert).
    go_nogo_verdict: dict[str, Any] = {}
    try:
        from backend.core.go_nogo_export_gate import evaluate as _go_nogo_eval

        _audio_for_gate = getattr(result, "audio", None)
        _verdict = _go_nogo_eval(result, np.asarray(_audio_for_gate) if _audio_for_gate is not None else None)
        go_nogo_verdict = _verdict.as_dict()
        if _verdict.verdict == "NO_GO":
            passed = False
            degradation_status = "degraded" if degradation_status in {"", "ok", "recovered"} else degradation_status
            _first_reason = _verdict.reasons[0] if _verdict.reasons else "go_nogo_no_go"
            if not primary_fail_reason:
                primary_fail_reason = f"go_nogo:{_first_reason}"
            fail_reasons.append({"error_code": "GO_NO_GO_NO_GO", "detail": _first_reason})
        elif _verdict.verdict == "GO_CAUTION" and _verdict.cautions:
            warnings.extend(_verdict.cautions)
    except Exception as _gn_exc:
        logger.warning(
            "GO/NO-GO-Gate nicht verfügbar — Ausgabe unverändert (§V6 (copilot-instructions.md)): %s", _gn_exc
        )

    # §Level-3 Verdrahtung: Micro-Temporal-Envelope-Fidelity (MTEF) + Temporal-
    # Consistency-Guard (TCG) als Transparenz-Metriken Original→Restauriert.
    # Rein additiv — Metrics sind Zeugen (Hörordnung §1), kein Hard-Fail.
    mtef_metric: dict[str, Any] = {}
    tcg_metric: dict[str, Any] = {}
    _restored_audio = getattr(result, "audio", None)
    _original_audio = getattr(result, "original_audio", None)
    if _original_audio is None and isinstance(meta, dict):
        _original_audio = meta.get("original_audio")
    if _restored_audio is not None and _original_audio is not None:
        try:
            from backend.core.micro_temporal_envelope_fidelity import measure as _mtef_measure
            from backend.core.temporal_consistency_guard import TemporalConsistencyGuard as _TCG

            _mtef = _mtef_measure(np.asarray(_original_audio), np.asarray(_restored_audio), 48000)
            mtef_metric = {
                "fidelity_score": float(_mtef.fidelity_score),
                "pearson_attack": float(_mtef.pearson_attack),
                "pearson_syllable": float(_mtef.pearson_syllable),
                "pearson_note": float(_mtef.pearson_note),
            }
            _tcg = _TCG().check(np.asarray(_original_audio), np.asarray(_restored_audio), "export")
            tcg_metric = {
                "passed": bool(_tcg.passed),
                "energy_jumps": int(_tcg.energy_jumps),
                "noise_reintroduced": bool(_tcg.noise_reintroduced),
                "stereo_collapse": bool(_tcg.stereo_collapse),
                "warnings": list(_tcg.warnings),
            }
            if not _tcg.passed:
                warnings.extend(_tcg.warnings)
            if _mtef.fidelity_score < 0.55:
                warnings.append(f"micro_temporal_envelope_fidelity_low={_mtef.fidelity_score:.3f}")
        except Exception as _mt_exc:
            logger.debug("MTEF/TCG-Metriken nicht verfügbar: %s", _mt_exc)

    # Music-Lover Telemetrie: liefert musikalisch relevante Exportindikatoren
    # für UI/Reporter, ohne bestehende Gate-Semantik zu verändern.
    _goals_meta: dict[str, Any] = _coerce_dict_str_any(meta.get("musical_goals"))
    _goal_scores: dict[str, Any] = _coerce_dict_str_any(_goals_meta.get("scores"))
    _goal_thresholds: dict[str, Any] = _coerce_dict_str_any(_goals_meta.get("thresholds"))
    _goal_gaps: list[dict[str, Any]] = []
    for _goal_name, _thr_val in _goal_thresholds.items():
        try:
            _gap = max(0.0, float(_thr_val) - float(_goal_scores.get(_goal_name, 0.0)))
        except Exception:
            logger.debug("bridge: Goal-Gap-Berechnung für '%s' fehlgeschlagen, nutze 0.0", _goal_name)
            _gap = 0.0
        if _gap > 0.0:
            _goal_gaps.append({"goal": str(_goal_name), "gap": round(float(_gap), 4)})
    _goal_gaps.sort(key=lambda e: float(e.get("gap", 0.0)), reverse=True)

    _temporal_cont: dict[str, Any] = _coerce_dict_str_any(meta.get("temporal_continuity"))
    _temporal_hotspots: list[dict[str, Any]] = []
    for _phase_id, _entry in _temporal_cont.items():
        if not isinstance(_entry, dict):
            continue
        try:
            _gain_step = float(_entry.get("gain_step_db", 0.0) or 0.0)
            _variance_ratio = float(_entry.get("variance_ratio", 1.0) or 1.0)
        except Exception:
            logger.debug(
                "bridge: Temporal-Continuity für '%s' konnte nicht geparst werden, nutze Standardwerte", _phase_id
            )
            _gain_step = 0.0
            _variance_ratio = 1.0
        _hot = (abs(_gain_step) > 1.5) or (_variance_ratio > 2.5)
        if _hot:
            _temporal_hotspots.append(
                {
                    "phase": str(_phase_id),
                    "gain_step_db": round(_gain_step, 3),
                    "variance_ratio": round(_variance_ratio, 3),
                }
            )
    _temporal_hotspots = _temporal_hotspots[:5]

    _vqi_val = float(meta.get("vqi", getattr(result, "vqi", 0.0)) or 0.0)
    _sid_val = float(meta.get("singer_identity_cosine", 0.0) or 0.0)
    _qe_val = float(getattr(result, "quality_estimate", 0.0) or 0.0)
    _chroma_val = float(getattr(result, "chroma_correlation", 0.0) or 0.0)
    _lufs_delta_val = float(getattr(result, "lufs_delta", 0.0) or 0.0)

    _mcg: dict[str, Any] = _coerce_dict_str_any(meta.get("model_capability_report"))
    _mcg_summary: dict[str, Any] = _coerce_dict_str_any(_mcg.get("summary"))
    _all_sota_raw = _mcg_summary.get("all_sota_real")
    _vocal_cap_status = str(meta.get("vocal_restoration_capability_status", "") or "")
    _all_sota_real = True
    if isinstance(_all_sota_raw, bool):
        _all_sota_real = bool(_all_sota_raw)
    if _vocal_cap_status and _vocal_cap_status != "sota_real":
        _all_sota_real = False

    _degraded_caps = _coerce_list_any(_mcg_summary.get("degraded_capabilities"))
    _wcs_gate = _coerce_dict_str_any(meta.get("worldclass_composite_gate"))
    _threshold_evidence = _coerce_dict_str_any(meta.get("threshold_evidence"))
    _qe_threshold = float(export_gate_thresholds.get("quality_estimate", 0.0) or 0.0)
    _root_cause = str(primary_fail_reason or "").strip()
    _root_cause_l = _root_cause.lower()
    _pipeline_like_failure = (
        _root_cause_l.startswith("pipeline_blocked:")
        or "pipeline-fehler" in _root_cause_l
        or "pipeline_fehler" in _root_cause_l
        or "unexpected keyword argument" in _root_cause_l
        or "missing 1 required positional argument" in _root_cause_l
    )
    _failure_class = "none"
    if degradation_status in {"blocked", "critical_degraded", "degraded"}:
        if _pipeline_like_failure or (
            _export_gate_thresholds_source == "export_gate_meta" and _qe_threshold <= 0.0001 and bool(_root_cause)
        ):
            _failure_class = "technical_failure"
        else:
            _failure_class = "quality_failure"
    if _root_cause_l.startswith("pipeline_blocked:"):
        _root_cause = _root_cause.split(":", 1)[1].strip() or _root_cause

    _manual_action_required = False
    _allowed_user_decisions = ["mode_selection"]
    _export_policy = "normal_export"
    _confidence_level = "hoch"
    _listener_message = "Aurik hat die Restaurierung autonom als gehoersicher freigegeben."
    if degradation_status in {"blocked", "critical_degraded", "degraded"}:
        _export_policy = "input_or_best_safe_checkpoint"
        _confidence_level = "geschuetzt"
        _listener_message = (
            "Aurik hat ein Hoerrisiko erkannt und schuetzt den Nutzer mit dem besten sicheren Checkpoint."
        )
    elif degradation_status == "recovered" or fqf_status == "recovered":
        _export_policy = "best_available_restoration"
        _confidence_level = "begrenzt"
        _listener_message = (
            "Aurik hat die bestmoegliche Restaurierung erreicht und verbleibende Grenzen transparent markiert."
        )

    payload = {
        "passed": bool(passed),
        "fail_reason": primary_fail_reason,
        "root_cause": _root_cause,
        "failure_class": _failure_class,
        "fail_reasons": list(fail_reasons),
        "required_gates": ["musical_goals", "pqs", "oqs", "fallback_quality_floor", "go_nogo"],
        "recovery_attempted": bool(fqf_attempts > 0),
        "best_possible_reached": bool(fqf_status == "recovered"),
        "degradation_status": degradation_status,
        "go_nogo": go_nogo_verdict,
        "micro_temporal_envelope_fidelity": mtef_metric,
        "temporal_consistency": tcg_metric,
        "fallback_quality_floor": dict(fqf) if fqf else {},
        "profile": export_gate_profile,
        "profile_source": str(_gate_ctx["profile_source"]),
        "material": export_gate_material,
        "material_source": str(_gate_ctx["material_source"]),
        "preserve_signal": export_gate_preserve_signal,
        "thresholds": {
            "quality_estimate": _qe_threshold,
            "level_drop_db": float(export_gate_thresholds.get("level_drop_db", 0.0) or 0.0),
        },
        "measured_level_drop_db": (
            float(meta["export_gate_level_drop_db"])
            if isinstance(meta.get("export_gate_level_drop_db"), (int, float))
            and np.isfinite(meta["export_gate_level_drop_db"])
            else None
        ),
        "defect_residual_audibility": audibility_report,
        "audibility_evidence_status": str((audibility_report or {}).get("evidence_state", "not_provided")),
        "thresholds_source": str(_export_gate_thresholds_source),
        "signal_signature": {
            "crest_db": float(export_gate_signal_signature.get("crest_db", 0.0) or 0.0),
            "hf_ratio": float(export_gate_signal_signature.get("hf_ratio", 0.0) or 0.0),
            "transient_ratio": float(export_gate_signal_signature.get("transient_ratio", 0.0) or 0.0),
            "micro_dynamic_db": float(export_gate_signal_signature.get("micro_dynamic_db", 0.0) or 0.0),
        },
        "worldclass_composite_gate": {
            "wcs": float(np.clip(float(_wcs_gate.get("wcs", 0.0) or 0.0), 0.0, 1.0)),
            "threshold": float(np.clip(float(_wcs_gate.get("threshold", 0.0) or 0.0), 0.0, 1.0)),
            "profile": str(_wcs_gate.get("profile", "") or ""),
            "artifact_veto": bool(_wcs_gate.get("artifact_veto", False)),
            "passed": bool(_wcs_gate.get("passed", False)),
            # D-K3-60: Ehrlicher Evidenzstand — ein fehlendes Gate-Ergebnis ist
            # "nicht bewertet" (not_evaluated), keine stillen Nullwerte
            # (§G8 (copilot-instructions.md)).
            "evidence_state": "evaluated" if _wcs_gate else "not_evaluated",
        },
        "threshold_evidence": dict(_threshold_evidence) if _threshold_evidence else {},
        "user_confidence_summary": {
            "confidence_level": _confidence_level,
            "listener_message": _listener_message,
            "manual_action_required": _manual_action_required,
            "allowed_user_decisions": list(_allowed_user_decisions),
            "export_policy": _export_policy,
            "why_user_can_trust": [
                "Export-Gates pruefen Hoerschutz, Musical Goals und Fallback Quality Floor.",
                "Aurik faellt bei Risiko auf den besten sicheren Zustand zurueck.",
                "Der Nutzer muss keine Klangparameter setzen; nur die Moduswahl ist erlaubt.",
            ],
        },
        "musiclover": {
            "vocal_integrity": {
                "vqi": _vqi_val,
                "singer_identity_cosine": _sid_val,
                "vqi_tier": str(meta.get("vqi_tier", "") or ""),
                "vocal_no_harm_rollback": bool(meta.get("vocal_no_harm_rollback", False)),
            },
            "musical_goals": {
                "remaining_count": int(len(_goal_gaps)),
                "top_remaining_goals": list(_goal_gaps[:3]),
            },
            "stereo_integrity": {
                "mono_compatibility_warning": bool(meta.get("mono_compatibility_warning", False)),
            },
            "temporal_risk": {
                "hotspot_count": int(len(_temporal_hotspots)),
                "phase_hotspots": list(_temporal_hotspots),
            },
            "mastering": {
                "quality_estimate": _qe_val,
                "chroma_correlation": _chroma_val,
                "lufs_delta": _lufs_delta_val,
            },
            "decision_trace": {
                "degradation_status": str(degradation_status),
                "fail_reason": str(primary_fail_reason),
                "fail_reason_count": int(len(fail_reasons)),
                "recovery_attempted": bool(fqf_attempts > 0),
                "export_policy": _export_policy,
                "all_sota_real": bool(_all_sota_real),
                "vocal_restoration_capability_status": _vocal_cap_status,
                "degraded_capabilities": list(_degraded_caps) if isinstance(_degraded_caps, list) else [],
            },
        },
        "warnings": [str(w) for w in warnings],
    }

    try:
        meta_obj = getattr(result, "metadata", None)
        if isinstance(meta_obj, dict):
            meta_obj["fail_reason"] = primary_fail_reason
            meta_obj["degradation_status"] = degradation_status
            if fail_reasons and not isinstance(meta_obj.get("fail_reasons"), list):
                meta_obj["fail_reasons"] = list(fail_reasons)
            meta_obj["quality_gate_payload"] = payload
            meta_obj["export_quality_gate_payload"] = payload
        elif meta_obj is None and hasattr(result, "metadata"):
            result.metadata = {  # type: ignore[attr-defined]
                "fail_reason": primary_fail_reason,
                "degradation_status": degradation_status,
                "fail_reasons": list(fail_reasons),
                "quality_gate_payload": payload,
                "export_quality_gate_payload": payload,
            }
    except Exception as exc:
        logger.debug("build_Ausgabe_quality_gate_payload mirror uebersprungen: %s", exc)

    return payload


# ---------------------------------------------------------------------------
# build_export_metadata — ExportMetadata mit fidelity_guards Telemetrie
# ---------------------------------------------------------------------------


def build_export_metadata(result: object, **tag_kwargs):
    """Erstellt an ExportMetadata instance populated with fidelity-guard telemetry.

    Reads ``spectral_tilt_guard`` and ``hf_hallucination_guard`` from
    ``result.metadata`` (both written by UV3) and stores them under the
    ``fidelity_guards`` field so they appear in the JSON sidecar written by
    ``backend.core.export_workflow._write_metadata_sidecar``.

    Args:
        result: RestorationResult (or any object with a ``.metadata`` dict).
        **tag_kwargs: Optional id-tag overrides forwarded to ExportMetadata
                      (title, artist, album, …).

    Returns:
        Populated ExportMetadata instance (``fidelity_guards`` is None when
        both guards are absent from result metadata).
    """
    from backend.core.export_workflow import ExportMetadata

    meta = getattr(result, "metadata", None)
    if not isinstance(meta, dict):
        meta = {}

    def _safe_guard(raw: object) -> dict | None:
        """Gibt guard dict with only JSON-safe numeric / list values, or None zurück."""
        if not isinstance(raw, dict):
            return None
        out: dict = {}
        for k, v in raw.items():
            if isinstance(v, (int, float, str, bool)):
                try:
                    import math

                    out[k] = 0.0 if isinstance(v, float) and (math.isnan(v) or math.isinf(v)) else v
                except Exception:
                    logger.warning("bridge.py::_safe_guard Ersatzpfad", exc_info=True)
            elif isinstance(v, (list, tuple)):
                out[k] = [str(x) for x in v]
        return out or None

    _stg = _safe_guard(meta.get("spectral_tilt_guard"))
    _hfg = _safe_guard(meta.get("hf_hallucination_guard"))
    _guards: dict | None = None
    if _stg is not None or _hfg is not None:
        _guards = {}
        if _stg is not None:
            _guards["spectral_tilt_guard"] = _stg
        if _hfg is not None:
            _guards["hf_hallucination_guard"] = _hfg

    em = ExportMetadata(
        title=tag_kwargs.get("title") or None,
        artist=tag_kwargs.get("artist") or None,
        album=tag_kwargs.get("album") or None,
        date=tag_kwargs.get("date") or None,
        genre=tag_kwargs.get("genre") or None,
        comment=tag_kwargs.get("comment") or None,
        fidelity_guards=_guards,
    )
    return em


# ---------------------------------------------------------------------------
# Public API — explizite Export-Liste
# ---------------------------------------------------------------------------

__all__ = [
    # NaN/Inf-Guard (PFLICHT vor jedem sf.write / AudioExporter.export)
    "export_guard",
    # Export-Transparenz (§v10.700 A5)
    "get_export_transparency",
    # validate_export_quality — chroma_correlation ≥ 0.80 catastrophic check
    "validate_export_quality",
    # build_export_quality_gate_payload — export_workflow-compatible payload
    "build_export_quality_gate_payload",
    # build_export_metadata — ExportMetadata mit fidelity_guards Telemetrie
    "build_export_metadata",
]
