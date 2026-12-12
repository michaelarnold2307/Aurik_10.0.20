import importlib
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)

try:
    import scipy.signal as _sig
except ImportError:
    _sig = None

try:
    import soxr as _soxr_rs
except ImportError:
    _soxr_rs = None

# Ensure repository root is on sys.path when CLI is executed as a script.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_bridge = importlib.import_module("backend.api.bridge")
build_export_quality_gate_payload = _bridge.build_export_quality_gate_payload
export_guard = _bridge.export_guard
get_audio_exporter_class = _bridge.get_audio_exporter_class
get_aurik_denker_instance = _bridge.get_aurik_denker_instance
get_load_audio_fn = _bridge.get_load_audio_fn
normalize_frontend_audio = _bridge.normalize_frontend_audio
normalize_user_mode = _bridge.normalize_user_mode
run_pre_analysis = _bridge.run_pre_analysis

_TARGET_SR = 48_000
_VALID_MODES = {"Restoration", "Studio 2026"}


def _load_audio(path: str) -> tuple[np.ndarray, int]:
    """Lädt audio file via canonical bridge import cascade (3× Retry, §V35/Bug 11)."""
    load_audio_file = get_load_audio_fn()
    loaded: dict | None = None
    _last_exc: Exception | None = None
    _max_retries = 3
    for _attempt in range(_max_retries):  # §V35 (Bug 11): transienten WAV-Fehler 3× retry
        try:
            loaded = load_audio_file(path, target_sr=None, mono=False, do_carrier_analysis=False)
            break
        except Exception as exc:
            _last_exc = exc
            logger.debug("Ladeversuch %d/3 fehlgeschlagen: %s", _attempt + 1, exc)
            time.sleep(0.5 * (_attempt + 1))
    if loaded is None:
        raise RuntimeError(f"Audio konnte nicht geladen werden: {_last_exc}") from _last_exc
    if not isinstance(loaded, dict) or loaded.get("audio") is None or loaded.get("sr") is None:
        raise RuntimeError(str((loaded or {}).get("error") or "Unbekannter Ladefehler"))
    return normalize_frontend_audio(loaded["audio"]), int(loaded["sr"])


def _normalize_mode(mode: str) -> str:
    return normalize_user_mode(mode)  # type: ignore[no-any-return]


def _normalize_phase_strength_oracle_rollout(mode: str | None) -> str | None:
    """Normalisiert den optionalen Strength-Oracle-Rollout-Modus (off/pilot/all)."""
    if mode is None:
        return None
    raw = str(mode).strip().lower().replace("-", "_")
    aliases = {
        "0": "off",
        "false": "off",
        "disabled": "off",
        "none": "off",
        "pilot": "pilot",
        "1": "all",
        "true": "all",
        "enabled": "all",
        "full": "all",
        "all": "all",
    }
    return aliases.get(raw)


def _resample_to_48k(audio: np.ndarray, sr: int) -> np.ndarray:
    """Resample to 48 kHz with frontend-parity path (soxr HQ, fallback scipy)."""
    if sr == _TARGET_SR:
        return audio
    if _soxr_rs is not None:
        try:
            # Frontend parity: soxr HQ for deterministic quality alignment.
            out = _soxr_rs.resample(audio, sr, _TARGET_SR, quality="HQ")
            return np.asarray(out, dtype=np.float32)  # type: ignore[no-any-return]
        except Exception:
            logger.warning("aurik_cli.py::_resample_to_48k Ersatzpfad", exc_info=True)
    if _sig is not None:
        try:
            int(round(audio.shape[0] * _TARGET_SR / sr))
            out = _sig.resample_poly(audio, _TARGET_SR, sr, axis=0)
            return np.asarray(out, dtype=np.float32)  # type: ignore[no-any-return]
        except Exception as exc2:
            raise RuntimeError(
                "Interne 48-kHz-Normierung fehlgeschlagen. Ursache: Resampling konnte nicht ausgefuehrt werden. "
                "Loesung: soxr/scipy im Bundle sicherstellen oder Eingabedatei vorab auf 48 kHz konvertieren."
            ) from exc2
    raise RuntimeError(
        "Interne 48-kHz-Normierung fehlgeschlagen. Ursache: kein Resampler im Bundle. "
        "Loesung: soxr/scipy im Bundle sicherstellen oder Eingabedatei vorab auf 48 kHz konvertieren."
    )


def _as_samples_channels(audio: np.ndarray) -> np.ndarray:
    """Normalisiert Aurik-Audio auf soundfile-/Exporter-Layout ``(samples, channels)``."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[0] <= 2 and arr.shape[1] > 2:
        arr = arr.T
    return np.ascontiguousarray(arr)  # type: ignore[no-any-return]


def _resample_audio(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Resampelt für den Export wie der GUI-Pfad polyphasig."""
    if src_sr == dst_sr:
        return audio
    if _sig is not None:
        umgesetzt: np.ndarray = np.asarray(_sig.resample_poly(audio, dst_sr, src_sr, axis=0), dtype=np.float32)
        return umgesetzt
    raise RuntimeError("scipy.signal.resample_poly nicht verfügbar — Output-Resampling nicht möglich.")


def _export_audio_frontend_parity(
    result: object,
    output_path: str,
    restored_audio: np.ndarray,
    reference_audio: np.ndarray,
    logger: logging.Logger,
    bit_depth: int = 24,
    output_sr: int = _TARGET_SR,
    reference_sr: int = _TARGET_SR,
    reference_48k: np.ndarray | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Exportiert mit demselben Guard-/Gate-Vertrag wie das Frontend."""
    write_audio = export_guard(normalize_frontend_audio(restored_audio))
    reference_for_export = normalize_frontend_audio(reference_audio)

    if reference_48k is None:
        reference_48k = _resample_to_48k(reference_audio, reference_sr)
    eq_payload = build_export_quality_gate_payload(result, reference_audio=reference_48k, sr=_TARGET_SR)
    eq_passed, eq_warnings = eq_payload["passed"], eq_payload["warnings"]
    _ml_payload = eq_payload.get("musiclover", {}) if isinstance(eq_payload, dict) else {}
    _ml_stereo = _ml_payload.get("stereo_integrity", {}) if isinstance(_ml_payload, dict) else {}
    _ml_vocal = _ml_payload.get("vocal_integrity", {}) if isinstance(_ml_payload, dict) else {}
    _ml_temporal = _ml_payload.get("temporal_risk", {}) if isinstance(_ml_payload, dict) else {}
    _ml_goals = _ml_payload.get("musical_goals", {}) if isinstance(_ml_payload, dict) else {}
    _ml_decision = _ml_payload.get("decision_trace", {}) if isinstance(_ml_payload, dict) else {}
    _wcs_payload = (
        eq_payload.get("worldclass_composite_gate", {})
        if isinstance(eq_payload.get("worldclass_composite_gate", {}), dict)
        else {}
    )
    _result_metadata = getattr(result, "metadata", None)
    _hybrid_engineer_vector = (
        _result_metadata.get("hybrid_engineer_vector", {}) if isinstance(_result_metadata, dict) else {}
    )
    _hybrid_engineer_vector_json = json.dumps(
        {str(k): float(v) for k, v in _hybrid_engineer_vector.items()}
        if isinstance(_hybrid_engineer_vector, dict)
        else {},
        sort_keys=True,
        ensure_ascii=True,
    )
    _evidence_payload = (
        eq_payload.get("threshold_evidence", {}) if isinstance(eq_payload.get("threshold_evidence", {}), dict) else {}
    )
    _wcs_evidence = (
        _evidence_payload.get("worldclass_composite_gate", {})
        if isinstance(_evidence_payload.get("worldclass_composite_gate", {}), dict)
        else {}
    )
    _ml_mono_softened = False

    # §G9 (copilot-instructions.md): GUI-Resampling und Schutz vor dem Mono-Guard.
    write_sr = _TARGET_SR
    _ml_vqi = float(_ml_vocal.get("vqi", 1.0) or 1.0)
    _ml_hotspots = int(_ml_temporal.get("hotspot_count", 0) or 0)
    if output_sr < write_sr and (_ml_vqi < 0.85 or _ml_hotspots > 0):
        logger.info(
            "Ausgabe-SR-Guard: Downsampling %d->%d übersprungen (vqi=%.3f hotspots=%d)",
            write_sr,
            output_sr,
            _ml_vqi,
            _ml_hotspots,
        )
        output_sr = write_sr
    if output_sr != write_sr:
        try:
            write_audio = normalize_frontend_audio(_resample_audio(write_audio, write_sr, output_sr))
            write_sr = output_sr
            logger.info("Ausgabe-Resampling: %d Hz → %d Hz (polyphasig)", _TARGET_SR, write_sr)
        except Exception as _rs_exc:
            logger.warning("Ausgabe-Resampling fehlgeschlagen, exportiere mit %d Hz: %s", write_sr, _rs_exc)

    if reference_sr != write_sr:
        try:
            reference_for_export = _resample_audio(reference_for_export, reference_sr, write_sr)
        except Exception as _ref_exc:
            logger.warning("Ausgabe-Referenz konnte nicht resampelt werden: %s", _ref_exc)

    # Music-Lover Exportschutz: leichte Mid/Side-Softening-Korrektur bei Mono-Risikoflag.
    if (
        bool(_ml_stereo.get("mono_compatibility_warning", False))
        and isinstance(write_audio, np.ndarray)
        and write_audio.ndim == 2
        and write_audio.shape[1] >= 2
    ):
        _left = write_audio[:, 0].astype(np.float32)
        _right = write_audio[:, 1].astype(np.float32)
        _mid = 0.5 * (_left + _right)
        _side = 0.5 * (_left - _right)
        _side *= 0.92
        write_audio[:, 0] = np.clip(_mid + _side, -1.0, 1.0)
        write_audio[:, 1] = np.clip(_mid - _side, -1.0, 1.0)
        _ml_mono_softened = True
        logger.info("CLI Ausgabe-MonoGuard: leichte Stereo-Softening-Korrektur aktiv")

    if eq_warnings:
        for warning in eq_warnings:
            logger.warning("Ausgabe-Quality: %s", warning)
    if not eq_passed:
        # §0c [RELEASE_MUST]: Bei fehlgeschlagenem End-Gate MUSS das bestmögliche
        # sichere Ergebnis exportiert werden — Hardstop ohne Ausgabedatei ist
        # normativ unzulässig (Parität zum Frontend: export_workflow degradet
        # transparent statt zu blockieren).
        metadata = getattr(result, "metadata", None)
        if isinstance(metadata, dict):
            metadata["export_quality_gate_failed"] = True
            metadata["export_quality_gate_warnings"] = list(eq_warnings)
            metadata["export_degraded_by_quality_gate"] = True
            metadata["degradation_status"] = eq_payload["degradation_status"]
        if os.getenv("AURIK_EXPORT_OVERRIDE", "0") == "1":
            logger.warning(
                "Ausgabe-Quality-Gate mit AURIK_Ausgabe_OVERRIDE=1 übersprungen "
                "(Diagnose/A-B-Modus — Ergebnis NICHT für Produktion): %s",
                "; ".join(eq_warnings) if eq_warnings else "unbekannt",
            )
        else:
            logger.warning(
                "§0c: Ausgabe-Quality-Gate nicht bestanden — bestmögliches Ergebnis "
                "wird mit Status 'degraded' exportiert: %s",
                "; ".join(eq_warnings) if eq_warnings else "unbekannt",
            )

    # §GO/NO-GO (go_nogo_export_gate.py): Deterministischer Export-Verdict —
    # wird in den Metadaten festgehalten; degradiert, blockiert NIE (§0c).
    try:
        from backend.api.bridge import evaluate_export_gate as _gnge

        _gng = _gnge(result, audio=write_audio)
        _meta_gng = getattr(result, "metadata", None)
        if isinstance(_meta_gng, dict):
            _meta_gng["go_nogo_export"] = _gng.as_dict()
        if _gng.verdict != "GO":
            logger.warning("§GO/NO-GO: %s — %s", _gng.verdict, "; ".join((_gng.reasons + _gng.cautions)[:5]))
    except Exception as _gng_exc:
        logger.warning("§V6 (copilot-instructions.md) GO/NO-GO nicht verfügbar: %s", _gng_exc)

    export_metadata = {
        "quality_gate_passed": str(eq_passed),
        "quality_gate_degradation_status": str(eq_payload["degradation_status"]),
        "quality_gate_fail_reason": str(eq_payload.get("fail_reason", "")),
        "quality_gate_recovery_attempted": str(bool(eq_payload.get("recovery_attempted", False))),
        "quality_gate_best_possible_reached": str(bool(eq_payload.get("best_possible_reached", False))),
        "fallback_quality_floor_status": str(
            (eq_payload.get("fallback_quality_floor", {}) or {}).get("status", "passed")
        ),
        "quality_gate_profile": str(eq_payload.get("profile", "")),
        "quality_gate_profile_source": str(eq_payload.get("profile_source", "")),
        "quality_gate_material": str(eq_payload.get("material", "")),
        "quality_gate_preserve_signal": str(float(eq_payload.get("preserve_signal", 0.0) or 0.0)),
        "quality_gate_threshold_qe": str(
            float((eq_payload.get("thresholds", {}) or {}).get("quality_estimate", 0.0) or 0.0)
        ),
        "quality_gate_threshold_level_drop_db": str(
            float((eq_payload.get("thresholds", {}) or {}).get("level_drop_db", 0.0) or 0.0)
        ),
        "quality_gate_measured_level_drop_db": (
            str(float(eq_payload["measured_level_drop_db"]))
            if isinstance(eq_payload.get("measured_level_drop_db"), (int, float))
            else ""
        ),
        "defect_residual_audibility": eq_payload.get("defect_residual_audibility"),
        "audibility_evidence_status": str(eq_payload.get("audibility_evidence_status", "not_provided")),
        "quality_gate_thresholds_source": str(eq_payload.get("thresholds_source", "")),
        "quality_gate_worldclass_score": str(float(_wcs_payload.get("wcs", 0.0) or 0.0)),
        "quality_gate_worldclass_threshold": str(float(_wcs_payload.get("threshold", 0.0) or 0.0)),
        "quality_gate_worldclass_passed": str(bool(_wcs_payload.get("passed", False))),
        "quality_gate_worldclass_profile": str(_wcs_payload.get("profile", "") or ""),
        "quality_gate_worldclass_artifact_veto": str(bool(_wcs_payload.get("artifact_veto", False))),
        "quality_gate_hybrid_engineer_vector": _hybrid_engineer_vector_json,
        "quality_gate_evidence_worldclass_source_class": str(_wcs_evidence.get("source_class", "") or ""),
        "quality_gate_evidence_worldclass_revalidate_by": str(_wcs_evidence.get("revalidate_by", "") or ""),
        # D-K3-60: Evidenzstand des WCS-Gates — fehlende Metadaten sind
        # "nicht bewertet", keine stillen Nullwerte
        # (§G8 (copilot-instructions.md)).
        "quality_gate_evidence_worldclass_state": str(
            _wcs_payload.get("evidence_state", "not_evaluated") or "not_evaluated"
        ),
        "quality_gate_musiclover_vqi": str(float(_ml_vocal.get("vqi", 0.0) or 0.0)),
        "quality_gate_musiclover_sid": str(float(_ml_vocal.get("singer_identity_cosine", 0.0) or 0.0)),
        "quality_gate_musiclover_temporal_hotspots": str(int(_ml_temporal.get("hotspot_count", 0) or 0)),
        "quality_gate_musiclover_mono_warning": str(bool(_ml_stereo.get("mono_compatibility_warning", False))),
        "quality_gate_musiclover_remaining_goals": str(
            int((_ml_goals.get("remaining_count", 0) if isinstance(_ml_goals, dict) else 0) or 0)
        ),
        "quality_gate_musiclover_mono_softened": str(bool(_ml_mono_softened)),
        "quality_gate_musiclover_all_sota_real": str(bool(_ml_decision.get("all_sota_real", True))),
        "quality_gate_musiclover_sota_reason": str(_ml_decision.get("vocal_restoration_capability_status", "") or ""),
    }

    if eq_payload.get("fail_reasons"):
        export_metadata["quality_gate_fail_reasons"] = json.dumps(eq_payload["fail_reasons"], ensure_ascii=False)

    out_path = Path(output_path)
    if out_path.suffix == "":
        out_path = out_path.with_suffix(".wav")
        logger.info("Ausgabepfad ohne Dateiendung: %s", out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    _SUBTYPE_MAP = {16: "PCM_16", 24: "PCM_24", 32: "FLOAT"}
    _sf_subtype = _SUBTYPE_MAP.get(bit_depth, "PCM_24")

    audio_exporter_cls = get_audio_exporter_class()
    if audio_exporter_cls is not None and out_path.suffix.lower() in audio_exporter_cls.FORMATS:
        exporter = audio_exporter_cls()
        out_path = exporter.export(
            write_audio,
            write_sr,
            out_path,
            bit_depth=bit_depth,
            quality="veryhigh",
            metadata=export_metadata,
            normalize=False,
            reference_audio=reference_for_export,
        )
    else:
        tmp_path = str(out_path) + ".wav.tmp"
        try:
            # §G4/§V5 (copilot-instructions.md): Ersatzpfad mit CD-Rauschprofil + noise-geformtem
            # TPDF-Dither (D-K3-135, Audit-Tranche 2); CLI/GUI-Funktionsgleichheit über die Bridge
            if bit_depth < 32:
                from backend.api.bridge import prepare_export_audio as _prep_export

                write_audio = _prep_export(write_audio, write_sr, bit_depth=bit_depth)
            sf.write(tmp_path, write_audio, write_sr, format="WAV", subtype=_sf_subtype)
            os.replace(tmp_path, out_path)
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    logger.debug("Temporäre Exportdatei konnte nicht entfernt werden: %s", tmp_path)

    return out_path, eq_payload


def process_audio(
    input_path: str,
    output_path: str,
    verbose: bool = True,
    mode: str = "Restoration",
    phase_strength_oracle_rollout: str | None = None,
    bit_depth: int = 24,
    output_sr: int = _TARGET_SR,
    json_mode: bool = False,
    abx_mode: bool = False,
    dry_run: bool = False,
) -> object:
    """Verarbeitet eine Audiodatei über denselben Denker-/Exportpfad wie das Frontend."""
    # MIOpen-Workspace-Warnungen (ROCm-Solver-Auswahl) sind Bibliotheks-Rauschen —
    # vor dem ersten GPU-Kernel stillstellen (root-fix für vermeidbare Warnungen).
    os.environ.setdefault("MIOPEN_LOG_LEVEL", "3")
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING, format="%(levelname)s: %(message)s")
    logger = logging.getLogger("aurik_cli")

    mode = _normalize_mode(mode)
    if mode not in _VALID_MODES:
        logger.warning("Unbekannter Modus '%s' — verwende 'Restoration'.", mode)
        mode = "Restoration"

    rollout_mode = _normalize_phase_strength_oracle_rollout(phase_strength_oracle_rollout)
    if rollout_mode is None:
        rollout_mode = _normalize_phase_strength_oracle_rollout(os.getenv("AURIK_PHASE_STRENGTH_ORACLE_ROLLOUT"))
    if phase_strength_oracle_rollout is not None and rollout_mode is None:
        logger.warning(
            "Ungültiger Strength-Oracle-Rollout '%s' — verwende Pipeline-Default.",
            phase_strength_oracle_rollout,
        )

    if not os.path.exists(input_path):
        logger.error("Eingabe-Datei nicht gefunden: %s", input_path)
        sys.exit(2)

    # ── 1. Audio laden ────────────────────────────────────────────────────────
    try:
        audio_raw, sr_raw = _load_audio(input_path)
    except RuntimeError as exc:
        logger.error("Fehler beim Laden der Datei: %s", exc)
        sys.exit(3)

    file_mb = os.path.getsize(input_path) / 1024 / 1024
    if verbose:
        channels = audio_raw.shape[1] if audio_raw.ndim == 2 else 1
        logger.info("Datei: %s  (%.2f MB, %d Hz, %d Kanäle)", input_path, file_mb, sr_raw, channels)

    # ── 2. Auf 48 kHz resamplen (Aurik-kanonische SR) ─────────────────────────
    try:
        audio_48k = _resample_to_48k(audio_raw, sr_raw)
    except RuntimeError as exc:
        logger.error("Fehler bei der SR-Normierung: %s", exc)
        sys.exit(6)

    try:
        pre = run_pre_analysis(
            audio_native=audio_raw,
            sr_native=sr_raw,
            audio_48k=audio_48k,
            file_path=input_path,
            store_in_bridge_cache=True,
        )
    except Exception as exc:
        logger.error("Fehler in der Voranalyse: %s", exc)
        sys.exit(10)

    if verbose:
        # §Modell-Transparenz: ehrlicher Inventar-Status vor dem Start —
        # fehlende SOTA-Modelle dürfen nicht still in DSP-Fallbacks münden.
        try:
            from scripts.model_inventory import summary_line

            logger.info("%s", summary_line())
        except Exception as _inv_exc:
            logger.debug("Modell-Inventar nicht lesbar: %s", _inv_exc)
        logger.info("🔧 Starte AurikDenker — Modus: %s", mode)

    # ── 3. Kanonischer Einstiegspunkt: AurikDenker.denke() (Spec §2.2) ────────
    try:
        denker = get_aurik_denker_instance()
        # Quality-first policy: prefer full-quality execution over RT budget cuts.
        result = denker.denke(
            audio_48k,
            sr=_TARGET_SR,
            mode=mode,
            # §Performance-Budget (copilot-instructions.md): RT-Budget-Guard läuft
            # standardmäßig (mode-adaptiv + 30-Minuten-Absolutlimit) — sonst
            # laufen Lieder > 1,5 h und Exporte werden nie fertig (Befund: 40,5×
            # Echtzeit). Opt-out für überwachte Offline-Läufe: AURIK_NO_RT_LIMIT=1.
            no_rt_limit=os.environ.get("AURIK_NO_RT_LIMIT", "0") == "1",
            input_path=input_path,
            output_path=output_path,
            pre_analysis_result=pre,
            phase_strength_oracle_rollout=rollout_mode,
        )
    except Exception as exc:
        # §0c [RELEASE_MUST] (copilot-instructions.md): Pipeline-Crash darf nicht
        # ohne Ausgabedatei enden — bestmögliches sicheres Ergebnis ist der
        # bereinigte Original-Input, Status degraded.
        logger.error("Fehler in der Restaurierungspipeline: %s — §0c: degraded-Ausgabe des Originalsignal-Inputs", exc)
        try:
            from denker.aurik_denker import AurikErgebnis

            _clean = np.clip(
                np.nan_to_num(np.asarray(audio_48k, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0),
                -1.0,
                1.0,
            )
            result = AurikErgebnis(
                audio=_clean,
                material="unknown",
                rt_factor=0.0,
                quality_estimate=0.0,
                musical_goals={},
                goals_passed=0,
                phases_executed=[],
                warnings=[f"Restaurierungspipeline fehlgeschlagen — Original unverändert (§0c): {exc}"],
                processing_note="Export degradiert: Original unverändert (§0c)",
                degradation_status="degraded",
                fail_reason=str(exc),
            )
        except Exception as _deg_exc:
            logger.error("§0c degraded-Ersatzpfad nicht konstruierbar: %s", _deg_exc)
            sys.exit(4)

    if verbose:
        logger.info(
            "Verarbeitung beendet  ·  Material: %s  ·  Qualität: %.3f  ·  RT-Faktor: %.2f×",
            result.material,
            result.quality_estimate,
            result.rt_factor,
        )
        if result.warnings:
            for w in result.warnings:
                logger.warning("⚠ %s", w)
        if result.processing_note:
            logger.info("ℹ %s", result.processing_note)
        logger.info(
            "🎯 Musical Goals: %d/14 bestanden  ·  Phasen: %d",
            result.goals_passed,
            len(result.phases_executed),
        )
    # ── 4. Export-Quality-Gate (§8.1 + §0c RELEASE_MUST) ───────────────────────
    # §0c: Bei fehlgeschlagenem End-Gate MUSS Aurik das bestmögliche sichere Ergebnis
    # exportieren. Hardstop ohne Ausgabedatei ist normativ unzulässig.
    # Status bleibt transparent (degraded). Kein stiller Abbruch.
    restored = _as_samples_channels(result.audio)
    try:
        written, _eq_payload = _export_audio_frontend_parity(
            result,
            output_path,
            restored,
            audio_raw,
            logger,
            bit_depth=bit_depth,
            output_sr=output_sr,
            reference_sr=sr_raw,
            reference_48k=audio_48k,
        )
    except Exception as exc:
        logger.error("Fehler beim Speichern der Audiodatei: %s", exc)
        sys.exit(5)

    output_path = str(written)
    if verbose:
        if not _eq_payload["passed"]:
            logger.warning(
                "🟡 Ausgabe abgeschlossen (DEGRADED): %s — Grund: %s",
                output_path,
                " | ".join(_eq_payload["warnings"]) or _eq_payload["degradation_status"],
            )
            logger.info("💾 Gespeichert (degraded): %s", output_path)
        else:
            logger.info("💾 Gespeichert: %s", output_path)

    # ── §T5.2: ABX Blindtest-Generator ──
    if abx_mode and result is not None:
        try:
            pass

            import soundfile as _abx_sf

            # Load original and restored audio
            orig_audio, orig_sr = _abx_sf.read(str(input_path))
            restored_audio, restored_sr = _abx_sf.read(str(output_path))

            # Match lengths and sample rates
            min_len = min(len(orig_audio), len(restored_audio))
            sr_use = min(orig_sr, restored_sr)

            # Generate 3 ABX snippets (10s each, random positions)
            snippet_dur = int(10 * sr_use)
            n_snippets = 3
            abx_data = []

            rng = np.random.RandomState(hash(str(input_path)) % (2**31))

            for idx in range(n_snippets):
                max_start = max(0, min_len - snippet_dur - int(2 * sr_use))
                start = rng.randint(int(2 * sr_use), max_start) if max_start > 0 else 0
                end = start + snippet_dur

                # X is randomly A (original) or B (restored)
                x_is_a = rng.random() > 0.5

                a_path = Path(output_path).parent / f"{Path(output_path).stem}_abx{idx + 1}_A.wav"
                b_path = Path(output_path).parent / f"{Path(output_path).stem}_abx{idx + 1}_B.wav"
                x_path = Path(output_path).parent / f"{Path(output_path).stem}_abx{idx + 1}_X.wav"

                _abx_sf.write(str(a_path), orig_audio[start:end], sr_use)
                _abx_sf.write(str(b_path), restored_audio[start:end], sr_use)
                _abx_sf.write(str(x_path), orig_audio[start:end] if x_is_a else restored_audio[start:end], sr_use)

                abx_data.append(
                    {
                        "snippet": idx + 1,
                        "start_s": float(start) / sr_use,
                        "duration_s": 10.0,
                        "x_is": "A" if x_is_a else "B",
                        "files": {
                            "A": str(a_path),
                            "B": str(b_path),
                            "X": str(x_path),
                        },
                    }
                )

            # Write ABX mapping (user can check after listening)
            mapping_path = Path(output_path).parent / f"{Path(output_path).stem}_abx_mapping.json"
            with open(mapping_path, "w") as f:
                json.dump({"abx_snippets": abx_data, "note": "X=A (Original) oder X=B (Restauriert)?"}, f, indent=2)

            if verbose:
                logger.info("🔬 ABX-Blindtest: %d Snippets generiert → %s", n_snippets, mapping_path)
        except Exception as _abx_err:
            logger.warning("ABX-Generator: %s", _abx_err)

    if json_mode:
        print(
            json.dumps(
                {
                    "status": _eq_payload["degradation_status"],
                    "mode": mode,
                    "input": input_path,
                    "output": output_path,
                    "quality_gate_passed": _eq_payload["passed"],
                    "fail_reason": _eq_payload["fail_reason"],
                    "fail_reasons": _eq_payload["fail_reasons"],
                    "phases_executed": result.phases_executed,
                },
                ensure_ascii=False,
            )
        )
    return result


def print_usage():
    """Gibt die CLI-Hilfe aus."""
    print(
        "\nVerwendung: aurik_cli [--input PATH] [--output PATH] [--mode MODUS] [--bit-depth N] [--output-sr HZ] [--abx] [--dry-run] [--json] [-q] [-h]"
    )
    print("\nOptionen:")
    print("  --input, --input_audio PATH  Eingabe-Audiodatei")
    print("  --output, --output_audio PATH Ausgabe-Audiodatei")
    print("  --mode MODUS                 Restaurierungsmodus: 'Restoration' (Standard) oder 'Studio 2026'")
    print("  --bit-depth N                Bit-Tiefe: 16, 24 (Standard) oder 32 (float)")
    print("  --output-sr HZ               Ausgabe-Sample-Rate: 44100 oder 48000 (Standard)")
    print("  --dry-run                    Nur Pre-Analyse + Phasen-Plan, keine DSP-Verarbeitung")
    print("  --json                       Maschinenlesbare JSON-Ausgabe")
    print("  --abx                        A/B/X-Blindtest-Dateien nach Export generieren")
    print("  --progress                   Zeige Fortschrittsbalken während der Verarbeitung")
    print("  -q, --quiet                  Keine Fortschritts-Ausgaben")
    print("  -h, --help                   Diese Hilfe anzeigen")
    print()


def main():
    """Parst CLI-Argumente und startet die Aurik-Verarbeitung."""
    args = sys.argv[1:]
    verbose = True
    if "-q" in args or "--quiet" in args:
        verbose = False
        args = [a for a in args if a not in ["-q", "--quiet"]]

    if "-h" in args or "--help" in args:
        print_usage()
        sys.exit(0)

    input_file = None
    output_file = None
    mode = "Restoration"
    phase_strength_oracle_rollout: str | None = None
    bit_depth = 24
    output_sr = _TARGET_SR
    dry_run = False
    json_mode = False
    abx_mode = False
    skip_next = False
    for i, arg in enumerate(args):
        if skip_next:
            skip_next = False
            continue
        if arg in ("--input_audio", "--input"):
            if i + 1 < len(args):
                input_file = args[i + 1]
                skip_next = True
        elif "=" in arg and arg.split("=", 1)[0] in ("--input_audio", "--input"):
            input_file = arg.split("=", 1)[1]
        elif arg in ("--output_audio", "--output"):
            if i + 1 < len(args):
                output_file = args[i + 1]
                skip_next = True
        elif "=" in arg and arg.split("=", 1)[0] in ("--output_audio", "--output"):
            output_file = arg.split("=", 1)[1]
        elif arg in ("--dry-run", "--json", "--abx"):
            if arg == "--dry-run":
                dry_run = True
            elif arg == "--json":
                json_mode = True
            elif arg == "--abx":
                abx_mode = True
            elif arg == "--progress" or arg == "--resume":
                pass
        elif arg == "--album":
            if i + 1 < len(args):
                args[i + 1]
                skip_next = True
        elif arg == "--mode":
            if i + 1 < len(args):
                mode = args[i + 1]
                skip_next = True
        elif "=" in arg and arg.split("=", 1)[0] == "--mode":
            mode = arg.split("=", 1)[1]
        elif arg == "--bit-depth":
            if i + 1 < len(args):
                try:
                    _bd = int(args[i + 1])
                    if _bd in (16, 24, 32):
                        bit_depth = _bd
                    else:
                        print(f"❌ Ungültige Bit-Tiefe '{args[i + 1]}' — erlaubt: 16, 24, 32")
                        sys.exit(1)
                except ValueError:
                    print(f"❌ Ungültige Bit-Tiefe '{args[i + 1]}' — erlaubt: 16, 24, 32")
                    sys.exit(1)
                skip_next = True
        elif "=" in arg and arg.split("=", 1)[0] == "--bit-depth":
            _bd_str = arg.split("=", 1)[1]
            try:
                _bd = int(_bd_str)
                if _bd in (16, 24, 32):
                    bit_depth = _bd
                else:
                    print(f"❌ Ungültige Bit-Tiefe '{_bd_str}' — erlaubt: 16, 24, 32")
                    sys.exit(1)
            except ValueError:
                print(f"❌ Ungültige Bit-Tiefe '{_bd_str}' — erlaubt: 16, 24, 32")
                sys.exit(1)
        elif arg == "--output-sr":
            if i + 1 < len(args):
                try:
                    _sr = int(args[i + 1])
                    if _sr in (44_100, 48_000):
                        output_sr = _sr
                    else:
                        print(f"❌ Ungültige Sample-Rate '{args[i + 1]}' — erlaubt: 44100, 48000")
                        sys.exit(1)
                except ValueError:
                    print(f"❌ Ungültige Sample-Rate '{args[i + 1]}' — erlaubt: 44100, 48000")
                    sys.exit(1)
                skip_next = True
        elif "=" in arg and arg.split("=", 1)[0] == "--output-sr":
            _sr_str = arg.split("=", 1)[1]
            try:
                _sr = int(_sr_str)
                if _sr in (44_100, 48_000):
                    output_sr = _sr
                else:
                    print(f"❌ Ungültige Sample-Rate '{_sr_str}' — erlaubt: 44100, 48000")
                    sys.exit(1)
            except ValueError:
                print(f"❌ Ungültige Sample-Rate '{_sr_str}' — erlaubt: 44100, 48000")
                sys.exit(1)
    # Positional Fallback: nur Nicht-Flag-Argumente verwenden
    positional = [a for a in args if not a.startswith("-")]
    if input_file is None and len(positional) >= 1:
        input_file = positional[0]
    if output_file is None and len(positional) >= 2:
        output_file = positional[1]

    if not input_file or not output_file:
        print("❌ Fehler: Zu wenig oder ungültige Argumente\n")
        print_usage()
        sys.exit(1)

    # ── §QW2: Dry-Run Modus ──
    if dry_run:
        if not json_mode:
            print("🔍 DRY-RUN: Pre-Analyse + Phasen-Plan ohne DSP-Verarbeitung")
        # Nur Pre-Analyse durchführen
        try:
            from backend.api.bridge import get_defect_scanner

            audio_dry, sr_dry = sf.read(str(input_file))
            ScannerClass = get_defect_scanner()
            scanner = ScannerClass()
            analysis = scanner.scan(audio_dry, sr_dry)
            n_defects = sum(
                1
                for d in (analysis.scores.values() if isinstance(analysis.scores, dict) else [])
                if getattr(d, "severity", 0) > 0.5
            )
            duration_s = len(audio_dry) / sr_dry
            if json_mode:
                print(
                    json.dumps(
                        {
                            "status": "dry_run_complete",
                            "mode": mode,
                            "input": str(input_file),
                            "output": str(output_file),
                            "detected_material": getattr(analysis, "material_type", "unknown"),
                            "defect_count": n_defects,
                            "duration_s": duration_s,
                        },
                        indent=2,
                        default=str,
                    )
                )
            else:
                print(f"✅ Dry-Run abgeschlossen: {duration_s:.1f}s Audio, {n_defects} Defekte erkannt")
        except Exception as e:
            if json_mode:
                print(json.dumps({"status": "dry_run_failed", "error": str(e)}))
            else:
                print(f"❌ Dry-Run fehlgeschlagen: {e}")
            sys.exit(4)
        return

    # ── §QW2: JSON Mode ──
    if input_file and not os.path.exists(input_file):
        print(f'❌ Die Datei "{input_file}" wurde nicht gefunden.')
        print("   Bitte überprüfe den Pfad und versuche es erneut.")
        sys.exit(2)

    process_audio(
        input_file,
        output_file,
        verbose=verbose,
        mode=mode,
        phase_strength_oracle_rollout=phase_strength_oracle_rollout,
        bit_depth=bit_depth,
        output_sr=output_sr,
        json_mode=json_mode,
        abx_mode=abx_mode,
        dry_run=dry_run,
    )


# ── §v10 V6: Checkpoint & Resume ──
def save_pipeline_checkpoint(audio, phase_id, output_path, metadata=None):
    """Speichert Checkpoint nach jeder 5. Phase."""
    import pickle

    ckpt_dir = Path(output_path).parent / ".aurik_checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    ckpt_path = ckpt_dir / f"{Path(output_path).stem}_{phase_id}.ckpt"
    try:
        data = {"audio": audio, "phase": phase_id, "metadata": metadata or {}}
        with open(ckpt_path, "wb") as f:
            pickle.dump(data, f, protocol=5)
        logger.debug("Checkpoint: %s", ckpt_path)
    except Exception as e:
        logger.debug("Checkpoint fehlgeschlagen: %s", e)


def load_latest_checkpoint(output_path):
    """Lädt den neuesten Checkpoint für Resume."""
    import glob
    import os
    import pickle

    ckpt_dir = Path(output_path).parent / ".aurik_checkpoints"
    if not ckpt_dir.exists():
        return None
    files = sorted(glob.glob(str(ckpt_dir / "*.ckpt")), key=os.path.getmtime, reverse=True)
    for f in files:
        try:
            with open(f, "rb") as fh:
                return pickle.load(fh)
        except Exception:
            logger.debug("Stiller Ersatzpfad dokumentiert (Bug 9/V74)", exc_info=True)
            continue
    return None


if __name__ == "__main__":
    main()
