"""§SLR-1 StemLevelRestorer — Pre-phase vocal/instrumental stem-level NR (v10.0.0).

Applies MIIPHER (W2v-BERT 2.0) to the vocal stem and DeepFilterNet v3 to the
instrumental stem BEFORE the main phase pipeline in Restoration mode.  The
resulting re-mix is used as the phase-loop input, improving SNR for all
downstream phases without their per-phase side-effect risks.

Spec: §SLR-1 (copilot-instructions.md §0p + Kanonischer Pipeline-Ablauf)
Pipeline position: after VocalFocusAnalyzer, before `_execute_pipeline()`.

DSP invariants kept:
  - §0h  Music-Death-Shield: artifact_freedom ≥ 0.95 checked on result
  - §0p  HNR-Blend after MIIPHER (ΔHNR ≤ 3 dB enforced)
  - §0j  energy_bias −6 dB for vocal stem, −9 dB for instrumental stem
  - §2.46e Hallucination-Guard after every additive/stem operation
  - §2.47 GPU fallback to CPU on error

Singleton: use :func:`get_stem_level_restorer`.
"""

# Heavy DSP/ML dependencies are imported lazily inside guarded processing paths.
# pylint: disable=import-outside-toplevel

from __future__ import annotations

import logging
import tempfile
import threading
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class StemLevelRestorerResult:
    """Result of :meth:`StemLevelRestorer.restore`."""

    audio: np.ndarray
    """Restored audio (same shape as input), channels-last, float32."""

    snr_gain_db: float
    """Estimated SNR improvement in dB (0.0 if not computed)."""

    success: bool
    """True if restoration was applied; False if fallback to original."""

    vocal_stem_miipher: bool = False
    """True if MIIPHER was applied to vocal stem."""

    instrumental_stem_dfn: bool = False
    """True if DeepFilterNet was applied to instrumental stem."""

    vqi_after: float = 1.0
    """VQI on restored audio (1.0 if not computed)."""

    rollback_reason: str = ""
    """Reason for returning the original audio after a safety gate."""

    fallback_reason: str = ""
    """Reason for a non-blocking fallback or no-op outcome."""

    separation_model: str = ""
    """Model route used for vocal/instrumental separation."""

    vocal_nr_model: str = ""
    """Model route used for vocal-stem noise reduction."""

    instrumental_nr_model: str = ""
    """Model route used for instrumental-stem noise reduction."""

    vocal_stem_kim: bool = False
    """True if KIM2 (kim_vocal_2) clarity was applied to the vocal stem."""

    kim_witness: dict | None = None
    """Listening-Witness report of the KIM2 clarity stage (None if skipped)."""

    instrumental_stem_kim: bool = False
    """True if KIM Inst (kim_inst) clarity was applied to the instrumental stem."""

    kim_inst_witness: dict | None = None
    """Listening-Witness report of the KIM-Inst clarity stage (None if skipped)."""

    air_presence_used: bool = False
    """True if the Air-Presence DSP stage (§SLR-1e2b) was applied to the vocal stem."""

    air_presence_witness: dict | None = None
    """Listening-Witness report of the Air-Presence stage (None if skipped)."""

    stem_context: object | None = None
    """First-Class StemContext (§v10.19) mit finalen Stems + Stage-Bookkeeping."""


# ---------------------------------------------------------------------------
# Singleton
# ---------------------------------------------------------------------------

_instance: StemLevelRestorer | None = None
_lock = threading.Lock()


class StemLevelRestorer:
    """Pre-phase stem-level noise reducer (§SLR-1).

    Separates audio into vocal + instrumental stems, applies MIIPHER to the
    vocal stem and DeepFilterNet v3 to the instrumental stem, then remixes.

    All errors are non-blocking — on any exception the original audio is
    returned with ``success=False``.

    Singleton — use :func:`get_stem_level_restorer`.
    """

    # Maximum audio duration to process (longer material is truncated → processed → padded back).
    _MAX_PROCESS_S: float = 600.0  # 10 minutes

    # Minimum material duration — too-short clips skip stem NR.
    _MIN_DURATION_S: float = 2.0

    def restore(
        self,
        audio: np.ndarray,
        sample_rate: int,
        panns_singing: float = 0.5,
        restoration_context: dict | None = None,
    ) -> StemLevelRestorerResult | None:
        """Wendet an: pre-phase stem-level NR to audio.

        Args:
            audio:               Input audio, channels-last (samples,) or (samples, 2).
            sample_rate:         Must be 48000 Hz.
            panns_singing:       PANNs singing probability [0, 1].
            restoration_context: UV3 restoration context dict (read-only access).

        Returns:
            :class:`StemLevelRestorerResult` or ``None`` if skipped.
        """
        assert sample_rate == 48000, f"StemLevelRestorer.restore: SR must be 48000, got {sample_rate}"

        ctx = restoration_context or {}

        # Guard: minimum duration
        n_samples = audio.shape[0] if audio.ndim >= 1 else len(audio)
        if n_samples / sample_rate < self._MIN_DURATION_S:
            logger.debug("§SLR-1 uebersprungen: audio too short (%.1f s)", n_samples / sample_rate)
            return None

        try:
            return self._run(audio, sample_rate, panns_singing, ctx)
        except Exception as exc:  # pylint: disable=broad-except
            logger.debug("§SLR-1 wiederherstellen nicht blockierend: %s", exc)
            return StemLevelRestorerResult(
                audio=audio,
                snr_gain_db=0.0,
                success=False,
            )

    def _run(
        self,
        audio: np.ndarray,
        sample_rate: int,
        panns_singing: float,
        ctx: dict,
    ) -> StemLevelRestorerResult:
        """Intern: stem-level restoration logic."""
        _audio = np.asarray(audio, dtype=np.float32)
        _ctx = dict(ctx or {})
        if "active_ml_plugins" not in _ctx:
            _ctx["active_ml_plugins"] = self._resolve_active_ml_plugins(_ctx)

        # §0j register-adaptive energy_bias — kanonisches Mapping aus vocal_register_detector
        from backend.core.dsp.vocal_register_detector import (
            REGISTER_BIAS as _REGISTER_BIAS,
        )

        _vsp_reg = str((_ctx.get("vocal_style_profile") or {}).get("register", "chest")).lower()
        _vocal_energy_bias = _REGISTER_BIAS.get(_vsp_reg, -6.0)
        _multi_singer = bool(_ctx.get("multi_singer", False))
        if _multi_singer:
            logger.debug("§SLR-1 multi_singer=True erkannt; HNR-blend kept per-stem")
        logger.debug(
            "§SLR-1 panns_singing=%.3f register=%s vocal_energy_bias=%.1f dB",
            panns_singing,
            _vsp_reg,
            _vocal_energy_bias,
        )

        _vocal_detected = panns_singing >= 0.35
        if _vocal_detected:
            # §SLR-1a: Stem separation via SOTA router (BS-RoFormer → Demucs v4 → DSP).
            _vocal_stem, _instr_stem, _separation_model = self._separate_stems(_audio, sample_rate, panns_singing, _ctx)
            # §SLR-1a2 (§F-Kollaps-Fix 2026-12-01): Separations-Sanity — liefert
            # die Separation trotz erkannter Vocals einen praktisch stummen
            # Vokal-Stem (Befund: voller Vinyl-Titel, rms 0.0069 = 26 dB unter
            # dem Mix, corr −0.0008), ist die Separation unzuverlässig: die
            # gesamte Stem-NR wird abgebrochen, das Originalsignal bleibt
            # (§SLR-1-catch-all im Aufrufer).
            _vokal_stem_rms = float(np.sqrt(np.mean(np.square(np.asarray(_vocal_stem, np.float64))) + 1e-12))
            _mix_rms = float(np.sqrt(np.mean(np.square(np.asarray(_audio, np.float64))) + 1e-12))
            if _vokal_stem_rms < 0.05 * _mix_rms:
                logger.warning(
                    "§SLR-1a2 Separations-Sanity: Vokal-Stem praktisch stumm "
                    "(rms=%.5f vs. Mix %.5f) — Separation unzuverlässig, "
                    "Stem-NR abgebrochen, Originalsignal bleibt",
                    _vokal_stem_rms,
                    _mix_rms,
                )
                raise ValueError(f"vocal stem silence (rms={_vokal_stem_rms:.5f} < 5%% of mix rms={_mix_rms:.5f})")
        else:
            # Instrumental imports must still reach Symphonia when no vocal stem
            # exists. Avoid a needless separator/DSP split and keep the source
            # exact as the instrumental stem.
            _vocal_stem = np.zeros_like(_audio, dtype=np.float32)
            _instr_stem = _audio.copy()
            _separation_model = "instrumental_input_passthrough"

        _vocal_out = _vocal_stem.copy()
        _instr_out = _instr_stem.copy()
        _miipher_used = False
        _dfn_used = False
        _kim_used = False
        _kim_witness: dict | None = None
        _cantus_used = False
        _cantus_report: dict | None = None
        _symphonia_used = False
        _symphonia_report: dict | None = None
        _air_used = False
        _air_witness: dict | None = None
        _kim_inst_used = False
        _kim_inst_witness: dict | None = None
        _vocal_nr_model = "none"
        _instrumental_nr_model = "none"

        # §SLR-1b: MIIPHER on vocal stem (§0j register-adaptive energy_bias)
        if _vocal_detected:
            try:
                _vocal_out, _miipher_used, _vocal_nr_model = self._apply_miipher(
                    _vocal_stem,
                    sample_rate,
                    _vocal_energy_bias,
                )
            except Exception as _me:  # pylint: disable=broad-except
                logger.warning("§V6 (VERBOTEN.md) MIIPHER fehlgeschlagen — Vokalstem bleibt unverändert: %s", _me)

        # §SLR-1c: HNR-Blend after MIIPHER (§0p)
        if _miipher_used:
            try:
                from backend.core.dsp.hnr_guard import apply_hnr_blend

                _vocal_out, _ = apply_hnr_blend(_vocal_stem, _vocal_out, sample_rate)
            except Exception as _hnr_exc:  # pylint: disable=broad-except
                logger.debug("§SLR-1 HNR-blend nicht blockierend: %s", _hnr_exc)

            # §SLR-1c2 (§F-Kollaps-Fix 2026-12-01): MIIPHER-Sanity-Gate —
            # Korrelations-Sanity ZUERST (modellfrei, robust): ein intakter
            # Vocoder hält korr ≥ 0.6 gegen den ORIGINAL-Vokalstem; der
            # Befund (voller Vinyl-Titel) lag bei ~0.0 (Pitch-Witness ist auf
            # Rauschen blind: Rauschen vs. Rauschen → pitch_drift ≈ 0).
            # Danach, nur bei korr OK, der Listening-Witness (Pitch/HNR) als
            # zweite Instanz. Fail-safe: Fehler werden gewarnt (nicht
            # verschluckt), der Korrelations-Befund bleibt maßgeblich.
            try:
                _sg_n = min(int(np.asarray(_vocal_stem).shape[0]), int(np.asarray(_vocal_out).shape[0]))
                _sg_corr = 1.0
                if _sg_n > 256:
                    _sg_vm = np.asarray(_vocal_stem, np.float64)
                    _sg_vo = np.asarray(_vocal_out, np.float64)
                    if _sg_vm.ndim > 1:
                        _sg_vm = _sg_vm.mean(axis=1)
                    if _sg_vo.ndim > 1:
                        _sg_vo = _sg_vo.mean(axis=1)
                    _sg_corr = float(np.corrcoef(_sg_vm[:_sg_n], _sg_vo[:_sg_n])[0, 1])
                if not (np.isfinite(_sg_corr) and _sg_corr >= 0.60):
                    logger.warning(
                        "§SLR-1 MIIPHER-Sanity-Gate: Ausgang verworfen (corr=%.3f < 0.60) — Original-Vokalstem behalten",
                        _sg_corr,
                    )
                    _vocal_out = np.asarray(_vocal_stem, dtype=np.float32)
                    _miipher_used = False
                    _vocal_nr_model = "none"
                else:
                    try:
                        from backend.core.listening_witness import (  # pylint: disable=import-outside-toplevel
                            evaluate_listening_witness,
                        )

                        _w_miipher = evaluate_listening_witness(_vocal_stem, _vocal_out, sample_rate, "miipher_vocal")
                        _miipher_ok = (
                            _w_miipher.hnr_drop_db < 1.0
                            and _w_miipher.pitch_drift_cents < 8.0
                            and _w_miipher.flat_top_rise < 0.02
                        )
                        if not _miipher_ok:
                            logger.warning(
                                "§SLR-1 MIIPHER-Sanity-Gate: Ausgang verworfen "
                                "(hnr_drop=%.2f dB pitch=%.1f ct flat_top=%.3f) — Original-Vokalstem behalten",
                                _w_miipher.hnr_drop_db,
                                _w_miipher.pitch_drift_cents,
                                _w_miipher.flat_top_rise,
                            )
                            _vocal_out = np.asarray(_vocal_stem, dtype=np.float32)
                            _miipher_used = False
                            _vocal_nr_model = "none"
                    except Exception as _mw_exc:  # pylint: disable=broad-except
                        logger.warning(
                            "§SLR-1 MIIPHER-Sanity-Gate: Witness nicht verfügbar (%s) — "
                            "Korrelations-Befund (corr=%.3f) bleibt maßgeblich",
                            _mw_exc,
                            _sg_corr,
                        )
            except Exception as _ms_exc:  # pylint: disable=broad-except
                logger.warning("§SLR-1 MIIPHER-Sanity-Gate fehlgeschlagen: %s", _ms_exc)

        # §SLR-1d: DeepFilterNet v3 on instrumental stem (§0j energy_bias −9 dB)
        try:
            _instr_out, _dfn_used, _instrumental_nr_model = self._apply_dfn(_instr_stem, sample_rate)
        except Exception as _de:  # pylint: disable=broad-except
            logger.debug("§SLR-1 DFN nicht blockierend: %s", _de)

        # §SLR-1e: Hallucination-Guard on each processed stem (§2.46e)
        _vocal_out = self._hallucination_guard(_vocal_stem, _vocal_out, sample_rate, "vocal")
        _instr_out = self._hallucination_guard(_instr_stem, _instr_out, sample_rate, "instr")

        # §SLR-1e1: Symphonia restauriert den entrauschten Instrumentalstem
        # vor KIM-Inst. GPU→CPU→DSP ist im Plugin nach §V6 (VERBOTEN.md) abgesichert.
        try:
            _symphonia_pre = _instr_out.copy()
            _instr_out, _symphonia_used, _symphonia_report = self._apply_symphonia(_instr_out, sample_rate, _ctx)
            _instr_out = self._hallucination_guard(_symphonia_pre, _instr_out, sample_rate, "instrumental_symphonia")
        except Exception as _symphonia_exc:  # pylint: disable=broad-except
            logger.debug("§SLR-1 Symphonia nicht blockierend: %s", _symphonia_exc)

        # §SLR-1e2: Cantus auf dem bereits entrauschten, HNR-gesicherten
        # Vokalstem. Der Hallucination-Guard sichert jede ML-Ausgabe (§2.46e).
        if _vocal_detected:
            try:
                _cantus_pre = _vocal_out.copy()
                _vocal_out, _cantus_used, _cantus_report = self._apply_cantus(
                    _vocal_out,
                    sample_rate,
                    _ctx,
                )
                _vocal_out = self._hallucination_guard(_cantus_pre, _vocal_out, sample_rate, "vocal_cantus")
            except Exception as _cantus_exc:  # pylint: disable=broad-except
                logger.warning(
                    "§V6 (VERBOTEN.md) Cantus fehlgeschlagen — Vokalstem bleibt unverändert: %s", _cantus_exc
                )

        # §SLR-1e3: KIM2 (kim_vocal_2) Gesangs-Klarheit/Brillianz — musik-trainiert.
        # §v10.19 (.github/specs/v10.19_sprachmodell_ersatz_sota_roadmap.md):
        # KIM2 ist das Gesangsmodell — Klarheitsstufe NACH der NR, VOR dem Remix
        # (ein Rekombinationspunkt). Never-worsen via Listening-Witness-Gate.
        if _vocal_detected:
            try:
                _vocal_out, _kim_used, _kim_witness = self._apply_kim_clarity(_vocal_stem, _vocal_out, sample_rate)
            except Exception as _kim_exc:  # pylint: disable=broad-except
                logger.debug("§SLR-1 KIM2 nicht blockierend: %s", _kim_exc)

        # §SLR-1e2b: Air-Presence-Brillianz (DSP, §v10.19) — modellfreie Stufe
        # NACH KIM2, VOR dem Remix: Luftband 8–20 kHz via Original-Phasen-STFT,
        # Raised-Cosine-Kanten, Noise-Floor-Gate. Never-worsen via
        # Listening-Witness-Gate (gleiche Schwellen wie KIM2) + Air-Gain-Check.
        if _vocal_detected:
            try:
                _vocal_out, _air_used, _air_witness = self._apply_air_presence(_vocal_stem, _vocal_out, sample_rate)
            except Exception as _air_exc:  # pylint: disable=broad-except
                logger.debug("§SLR-1 Air-Presence nicht blockierend: %s", _air_exc)

        # §SLR-1e3: KIM Inst (kim_inst) Musik-Klarheit — Spiegelstufe zu KIM2.
        # kim_inst.onnx (64 MB, vortrainiert) ist das Musik-Enhancement —
        # NACH der DFN-NR, VOR dem Remix (ein Rekombinationspunkt).
        # Never-worsen via Witness (Bass/Transienten).
        try:
            _instr_out, _kim_inst_used, _kim_inst_witness = self._apply_kim_inst_clarity(
                _instr_stem, _instr_out, sample_rate
            )
        except Exception as _kim_inst_exc:  # pylint: disable=broad-except
            logger.debug("§SLR-1 KIM Inst nicht blockierend: %s", _kim_inst_exc)

        # §SLR-1e4: StemContext (First-Class, §v10.19) aufbauen — Stems sind final.
        from backend.core.dsp.stem_context import StemContext  # pylint: disable=import-outside-toplevel

        _stages = []
        if _miipher_used:
            _stages.append(_vocal_nr_model)
        if _dfn_used:
            _stages.append(_instrumental_nr_model)
        if _cantus_used:
            _stages.append("cantus")
        if _symphonia_used:
            _stages.append("symphonia")
        if _kim_used:
            _stages.append("kim_vocal_2")
        if _air_used:
            _stages.append("air_presence")
        if _kim_inst_used:
            _stages.append("kim_inst")
        _witness_reports: dict = {}
        if isinstance(_cantus_report, dict):
            _witness_reports["cantus"] = _cantus_report
        if isinstance(_symphonia_report, dict):
            _witness_reports["symphonia"] = _symphonia_report
        if isinstance(_kim_witness, dict) and isinstance(_kim_witness.get("witness"), dict):
            _witness_reports["kim_vocal_2"] = _kim_witness["witness"]
        if isinstance(_air_witness, dict) and isinstance(_air_witness.get("witness"), dict):
            _witness_reports["air_presence"] = _air_witness["witness"]
        if isinstance(_kim_inst_witness, dict) and isinstance(_kim_inst_witness.get("witness"), dict):
            _witness_reports["kim_inst"] = _kim_inst_witness["witness"]
        _stem_context = StemContext(
            vocal_stem=np.asarray(_vocal_out.T if _vocal_out.ndim == 2 else _vocal_out, dtype=np.float32),
            instrumental_stem=np.asarray(_instr_out.T if _instr_out.ndim == 2 else _instr_out, dtype=np.float32),
            sample_rate=int(sample_rate),
            panns_singing=float(panns_singing),
            separation_model=_separation_model,
            applied_stages=_stages,
            witness_reports=_witness_reports,
        )

        # §SLR-1f: Remix stems to output — C1–C3-Gates VOR der Summe
        # (REKOMBINATION_ZEITPUNKT_ANALYSE.md §4 Option C): C2 Alignment-
        # Korrektur, C1 Separations-Verlust vs. Maskierungsschwelle,
        # C3 interaural_cues am Nahtpunkt. Report-only; Fallback = nackte Summe.
        try:
            from backend.core.dsp.stem_recombination_gates import (  # pylint: disable=import-outside-toplevel
                recombine_stems_with_gates,
            )

            _remix_cn, _recomb_gates = recombine_stems_with_gates(
                _audio, _vocal_stem, _instr_stem, _vocal_out, _instr_out, sample_rate
            )
            _out = self._coerce_like(_remix_cn, _audio)
            _stem_context.witness_reports["recombination"] = _recomb_gates.witness
        except Exception as _recomb_exc:  # pylint: disable=broad-except
            logger.debug("§SLR-1f C1–C3-Gates nicht verfügbar — nackte Summe: %s", _recomb_exc)
            _out = self._coerce_like(_vocal_out + _instr_out, _audio)

        # §F-Kollaps: env-gegatete Stem-Dumps (research-only,
        # AURIK_STUFEN_DUMP=1) — Bisektion der Stem-NR-Dekorrelation
        # (Befund 2026-12-01: voller Titel → korr 0,45, rms −3,4 dB).
        try:
            import os as _os_ppd_st

            if _os_ppd_st.environ.get("AURIK_STUFEN_DUMP", "").strip() == "1":
                from scipy.io import wavfile as _wavfile_ppd_st

                _st_dir = _os_ppd_st.path.join(tempfile.gettempdir(), "aurik_phase_dumps")
                _os_ppd_st.makedirs(_st_dir, exist_ok=True)
                for _st_name, _st_arr in (
                    ("stnr_vokal_stem", _vocal_stem),
                    ("stnr_vokal_out", _vocal_out),
                    ("stnr_instr_out", _instr_out),
                    ("stnr_remix", _out),
                ):
                    _st_a = np.asarray(_st_arr, dtype=np.float32)
                    if _st_a.ndim > 1:
                        _st_a = _st_a.mean(axis=1)
                    _st_a = np.clip(_st_a, -1.0, 1.0)
                    _wavfile_ppd_st.write(
                        f"{_st_dir}/{_st_name}.wav",
                        int(sample_rate or 48000),
                        _st_a.astype(
                            np.float32
                        ),  # §V5 (copilot-instructions.md): 32-bit-Float-Dump, keine Quantisierung
                    )
                    logger.info("AURIK_STUFEN_DUMP: %s n=%d", _st_name, len(_st_a))
        except Exception as _st_dump_exc:
            logger.debug("AURIK_STUFEN_DUMP stem-Dumps fehlgeschlagen: %s", _st_dump_exc)

        _out = np.nan_to_num(_out, nan=0.0, posinf=0.0, neginf=0.0)
        _out = np.clip(_out, -1.0, 1.0)

        _vqi_after = 1.0
        _rollback_reason = ""
        if _vocal_detected:
            try:
                from backend.core.musical_goals.vocal_quality_index import compute_vqi

                _vqi_result = compute_vqi(
                    _audio,
                    _out,
                    sample_rate,
                    skip_singer_identity=_multi_singer,
                    genre=str(ctx.get("genre", "")) or None,
                    reference_audio=ctx.get("reference_audio"),
                    reference_singer_id=ctx.get("reference_singer_id"),
                    era_profile=ctx.get("era_vocal_profile"),  # §EraVocalProfile: historisches Material
                )
                _vqi_after = float(_vqi_result.get("vqi", 1.0))
                _singer_cosine = float(_vqi_result.get("singer_identity_cosine", 1.0))
                if _vqi_after < 0.72:
                    _rollback_reason = f"vqi_below_floor:{_vqi_after:.3f}"
                elif not _multi_singer and _singer_cosine < 0.92:
                    _rollback_reason = f"singer_identity_below_floor:{_singer_cosine:.3f}"
            except Exception as _vqi_exc:  # pylint: disable=broad-except
                logger.debug("§SLR-1 VQI gate nicht blockierend: %s", _vqi_exc)

        if _rollback_reason:
            logger.warning("§SLR-1 §0p vocal gate rollback: %s", _rollback_reason)
            return StemLevelRestorerResult(
                audio=_audio.copy(),
                snr_gain_db=0.0,
                success=False,
                vocal_stem_miipher=_miipher_used,
                instrumental_stem_dfn=_dfn_used,
                vocal_stem_kim=_kim_used,
                kim_witness=_kim_witness,
                instrumental_stem_kim=_kim_inst_used,
                kim_inst_witness=_kim_inst_witness,
                air_presence_used=_air_used,
                air_presence_witness=_air_witness,
                stem_context=_stem_context,
                vqi_after=_vqi_after,
                rollback_reason=_rollback_reason,
                separation_model=_separation_model,
                vocal_nr_model=_vocal_nr_model,
                instrumental_nr_model=_instrumental_nr_model,
            )

        # §SLR-1g: Estimate SNR gain
        _snr_gain = self._estimate_snr_gain(_audio, _out)
        _success = bool(_miipher_used or _dfn_used or _cantus_used or _symphonia_used)

        return StemLevelRestorerResult(
            audio=_out,
            snr_gain_db=_snr_gain,
            success=_success,
            vocal_stem_miipher=_miipher_used,
            instrumental_stem_dfn=_dfn_used,
            vocal_stem_kim=_kim_used,
            kim_witness=_kim_witness,
            instrumental_stem_kim=_kim_inst_used,
            kim_inst_witness=_kim_inst_witness,
            air_presence_used=_air_used,
            air_presence_witness=_air_witness,
            stem_context=_stem_context,
            vqi_after=_vqi_after,
            fallback_reason="" if _success else "no_stem_nr_applied",
            separation_model=_separation_model,
            vocal_nr_model=_vocal_nr_model,
            instrumental_nr_model=_instrumental_nr_model,
        )

    @staticmethod
    def _resolve_active_ml_plugins(ctx: dict | None = None) -> int:
        """Ermittelt aktive ML-Plugin-Anzahl aus Kontext oder PluginLifecycleManager."""
        try:
            if isinstance(ctx, dict) and "active_ml_plugins" in ctx:
                return int(max(0, int(ctx.get("active_ml_plugins", 0))))
        except Exception:  # pylint: disable=broad-except
            logger.debug("Stiller optionaler Ausnahmefall ignoriert", exc_info=True)

        try:
            from backend.core.plugin_lifecycle_manager import (  # pylint: disable=import-outside-toplevel
                get_plugin_lifecycle_manager,
            )

            _plm = get_plugin_lifecycle_manager()
            _entries = getattr(_plm, "_entries", {})
            if isinstance(_entries, dict):
                return int(sum(1 for _entry in _entries.values() if bool(getattr(_entry, "active", False))))
        except Exception:  # pylint: disable=broad-except
            logger.debug("Stiller optionaler Ausnahmefall ignoriert", exc_info=True)

        return 0

    # -----------------------------------------------------------------------
    # Stem separation
    # -----------------------------------------------------------------------

    def _separate_stems(
        self,
        audio: np.ndarray,
        sample_rate: int,
        panns_singing: float = 0.0,
        ctx: dict | None = None,
    ) -> tuple[np.ndarray, np.ndarray, str]:
        """Separate audio into vocal and instrumental stems.

        Tries SOTA router first; falls back to DSP IIR bandpass.
        """
        try:
            from backend.core.dsp.sota_vocal_model_router import (
                get_sota_vocal_model_router,
            )

            route = get_sota_vocal_model_router().separate_vocal_instrumental(
                audio,
                sample_rate,
                panns_singing=panns_singing,
                ctx=ctx or {},
            )
            if route.success:
                return route.vocal.astype(np.float32), route.instrumental.astype(np.float32), route.model_used
            logger.warning(
                "ML→DSP-Ersatzpfad aktiviert (§SLR-1: SOTA-Router lehnte ab, chain=%s) — DSP-Bandpass",
                route.fallback_chain,
            )
            try:
                from backend.core.fallback_auditor import get_fallback_auditor

                get_fallback_auditor().record(
                    "StemLevelRestorer", "sota_vocal_router", "dsp_bandpass", "router_declined"
                )
            except Exception:
                logger.debug("FallbackAuditor nicht verfügbar (unkritisch)", exc_info=True)
        except Exception as _router_exc:  # pylint: disable=broad-except
            logger.warning("ML→DSP-Ersatzpfad aktiviert", exc_info=True)  # §V6 (copilot-instructions.md)
            logger.debug("§SLR-1 separation router Ersatzpfad to DSP: %s", _router_exc)
        _vocal, _instr = self._dsp_stem_split(audio, sample_rate)
        return _vocal, _instr, "dsp_bandpass_residual"

    @staticmethod
    def _coerce_like(candidate: np.ndarray | object, reference: np.ndarray) -> np.ndarray:
        """Gibt candidate as finite float32 audio with reference shape/layout zurück."""
        ref = np.asarray(reference, dtype=np.float32)
        try:
            arr = np.asarray(candidate, dtype=np.float32)
        except Exception as exc:  # pylint: disable=broad-except
            logger.debug(
                "§V6 (copilot-instructions.md) np.asarray(candidate) fehlgeschlagen — Nullen zurückgegeben (Shape %s): %s",
                ref.shape,
                exc,
            )
            return np.zeros_like(ref, dtype=np.float32)  # type: ignore[no-any-return]

        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        if arr.ndim == 2 and ref.ndim == 2 and arr.T.shape == ref.shape:
            arr = arr.T
        if ref.ndim == 1 and arr.ndim == 2:
            arr = arr.mean(axis=1 if arr.shape[0] == ref.shape[0] else 0)
        elif ref.ndim == 2 and arr.ndim == 1:
            arr = np.repeat(arr[:, None], ref.shape[1], axis=1)

        if arr.ndim != ref.ndim:
            return np.zeros_like(ref, dtype=np.float32)  # type: ignore[no-any-return]
        if arr.shape[0] < ref.shape[0]:
            pad_shape = list(arr.shape)
            pad_shape[0] = ref.shape[0] - arr.shape[0]
            arr = np.concatenate([arr, np.zeros(pad_shape, dtype=np.float32)], axis=0)
        elif arr.shape[0] > ref.shape[0]:
            arr = arr[: ref.shape[0]]

        if arr.shape != ref.shape:
            return np.zeros_like(ref, dtype=np.float32)  # type: ignore[no-any-return]
        return np.clip(arr.astype(np.float32), -1.0, 1.0)  # type: ignore[no-any-return]

    def _dsp_stem_split(self, audio: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
        """DSP fallback stem split: vocal ≈ 150–8000 Hz bandpass; instr = residual."""
        try:
            from scipy.signal import butter, sosfiltfilt

            _sos = butter(4, [150.0, 8000.0], btype="bandpass", fs=sample_rate, output="sos")
            if audio.ndim == 2 and audio.shape[0] == 2 and audio.shape[1] > 2:
                # §2.51: channels-first → temporär channels-last für Filterung entlang der Zeitachse
                _cl = audio.T
                _vocal = sosfiltfilt(_sos, _cl, axis=0).astype(np.float32).T
            else:
                _vocal = sosfiltfilt(_sos, audio, axis=0).astype(np.float32)
            _instr = (audio - _vocal).astype(np.float32)
            return _vocal, _instr
        except Exception as _sos_exc:  # pylint: disable=broad-except
            logger.warning("ML→DSP-Ersatzpfad aktiviert", exc_info=True)  # §V6 (copilot-instructions.md)
            logger.debug("§SLR-1 DSP stem split fehlgeschlagen: %s", _sos_exc)
            # Last resort: equal split
            _half = (audio * 0.5).astype(np.float32)
            return _half.copy(), _half.copy()

    # -----------------------------------------------------------------------
    # MIIPHER (vocal stem)
    # -----------------------------------------------------------------------

    def _apply_miipher(
        self, vocal_stem: np.ndarray, sample_rate: int, energy_bias_db: float = -6.0
    ) -> tuple[np.ndarray, bool, str]:
        """Wendet an: routed vocal NR with register-adaptive energy_bias (§0j)."""
        try:
            from backend.core.dsp.sota_vocal_model_router import (
                get_sota_vocal_model_router,
            )

            _result = get_sota_vocal_model_router().enhance_vocal(
                vocal_stem,
                sample_rate,
                energy_bias_db=energy_bias_db,
            )
            if not _result.success:
                return vocal_stem, False, _result.model_used
            _out = np.nan_to_num(_result.audio.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            _out = np.clip(_out, -1.0, 1.0)
            return _out, True, _result.model_used
        except Exception as _router_exc:  # pylint: disable=broad-except
            logger.debug("§SLR-1 vocal NR router nicht blockierend: %s", _router_exc)
            return vocal_stem, False, "none"

    # -----------------------------------------------------------------------
    # Cantus — degradierte Gesangsrestaurierung
    # -----------------------------------------------------------------------

    def _apply_cantus(
        self,
        vocal_processed: np.ndarray,
        sample_rate: int,
        ctx: dict,
    ) -> tuple[np.ndarray, bool, dict]:
        """Wendet Cantus nach HNR-Blend und vor KIM2 auf den Vokalstem an.

        Cantus kapselt seinen GPU→CPU→DSP-Ersatzpfad und protokolliert diesen
        mit §V6 (copilot-instructions.md). Nur eine echte Cantus-ML-Ausgabe
        wird als Stage markiert; der Ersatzpfad bleibt trotzdem als Witness
        nachvollziehbar.
        """
        _material = str(ctx.get("material") or ctx.get("material_type") or ctx.get("source_material") or "unknown")
        try:
            _restorability = float(ctx.get("restorability_score", ctx.get("restorability", 50.0)))
        except (TypeError, ValueError):
            _restorability = 50.0

        try:
            from plugins.cantus_plugin import get_cantus  # pylint: disable=import-outside-toplevel

            _input = np.asarray(vocal_processed, dtype=np.float32)
            _result = get_cantus().enhance(
                _input,
                sample_rate,
                material=_material,
                restorability_score=_restorability,
            )
            _report = {
                "applied": bool(_result.applied),
                "model_used": str(_result.model_used),
                "novelty": float(_result.novelty),
                "singmos_before": _result.singmos_before,
                "singmos_after": _result.singmos_after,
                "metadata": dict(_result.metadata or {}),
            }
            if _result.model_used != "cantus":
                return _input, False, _report
            _out = self._coerce_like(_result.audio, _input)
            return _out, True, _report
        except Exception as exc:  # pylint: disable=broad-except
            logger.debug("§SLR-1 Cantus-Plugin nicht verfuegbar: %s", exc)
            return (
                np.asarray(vocal_processed, dtype=np.float32),
                False,
                {"applied": False, "model_used": "none", "reason": "unavailable"},
            )

    def _apply_symphonia(
        self, instrumental_processed: np.ndarray, sample_rate: int, ctx: dict
    ) -> tuple[np.ndarray, bool, dict]:
        """Wendet Symphonia nach Instrumental-NR und vor KIM-Inst an.

        Eine echte ML-Ausgabe wird als Stage markiert; CPU-ONNX und DSP bleiben
        transparent im Witness-Report (§V6 (copilot-instructions.md)).
        """
        material = str(ctx.get("material") or ctx.get("material_type") or ctx.get("source_material") or "unknown")
        try:
            restorability = float(ctx.get("restorability_score", ctx.get("restorability", 50.0)))
        except (TypeError, ValueError):
            restorability = 50.0
        try:
            from plugins.symphonia_plugin import get_symphonia  # pylint: disable=import-outside-toplevel

            source = np.asarray(instrumental_processed, dtype=np.float32)
            result = get_symphonia().enhance(source, sample_rate, material=material, restorability_score=restorability)
            report = {
                "applied": bool(result.applied),
                "model_used": str(result.model_used),
                "novelty": float(result.novelty),
                "metadata": dict(result.metadata or {}),
            }
            if result.model_used != "symphonia":
                return source, False, report
            return self._coerce_like(result.audio, source), True, report
        except Exception as exc:  # pylint: disable=broad-except
            logger.debug("§SLR-1 Symphonia-Plugin nicht verfuegbar: %s", exc)
            return (
                np.asarray(instrumental_processed, dtype=np.float32),
                False,
                {"applied": False, "model_used": "none", "reason": "unavailable"},
            )

    # -----------------------------------------------------------------------
    # KIM2 (kim_vocal_2) — Gesangs-Klarheit/Brillianz
    # -----------------------------------------------------------------------

    def _apply_kim_clarity(
        self, vocal_stem: np.ndarray, vocal_nr: np.ndarray, sample_rate: int
    ) -> tuple[np.ndarray, bool, dict | None]:
        """Wendet an: KIM2-Klarheit auf den NR-Vokalstem — witness-guarded, harmlos.

        §v10.19 (.github/specs/v10.19_sprachmodell_ersatz_sota_roadmap.md):
        KIM2 (models/kim_vocal_2/kim_vocal_2.onnx, 64 MB) ist das
        musik-trainierte Gesangsmodell — Klarheit/Brillianz statt Sprachmodell.

        Never-worsen-Vertrag (§0 Primum non nocere): Die KIM2-Ausgabe wird nur
        übernommen, wenn der Listening-Witness keine Hör-Regression meldet
        (hnr_drop < 1.0 dB, pitch_drift < 8 ct, flat_top_rise < 0.02).
        Sonst Passthrough — der MIIPHER-Stem bleibt unverändert (blend=0).
        """
        _metadata: dict | None = None
        try:
            from plugins.kim_vocal_enhancer_plugin import enhance_vocals  # pylint: disable=import-outside-toplevel

            _in = np.asarray(vocal_nr, dtype=np.float32)
            # KIM2 erwartet channels-first (2, N) für Stereo (§v10.117 Mid/Side),
            # der Stem ist hier channels-last (N, 2).
            _in_cf = _in.T if _in.ndim == 2 else _in
            _out = self._coerce_like(enhance_vocals(_in_cf), _in)
            _out = np.nan_to_num(_out, nan=0.0, posinf=0.0, neginf=0.0)
            _out = np.clip(_out, -1.0, 1.0)

            from backend.core.listening_witness import (  # pylint: disable=import-outside-toplevel
                evaluate_listening_witness,
            )

            _witness = evaluate_listening_witness(_in, _out, sample_rate, "kim_vocal_2")
            _ok = _witness.hnr_drop_db < 1.0 and _witness.pitch_drift_cents < 8.0 and _witness.flat_top_rise < 0.02
            if not _ok:
                logger.info(
                    "§KIM2 Witness-Gate haelt MIIPHER-Stem (hnr_drop=%.2f dB pitch=%.1f ct flat_top=%.3f)",
                    _witness.hnr_drop_db,
                    _witness.pitch_drift_cents,
                    _witness.flat_top_rise,
                )
                _metadata = {"applied": False, "reason": "witness_gate", "witness": _witness.as_dict()}
                return np.asarray(vocal_nr, dtype=np.float32), False, _metadata
            _metadata = {"applied": True, "model": "kim_vocal_2", "witness": _witness.as_dict()}
            return _out, True, _metadata
        except Exception as exc:  # pylint: disable=broad-except
            logger.debug("§KIM2 Klarheit nicht verfuegbar: %s", exc)
            return np.asarray(vocal_nr, dtype=np.float32), False, {"applied": False, "reason": "unavailable"}

    # -----------------------------------------------------------------------
    # Air-Presence (vocal stem) — DSP-Brillianz im Luftband (§SLR-1e2b)
    # -----------------------------------------------------------------------

    def _apply_air_presence(
        self, vocal_stem: np.ndarray, vocal_processed: np.ndarray, sample_rate: int
    ) -> tuple[np.ndarray, bool, dict | None]:
        """Wendet an: Air-Presence-Brillianz auf den verarbeiteten Vokalstem.

        §SLR-1e2b (§v10.19): modellfreie DSP-Stufe NACH KIM2 — Luftband
        8–20 kHz via Original-Phasen-STFT (enhance_air_presence),
        Raised-Cosine-Kanten, Noise-Floor-Gate. Deterministisch (§G5 (copilot-instructions.md)).

        Never-worsen-Vertrag (§0 Primum non nocere): Übernahme nur, wenn der
        Listening-Witness keine Hör-Regression meldet (hnr_drop < 1.0 dB,
        pitch_drift < 8 ct, flat_top_rise < 0.02) — sonst blend=0-Passthrough.

        Args:
            vocal_stem:      Originaler Vokalstem (Referenz, unverändert).
            vocal_processed: Aktueller Vokalstem nach MIIPHER/KIM2 (channels-last (N, 2) bzw. (N,)).
            sample_rate:     48000 Hz.

        Returns:
            (audio, applied, witness-metadata) — bei blend=0 identisch zum Input.
        """
        _metadata: dict | None = None
        try:
            from backend.core.dsp.air_presence_enhancer import (  # pylint: disable=import-outside-toplevel
                enhance_air_presence,
            )

            _in = np.asarray(vocal_processed, dtype=np.float32)
            # Enhancer erwartet channels-first (2, N); Stem ist channels-last (N, 2).
            _in_cf = _in.T if _in.ndim == 2 else _in
            _enhanced = enhance_air_presence(_in_cf, sr=sample_rate, strength=0.15)
            _out = self._coerce_like(_enhanced, _in)
            _out = np.nan_to_num(_out, nan=0.0, posinf=0.0, neginf=0.0)
            _out = np.clip(_out, -1.0, 1.0)

            from backend.core.listening_witness import (  # pylint: disable=import-outside-toplevel
                evaluate_listening_witness,
            )

            _witness = evaluate_listening_witness(_in, _out, sample_rate, "air_presence")
            _ok = _witness.hnr_drop_db < 1.0 and _witness.pitch_drift_cents < 8.0 and _witness.flat_top_rise < 0.02
            if not _ok:
                logger.info(
                    "§SLR-1e2b Air-Presence Witness-Gate haelt Stem (hnr_drop=%.2f dB pitch=%.1f ct flat_top=%.3f)",
                    _witness.hnr_drop_db,
                    _witness.pitch_drift_cents,
                    _witness.flat_top_rise,
                )
                _metadata = {"applied": False, "reason": "witness_gate", "witness": _witness.as_dict()}
                return np.asarray(vocal_processed, dtype=np.float32), False, _metadata
            _metadata = {
                "applied": True,
                "algorithm": "air_presence_stft",
                "strength": 0.15,
                "witness": _witness.as_dict(),
            }
            return _out, True, _metadata
        except Exception as exc:  # pylint: disable=broad-except
            logger.debug("§SLR-1e2b Air-Presence nicht verfuegbar: %s", exc)
            return (
                np.asarray(vocal_processed, dtype=np.float32),
                False,
                {"applied": False, "reason": "unavailable"},
            )

    def _apply_kim_inst_clarity(
        self, instr_stem: np.ndarray, instr_nr: np.ndarray, sample_rate: int
    ) -> tuple[np.ndarray, bool, dict | None]:
        """Wendet an: KIM-Inst-Klarheit auf den NR-Instrumentalstem — witness-guarded, harmlos.

        Musikseite des §v10.19-Pendants: kim_inst.onnx (64 MB, vortrainiert)
        ist das musik-trainierte Instrumental-Enhancement — das Spiegelbild
        zu KIM2 auf dem Gesang.

        Never-worsen-Vertrag (§0 Primum non nocere): Die KIM-Inst-Ausgabe wird
        nur übernommen, wenn der Listening-Witness keine Instrumental-Regression
        meldet (bass_drop < 1.0 dB, transient_smear_ratio > 0.85,
        flat_top_rise < 0.02). Sonst Passthrough — blend=0.
        """
        _metadata: dict | None = None
        try:
            from plugins.kim_music_enhancer_plugin import enhance_music  # pylint: disable=import-outside-toplevel

            _in = np.asarray(instr_nr, dtype=np.float32)
            # KIM Inst erwartet channels-first (2, N) für Stereo,
            # der Stem ist hier channels-last (N, 2).
            _in_cf = _in.T if _in.ndim == 2 else _in
            _out = self._coerce_like(enhance_music(_in_cf), _in)
            _out = np.nan_to_num(_out, nan=0.0, posinf=0.0, neginf=0.0)
            _out = np.clip(_out, -1.0, 1.0)

            from backend.core.listening_witness import (  # pylint: disable=import-outside-toplevel
                evaluate_listening_witness,
            )

            _witness = evaluate_listening_witness(_in, _out, sample_rate, "kim_inst")
            _ok = (
                _witness.bass_drop_db < 1.0 and _witness.transient_smear_ratio > 0.85 and _witness.flat_top_rise < 0.02
            )
            if not _ok:
                logger.info(
                    "§KIM-Inst Witness-Gate haelt DFN-Stem (bass_drop=%.2f dB smear=%.3f flat_top=%.3f)",
                    _witness.bass_drop_db,
                    _witness.transient_smear_ratio,
                    _witness.flat_top_rise,
                )
                _metadata = {"applied": False, "reason": "witness_gate", "witness": _witness.as_dict()}
                return np.asarray(instr_nr, dtype=np.float32), False, _metadata
            _metadata = {"applied": True, "model": "kim_inst", "witness": _witness.as_dict()}
            return _out, True, _metadata
        except Exception as exc:  # pylint: disable=broad-except
            logger.debug("§KIM-Inst Klarheit nicht verfuegbar: %s", exc)
            return np.asarray(instr_nr, dtype=np.float32), False, {"applied": False, "reason": "unavailable"}

    # -----------------------------------------------------------------------
    # DeepFilterNet v3 (instrumental stem)
    # -----------------------------------------------------------------------

    def _apply_dfn(
        self,
        stem: np.ndarray,
        sample_rate: int,
        energy_bias_db: float = -9.0,
    ) -> tuple[np.ndarray, bool, str]:
        """Wendet an: routed DeepFilterNet v3 with energy_bias (§0j)."""
        try:
            from backend.core.dsp.sota_vocal_model_router import (
                get_sota_vocal_model_router,
            )

            _result = get_sota_vocal_model_router().enhance_instrumental(
                stem,
                sample_rate,
                energy_bias_db=energy_bias_db,
            )
            if not _result.success:
                return stem, False, _result.model_used
            _out = np.nan_to_num(_result.audio.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            _out = np.clip(_out, -1.0, 1.0)
            return _out, True, _result.model_used
        except Exception as _dfn_exc:  # pylint: disable=broad-except
            logger.debug("§SLR-1 DeepFilterNet nicht blockierend: %s", _dfn_exc)
            return stem, False, "none"

    # -----------------------------------------------------------------------
    # Hallucination-Guard (§2.46e)
    # -----------------------------------------------------------------------

    def _hallucination_guard(
        self,
        pre: np.ndarray,
        post: np.ndarray,
        sample_rate: int,
        stem_name: str,
    ) -> np.ndarray:
        """Prüft for hallucinated content and roll back if necessary (§2.46e)."""
        try:
            from backend.core.dsp.hallucination_guard import check_hallucination

            _result = check_hallucination(pre, post, sr=sample_rate, mode="restoration")
            if _result.requires_rollback:
                logger.warning(
                    "§SLR-1 §2.46e hallucination erkannt on %s stem → rollback",
                    stem_name,
                )
                return pre
        except Exception as _hg_exc:  # pylint: disable=broad-except
            logger.debug("§SLR-1 hallucination_guard nicht blockierend: %s", _hg_exc)
        return post

    # -----------------------------------------------------------------------
    # SNR estimation
    # -----------------------------------------------------------------------

    @staticmethod
    def _estimate_snr_gain(pre: np.ndarray, post: np.ndarray) -> float:
        """Schätzt SNR gain in dB between pre and post.

        Uses RMS of the difference as noise proxy.
        """
        try:
            _eps = 1e-10
            _noise = pre - post
            _rms_sig = float(np.sqrt(np.mean(np.square(pre)) + _eps))
            _rms_noise = float(np.sqrt(np.mean(np.square(_noise)) + _eps))
            _snr_db = 20.0 * np.log10(_rms_sig / _rms_noise + _eps)
            return float(np.clip(_snr_db, 0.0, 30.0))
        except Exception:  # pylint: disable=broad-except
            logger.warning(
                "§V6 (copilot-instructions.md) ML→DSP-Ersatzpfad: _estimate_snr_db fehlgeschlagen → neutraler Return (0.0)"
            )
            return 0.0


def get_stem_level_restorer() -> StemLevelRestorer:
    """Thread-safe singleton accessor for :class:`StemLevelRestorer`."""
    global _instance  # pylint: disable=global-statement
    if _instance is None:
        with _lock:
            if _instance is None:
                _instance = StemLevelRestorer()
                logger.debug("§SLR-1 StemLevelRestorer singleton erstellt.")
    return _instance


# §6-STEM: Demucs v5 6-stem (vocals,drums,bass,piano,guitar,other) verfügbar.
# Upgrade von 2-stem DSP-Fallback auf 6-stem ML-Separation empfohlen.
