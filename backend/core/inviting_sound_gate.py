"""Einladungs-Gate — Hörordnung Ebene 4 (hoerordnung.instructions.md §6).

Positives psychoakustisches Kriterium für „Wohlklang, in den sich das Ohr
hineinlegt": gemessen als Fenster-Gate (5 s, überlappend), nicht als Einzelwert.

Regeln (normativ, Hörordnung §6):
- Roughness (Daniel-Weber, asper): keine Spitze > 0.5 asper in Stimm-/Klimax-Zonen.
- Loudness (Zwicker/ISO 532-1, phon): **delta-basiertes Sprung-Kriterium** —
  keine Lautheits-Sprünge zwischen benachbarten Fenstern, die den Input um
  mehr als die JND-Marge (1.0 phon) übersteigen (Guard-Kalibrierungs-Grundsatz:
  natürliche Musik-Dynamik erzeugt große Sprünge — nur eine REGRESSION der
  Sprunggröße gegenüber der Referenz ist ein Befund; ohne `reference_audio`
  rein diagnostisch). Messung: `compute_loudness_phon` je 5-s-Fenster.
- Fluktuationsstärke (Zwicker, vacil) — Pumpen-Gate (2026-11-08):
  **delta-basiert** (Guard-Kalibrierungs-Grundsatz: absolute Normalwerte sind
  kein Hard-Fail — der musikalische Grundpuls 2–4 Hz liegt im Fluktuationsband
  und treibt echte Musik bis zum Mess-Clip; Messbefund 2026-11-08 auf der
  Elke-1977-Referenz: Input und Output beide 10.0 vacil). Kriterium:
  `max_vacil > max_vacil_input × 1.20` UND `max_vacil > 0.25` (absoluter
  Boden; V42-Logik auf Song-Ebene). Ohne `reference_audio` ist der vacil-Wert
  rein diagnostisch — ohne Referenz ist Pumpen von musikalischem Puls nicht
  unterscheidbar. Schwelle = Panel-Vorbelegung (`vorbelegung_hoerpanel_offen`,
  Golden-Ear-Konvention Hörordnung §4). Messstrecke: GANZER Titel in
  60-s-Abschnitten, Maximalwert zählt; bei gleicher Länge wird die Regression
  Abschnitt für Abschnitt gepaart. Welch nutzt bis zu 2-s-Segmente; die
  60-s-Abschnitte sind eine Aggregationskonvention, keine Mindestdauer zur
  Auflösung von 4 Hz. Gemessen 2026-11-08: 15 % Pump-Tiefe auf
  Rauschhintergrund = 0.27 vacil, ungepumpt < 0.01.
- Sharpness (DIN 45692, acum): keine Sprünge > 0.2 acum zwischen
  benachbarten Fenstern. Die spezifische Lautheit wird über das GANZE
  Fenster gemessen, nicht nur den ersten Frame.
- Ermüdung: fatigue_index > 0.40 ⇒ `fatigue_abort` — beendet die Optimierung
  (kein Veto des Audio-Ergebnisses, sondern Abbruch-Signal für Schleifen).

Das Gate erzeugt keine neuen Mess-Module: Roughness kommt aus
`backend/core/dsp/zwicker_metrics.py`, Ermüdung aus dem Fatigue-Analyzer bzw.
dem experience_runtime-Index. Schärfe nutzt denselben DIN-45692-Kern wie das
Artefakt-Gate, aus spezifischer ISO-532-1-Lautheit.

[RELEASE_MUST]-Frei: advisory-first; das Gate loggt und markiert, erzwingt aber
keinen harten Export-Stopp (§0 Primum non nocere — die Hör-Instanz entscheidet).
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_WINDOW_S_DEFAULT = 5.0
_HOP_S_DEFAULT = 2.5
_ASPER_LIMIT = 0.50  # Hörordnung §6: Roughness-Spitze > 0.5 asper
_VACIL_LIMIT = 0.25  # Hörordnung §6: Fluktuations-Spitze > 0.25 vacil (Panel-Vorbelegung)
_LOUDNESS_JND_MARGIN_PHON = 1.0  # Hörordnung §6: Lautheits-Sprung-Regression > Input + 1.0 phon
_SHARPNESS_JUMP_LIMIT = 0.20  # Hörordnung §6: Sprung > 0.2 acum
_FATIGUE_ABORT_THRESHOLD = 0.40  # Hörordnung §6: Ermüdung > 0.40 → Abbruch


@dataclass
class InvitingGateResult:
    """Ergebnis des Einladungs-Gates (Hörordnung Ebene 4)."""

    passed: bool = True
    max_asper: float = 0.0
    max_asper_in_voice: float = 0.0
    max_vacil: float = 0.0
    max_vacil_in_voice: float = 0.0
    max_vacil_input: float = 0.0
    fluctuation_regression: bool = False
    loudness_jump_max: float = 0.0
    loudness_jump_max_input: float = 0.0
    loudness_jump_regression: bool = False
    sharpness_jump_max: float = 0.0
    fatigue_score: float = 1.0
    fatigue_abort: bool = False
    n_windows: int = 0
    details: dict[str, Any] = field(default_factory=dict)


def compute_sharpness_acum(audio: np.ndarray, sr: int) -> float:
    """DIN-45692-Schärfe des ganzen Fensters, ohne Stichproben oder Mess-Clip."""
    from backend.core.dsp.zwicker_loudness import compute_sharpness_acum as measure_sharpness

    return float(measure_sharpness(audio, sr))


def _finite_metric(value: float) -> float:
    value = float(value)
    if not np.isfinite(value):
        raise ValueError("Messung liefert einen nichtendlichen Wert")
    return value


def _window_slices(total: int, sr: int, window_s: float, hop_s: float) -> list[tuple[int, int]]:
    w = max(int(sr * window_s), sr // 2)
    h = max(int(sr * hop_s), w // 2)
    if total <= w:
        return [(0, total)]
    out: list[tuple[int, int]] = []
    start = 0
    while start < total:
        end = min(start + w, total)
        out.append((start, end))
        if end >= total:
            break
        start += h
    return out


def _vacil_slices_60s(total: int, sr: int) -> list[tuple[int, int]]:
    """Deckt den ganzen Titel in 60-s-Abschnitten ab (letzter Abschnitt endet am Titelende)."""
    seg = sr * 60
    if total <= seg:
        return [(0, total)]
    out = [(s, s + seg) for s in range(0, total - seg + 1, seg)]
    if out[-1][1] < total:
        out.append((total - seg, total))
    return out


def check_inviting_gate(
    audio: np.ndarray,
    sr: int,
    singing_mask: np.ndarray | None = None,
    fatigue_index: float = 0.0,
    window_s: float = _WINDOW_S_DEFAULT,
    hop_s: float = _HOP_S_DEFAULT,
    repair_windows: list[tuple[float, float]] | None = None,
    reference_audio: np.ndarray | None = None,
) -> InvitingGateResult:
    """Fenster-Gate der Hörordnung Ebene 4.

    Args:
        audio: Signal (mono (n,) oder (n, ch) / (ch, n)).
        sr: Abtastrate.
        singing_mask: optionales bool-Array (pro Fenster, 1D) — True = Stimm-
            /Klimax-Zone. Fehlt es, gelten alle Fenster als kritisch.
        fatigue_index: Ermüdungsindex aus experience_runtime (0..1).
        repair_windows: optionale Reparatur-Zeiträume (s) — Sharpness-Sprünge,
            die ein Reparatur-Fenster überlappen, sind beabsichtigt und werden
            vom Jump-Kriterium ausgenommen (advisory, 2026-09-07).
        reference_audio: optionales Eingangssignal (Pre-Restaurierung). Ohne
            Referenz ist der vacil-Wert rein diagnostisch (Pumpen ist von
            musikalischem Puls nicht unterscheidbar); mit Referenz gilt das
            delta-basierte Pumpen-Kriterium (Hörordnung §6, 2026-11-08).
    """
    res = InvitingGateResult()
    measurement_errors: list[str] = []
    res.details["measurement_errors"] = measurement_errors
    res.details["measurement_complete"] = False
    mono = np.asarray(audio, dtype=np.float64)
    if mono.ndim == 2 and mono.shape[0] <= 8:
        mono = mono.mean(axis=0)
    elif mono.ndim == 2:
        mono = mono.mean(axis=-1)
    total = len(mono)
    if total < sr // 2:
        logger.warning("Einladungs-Gate: Signal zu kurz, Abnahme unbewiesen")
        measurement_errors.append("audio_too_short")
        res.passed = False
        res.details["skipped"] = "audio_too_short"
        return res

    try:
        from backend.core.dsp.zwicker_metrics import compute_fluctuation_strength_vacil, compute_roughness_asper
    except ImportError as exc:
        logger.warning("Einladungs-Gate: Messkern nicht verfügbar, Abnahme unbewiesen: %s", exc)
        measurement_errors.append(f"zwicker_unavailable: {exc}")
        res.passed = False
        res.details["skipped"] = "zwicker_unavailable"
        return res

    windows = _window_slices(total, sr, window_s, hop_s)
    asper_values: list[float] = []
    sharp_values: list[float] = []
    phon_values: list[float] = []
    _phon_fn = None
    try:
        from backend.core.dsp.zwicker_loudness import compute_loudness_phon

        _phon_fn = compute_loudness_phon
    except ImportError as _phon_exc:
        logger.warning("Einladungs-Gate: Lautheitskern nicht verfügbar, Abnahme unbewiesen: %s", _phon_exc)
        measurement_errors.append(f"loudness_unavailable: {_phon_exc}")
    for wi, (s, e) in enumerate(windows):
        seg = mono[s:e]
        try:
            asper = _finite_metric(compute_roughness_asper(seg.astype(np.float32), sr))
        except (ImportError, ValueError, RuntimeError) as exc:
            logger.warning("Einladungs-Gate: Rauigkeit unbewiesen (Fenster %d): %s", wi, exc)
            measurement_errors.append(f"roughness[{wi}]: {exc}")
            asper = 0.0
        try:
            sharp = _finite_metric(compute_sharpness_acum(seg, sr))
        except (ImportError, ValueError, RuntimeError) as exc:
            logger.warning("Einladungs-Gate: Schärfe unbewiesen (Fenster %d): %s", wi, exc)
            measurement_errors.append(f"sharpness[{wi}]: {exc}")
            sharp = 0.0
        _phon = 0.0
        if _phon_fn is not None:
            try:
                _phon = _finite_metric(_phon_fn(seg.astype(np.float32), sr))
            except (ImportError, ValueError, RuntimeError) as _phon_m_exc:
                logger.warning("Einladungs-Gate: Lautheit unbewiesen (Fenster %d): %s", wi, _phon_m_exc)
                measurement_errors.append(f"loudness[{wi}]: {_phon_m_exc}")
        asper_values.append(asper)
        sharp_values.append(sharp)
        phon_values.append(_phon)
        in_voice = True
        if singing_mask is not None:
            in_voice = bool(singing_mask[wi]) if wi < len(singing_mask) else bool(singing_mask[-1])
        if in_voice:
            res.max_asper_in_voice = max(res.max_asper_in_voice, asper)

    res.max_asper = float(max(asper_values)) if asper_values else 0.0
    _raw_loudness_jump = (
        float(max(abs(phon_values[i + 1] - phon_values[i]) for i in range(len(phon_values) - 1)))
        if len(phon_values) > 1
        else 0.0
    )
    res.loudness_jump_max = _raw_loudness_jump
    res.details["phon_per_window"] = [round(p, 2) for p in phon_values]
    # Fluktuationsstärke (Hörordnung §6): Pumpen ist ein global wahrnehmbarer Effekt;
    # Gemessen wird der GESAMTE Titel in 60-s-Abschnitten (§G2 (copilot-instructions.md)),
    # der Maximalwert zählt — zuvor deckte nur das 60-s-Zentrum ab, Pumpen am
    # Titelanfang/-ende blieb unsichtbar. Der Wert gilt immer als kritisch
    # (max_vacil_in_voice = max_vacil), konsistent mit "ohne Maske = alle Zonen
    # kritisch".
    _vacil_slices = _vacil_slices_60s(total, sr)
    try:
        vacil_segments = [
            _finite_metric(compute_fluctuation_strength_vacil(mono[_vs:_ve].astype(np.float32), sr))
            for _vs, _ve in _vacil_slices
        ]
    except (ImportError, ValueError, RuntimeError) as exc:
        logger.warning("Einladungs-Gate: Fluktuation unbewiesen: %s", exc)
        measurement_errors.append(f"fluctuation: {exc}")
        vacil_segments = [0.0]
    vacil = float(max(vacil_segments))
    res.max_vacil = vacil
    res.max_vacil_in_voice = vacil
    res.details["vacil_segments"] = [round(v, 3) for v in vacil_segments]
    res.details["vacil_covered_s"] = round(sum(_ve - _vs for _vs, _ve in _vacil_slices) / sr, 2)
    # Delta-basiertes Pumpen-Kriterium (Hörordnung §6, 2026-11-08): der
    # musikalische Grundpuls (2–4 Hz) liegt im Fluktuationsband — nur eine
    # REGRESSION gegenüber dem Input ist ein Pumpen-Befund, nie der Absolutwert
    # allein (Guard-Kalibrierungs-Grundsatz, V42-Logik auf Song-Ebene).
    # Ohne Referenz: rein diagnostisch.
    if reference_audio is not None:
        _ref_mono = np.asarray(reference_audio, dtype=np.float64)
        if _ref_mono.ndim == 2 and _ref_mono.shape[0] <= 8:
            _ref_mono = _ref_mono.mean(axis=0)
        elif _ref_mono.ndim == 2:
            _ref_mono = _ref_mono.mean(axis=-1)
        _ref_total = len(_ref_mono)
        if _ref_total >= sr // 2:
            _ref_slices = _vacil_slices_60s(_ref_total, sr)
            try:
                _ref_segments = [
                    _finite_metric(compute_fluctuation_strength_vacil(_ref_mono[_rs:_re].astype(np.float32), sr))
                    for _rs, _re in _ref_slices
                ]
            except (ImportError, ValueError, RuntimeError) as exc:
                logger.warning("Einladungs-Gate: Referenz-Fluktuation unbewiesen: %s", exc)
                measurement_errors.append(f"reference_fluctuation: {exc}")
                _ref_segments = [0.0]
            _ref_vacil = float(max(_ref_segments))
            res.max_vacil_input = _ref_vacil
            if len(_ref_segments) == len(vacil_segments):
                # Gleiche Titellänge ⇒ Abschnitt für Abschnitt gepaart: ein Pumpen-Abschnitt
                # wird nicht durch den lauten Puls eines anderen Abschnitts verdeckt.
                res.fluctuation_regression = any(
                    v > r * 1.20 and v > _VACIL_LIMIT for v, r in zip(vacil_segments, _ref_segments, strict=True)
                )
            else:
                res.fluctuation_regression = bool(res.max_vacil > _ref_vacil * 1.20 and res.max_vacil > _VACIL_LIMIT)
            # Loudness-Sprünge der Referenz (delta-basis für das Sprung-Kriterium):
            # IDENTISCHE Mess-Strecke wie beim Ausgang (ganzer Titel, gleiche Fenster) —
            # ein anderes Segment erzeugt bei identischem Signal einen Phantom-Sprung
            # (Referenz-Disziplin der Ziel-Messung, copilot-instructions.md).
            if _phon_fn is not None:
                try:
                    _ref_windows = _window_slices(_ref_total, sr, window_s, hop_s)
                    _ref_phons: list[float] = []
                    for _rs, _re in _ref_windows:
                        _ref_phons.append(_finite_metric(_phon_fn(_ref_mono[_rs:_re].astype(np.float32), sr)))
                    res.loudness_jump_max_input = (
                        float(max(abs(_ref_phons[i + 1] - _ref_phons[i]) for i in range(len(_ref_phons) - 1)))
                        if len(_ref_phons) > 1
                        else 0.0
                    )
                except (ImportError, ValueError, RuntimeError) as _ref_phon_exc:
                    logger.warning("Einladungs-Gate: Referenz-Lautheit unbewiesen: %s", _ref_phon_exc)
                    measurement_errors.append(f"reference_loudness: {_ref_phon_exc}")
            res.loudness_jump_regression = bool(
                res.loudness_jump_max > res.loudness_jump_max_input + _LOUDNESS_JND_MARGIN_PHON
            )
        else:
            logger.warning("Einladungs-Gate: Referenz zu kurz, Delta-Abnahme unbewiesen")
            measurement_errors.append("reference_too_short")
            res.details["vacil_reference_skipped"] = "reference_too_short"
    _raw_jump_max = (
        float(max(abs(sharp_values[i + 1] - sharp_values[i]) for i in range(len(sharp_values) - 1)))
        if len(sharp_values) > 1
        else 0.0
    )
    # §Reparatur-Kontext (2026-09-07): Sprünge an echten Reparaturstellen sind
    # beabsichtigt (lokalisierte HF-Änderung) — das Jump-Kriterium der
    # Hörordnung §6 zielt auf unbeabsichtigte Diskontinuitäten. Kein neuer
    # Schwellwert: das 0.2-acum-Limit bleibt normativ, nur der Kontext wird
    # berücksichtigt.
    _eff_jump_max = _raw_jump_max
    _exempted_jumps = 0
    if _raw_jump_max > _SHARPNESS_JUMP_LIMIT and repair_windows:
        try:
            _kept_jumps: list[float] = []
            for _ji in range(len(sharp_values) - 1):
                _jv = abs(sharp_values[_ji + 1] - sharp_values[_ji])
                if _jv <= _SHARPNESS_JUMP_LIMIT:
                    _kept_jumps.append(_jv)
                    continue
                _s0 = windows[_ji][0] / sr
                _e0 = windows[_ji + 1][1] / sr
                _overlaps = any((_s0 < float(_rw[1]) and _e0 > float(_rw[0])) for _rw in repair_windows)
                if _overlaps:
                    _exempted_jumps += 1
                else:
                    _kept_jumps.append(_jv)
            _eff_jump_max = float(max(_kept_jumps)) if _kept_jumps else 0.0
            if _exempted_jumps:
                logger.info(
                    "Einladungs-Gate: %d Sharpness-Sprung/Sprünge an Reparaturstellen ausgenommen (raw=%.3f → effektiv=%.3f acum)",
                    _exempted_jumps,
                    _raw_jump_max,
                    _eff_jump_max,
                )
        except Exception as _jump_exc:
            logger.debug("Reparatur-Fenster-Exemption fehlgeschlagen: %s", _jump_exc)
    res.sharpness_jump_max = _eff_jump_max
    res.details["sharpness_jump_raw_max"] = round(_raw_jump_max, 3)
    res.details["exempted_jumps"] = _exempted_jumps
    res.n_windows = len(windows)

    # Ermüdung (experience_runtime-Index; optional Fatigue-Analyzer-Gegenprobe)
    res.fatigue_abort = bool(fatigue_index > _FATIGUE_ABORT_THRESHOLD)
    res.fatigue_score = float(np.clip(1.0 - float(fatigue_index), 0.0, 1.0))

    res.details["measurement_complete"] = not measurement_errors
    failed = [f"measurement_unproven: {error}" for error in measurement_errors]
    if res.max_asper_in_voice > _ASPER_LIMIT:
        failed.append(f"roughness_spike={res.max_asper_in_voice:.3f}asper")
    if res.fluctuation_regression:
        failed.append(f"fluctuation_regression={res.max_vacil:.3f}vacil(input={res.max_vacil_input:.3f}vacil)")
    if res.loudness_jump_regression:
        failed.append(
            f"loudness_jump_regression={res.loudness_jump_max:.2f}phon(input={res.loudness_jump_max_input:.2f}phon)"
        )
    if res.sharpness_jump_max > _SHARPNESS_JUMP_LIMIT:
        failed.append(f"sharpness_jump={res.sharpness_jump_max:.3f}acum")
    res.passed = not failed
    res.details["failures"] = failed
    res.details["asper_per_window"] = [round(a, 3) for a in asper_values]
    res.details["sharpness_per_window"] = [round(s, 3) for s in sharp_values]
    return res


_instance: InvitingSoundGate | None = None
_lock = threading.Lock()


class InvitingSoundGate:
    """Singleton-Wrapper um check_inviting_gate (analog zu anderen Gates)."""

    def check(self, audio: np.ndarray, sr: int, **kwargs: Any) -> InvitingGateResult:
        return check_inviting_gate(audio, sr, **kwargs)


def get_inviting_gate() -> InvitingSoundGate:
    global _instance
    if _instance is None:
        with _lock:
            if _instance is None:
                _instance = InvitingSoundGate()
    return _instance


__all__ = [
    "InvitingGateResult",
    "InvitingSoundGate",
    "check_inviting_gate",
    "compute_sharpness_acum",
    "get_inviting_gate",
]
