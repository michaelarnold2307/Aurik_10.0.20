"""
§v10 Human Pleasantness Estimator (HPE) — „Klingt das angenehm für menschliche Ohren?"

Der HPE ist die fehlende Brücke zwischen Auriks technischen Metriken und
dem, worauf es wirklich ankommt: menschlichem Wohlklang.

Während PMGG auf „Ähnlichkeit zum Original" optimiert (preservation),
optimiert der HPE auf PSYCHOAKUSTISCHE ANGENEHMHEIT — unabhängig davon,
ob das Ergebnis vom Original abweicht. Eine sauberere, klarere Aufnahme
DARF anders klingen als das verrauschte Original.

Wissenschaftliche Basis der physikalischen Messkerne:
- Sharpness: DIN 45692, spezifische ISO-532-1-Lautheit
- Roughness: Daniel & Weber (1997), asper
- Tonalness: Verhältnis tonale/rauschartige Komponenten
- Loudness: Zwicker, ISO 532-1, sone; 0-dBFS-Sinus entspricht angenommenen 100 dB SPL
- Fluctuation Strength und Tonalness: Projekt-Proxys, keine Normmessungen

Composite Score P ∈ [0.0, 1.0]: unkalibrierter Zeuge, kein Ersatz für ein Hörpanel.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class PleasantnessResult:
    """Ergebnis der psychoakustischen Angenehmheits-Prüfung."""

    score: float  # 0.0 = sehr unangenehm, 1.0 = sehr angenehm
    sharpness_zwicker: float  # acum (≤ 2 = angenehm, > 3 = scharf)
    roughness_asper: float  # asper (≤ 1 = glatt, > 2 = rau)
    loudness_sone: float  # sone (10-25 = angenehm für Musik)
    tonalness: float  # 0-1 (höher = tonaler = angenehmer)
    fluctuation_vacil: float  # vacil (≤ 1 = stabil, > 2 = schwankend)

    # Interpretation
    label: str = ""  # "Sehr angenehm", "Angenehm", "Neutral", "Anstrengend"
    issues: list[str] = field(default_factory=list)
    recommendation: str = ""


def compute_pleasantness(
    audio: np.ndarray,
    sr: int,
    *,
    original_audio: np.ndarray | None = None,
) -> PleasantnessResult:
    """Berechnet den psychoakustischen Angenehmheits-Score.

    Args:
        audio:           Mono oder Stereo Audio
        sr:              Sample-Rate (muss ≥ 44100 sein)
        original_audio:  Optionales Original zum Vergleich

    Returns:
        PleasantnessResult mit Score und Detail-Werten
    """
    arr = np.asarray(audio, dtype=np.float64)
    # Mono für Analyse
    if arr.ndim == 2:
        mono = arr.mean(axis=1) if arr.shape[1] <= 2 else arr.mean(axis=0)
    else:
        mono = arr
    mono = np.atleast_1d(mono).ravel()

    # ── 1. Sharpness (Zwicker, acum) ──
    sharpness = _compute_zwicker_sharpness(mono, sr)

    # ── 2. Roughness (Fastl, asper) ──
    roughness = _compute_roughness(mono, sr)

    # ── 3. Loudness (gemeinsamer ISO-532-1-Kern) ──
    loudness_sone = _estimate_loudness_sone(mono, sr)

    # ── 4. Tonalness ──
    tonalness = _compute_tonalness(mono, sr)

    # ── 5. Fluctuation Strength ──
    fluctuation = _compute_fluctuation_strength(mono, sr)

    # ── Composite Score ──
    # Gewichte: Sharpness und Roughness sind die dominanten Faktoren
    # für „angenehm/unangenehm" (Zwicker & Fastl 2007, Kap. 11)
    s_sharp = max(0.0, 1.0 - (sharpness - 1.5) / 2.5)  # sharpness < 1.5 → score=1, > 4 → score=0
    s_rough = max(0.0, 1.0 - roughness / 2.0)  # roughness < 0.5 → score=1, > 2 → score=0
    s_loud = max(0.0, 1.0 - abs(loudness_sone - 18.0) / 15.0)  # optimal bei ~18 sone
    s_tonal = tonalness  # tonalness direkt als Score
    s_fluct = max(0.0, 1.0 - fluctuation / 2.0)

    score = float(np.clip(s_sharp * 0.30 + s_rough * 0.25 + s_loud * 0.15 + s_tonal * 0.20 + s_fluct * 0.10, 0.0, 1.0))

    # ── Label & Issues ──
    issues = []
    if sharpness > 3.5:
        issues.append(f"Zu scharf ({sharpness:.1f} acum) — Höhen abdämpfen")
    elif sharpness < 0.8:
        issues.append(f"Zu dumpf ({sharpness:.1f} acum) — Höhen anheben")
    if roughness > 2.0:
        issues.append(f"Zu rau ({roughness:.1f} asper) — Modulation glätten")
    if loudness_sone > 30:
        issues.append(f"Zu laut ({loudness_sone:.0f} sone) — Pegel senken")
    elif loudness_sone < 5:
        issues.append(f"Zu leise ({loudness_sone:.0f} sone) — Pegel anheben")
    if tonalness < 0.25:
        issues.append(f"Zu rauschhaft ({tonalness:.2f}) — mehr tonale Anteile erwünscht")

    if score >= 0.70:
        label = "Sehr angenehm"
        rec = "Keine Änderungen nötig — für menschliche Ohren optimiert."
    elif score >= 0.50:
        label = "Angenehm"
        rec = "Leichte Optimierungen möglich — " + (issues[0] if issues else "insgesamt gut.")
    elif score >= 0.35:
        label = "Neutral"
        rec = "Spürbare Verbesserung möglich — " + (issues[0] if issues else "Details prüfen.")
    else:
        label = "Anstrengend"
        rec = "Deutliche Überarbeitung nötig — " + (issues[0] if issues else "alle Dimensionen prüfen.")

    return PleasantnessResult(
        score=score,
        sharpness_zwicker=sharpness,
        roughness_asper=roughness,
        loudness_sone=loudness_sone,
        tonalness=tonalness,
        fluctuation_vacil=fluctuation,
        label=label,
        issues=issues,
        recommendation=rec,
    )


# ═══════════════════════════════════════════════════════════════════════════
# Psychoakustische Messfunktionen
# ═══════════════════════════════════════════════════════════════════════════


def _compute_zwicker_sharpness(mono: np.ndarray, sr: int) -> float:
    """DIN-Schärfe in acum über das gesamte übergebene Signal."""
    from backend.core.dsp.zwicker_loudness import compute_sharpness_acum

    return compute_sharpness_acum(mono, sr)


def _compute_roughness(mono: np.ndarray, sr: int) -> float:
    """Daniel-Weber-Rauigkeit in asper, keine RMS-Dynamik als Rauigkeitsersatz."""
    from backend.core.dsp.zwicker_metrics import compute_roughness_asper

    return compute_roughness_asper(mono, sr)


def _estimate_loudness_sone(mono: np.ndarray, sr: int) -> float:
    """Stationäre Zwicker-Lautheit mit derselben Pegelannahme wie die Gates."""
    from backend.core.dsp.zwicker_loudness import compute_loudness_sone

    return compute_loudness_sone(mono, sr)


def _compute_tonalness(mono: np.ndarray, sr: int) -> float:
    """Tonalness: Verhaeltnis tonaler zu rauschartigen Komponenten.

    Kalibriert mit echter Musik: Popsong mit Gesang ~0.4-0.6,
    Sprache ~0.3-0.5, reines Rauschen ~0.0-0.2, Sinus ~0.9-1.0.
    """
    n_fft = 4096
    if len(mono) < n_fft:
        # §v10.93: < 93ms — simplified flatness proxy from RMS
        _r = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2) + 1e-12))
        return float(np.clip(1.0 - _r * 3.0, 0.30, 0.70))

    spec = np.abs(np.fft.rfft(mono[:n_fft] * np.hanning(n_fft)))

    # Spektrale Flachheit (Spectral Flatness):
    # tonal = Energie in wenigen Bins konzentriert -> niedrige Flachheit
    # rauschen = Energie gleichmaessig verteilt -> hohe Flachheit
    # Formel: SF = exp(mean(log(spec))) / mean(spec)
    # tonalness = 1 - SF (normiert)
    spec_linear = spec[1:] + 1e-12  # ignoriere DC
    log_spec = np.log(spec_linear)
    spectral_flatness = float(np.exp(np.mean(log_spec)) / (np.mean(spec_linear) + 1e-12))

    # Kalibriert: Sinus SF~1e-5, Musik SF~0.02, Rauschen SF~0.3
    # tonalness = 1 - SF/0.5 (clamped)
    tonalness = float(np.clip(1.0 - spectral_flatness / 0.5, 0.0, 1.0))
    return tonalness


def _compute_fluctuation_strength(mono: np.ndarray, sr: int) -> float:
    """Fluctuation Strength (vacil): Modulation < 20 Hz.

    Hohe Fluktuation = unangenehmes „Wabern".
    """
    win = int(1.0 * sr)  # 1s Fenster
    if len(mono) < 2 * win:
        # §v10.93: < 2s — Peak/RMS-Crest als Fluktuations-Proxy
        peak = float(np.max(np.abs(mono)) + 1e-12)
        rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2) + 1e-12))
        crest = peak / rms if rms > 0 else 1.0
        return float(np.clip(crest / 15.0, 0.30, 0.70))

    # RMS-Verlauf in 1s-Schritten
    rms_timeline = []
    for i in range(0, len(mono) - win, win):
        chunk = mono[i : i + win]
        rms_timeline.append(float(np.sqrt(np.mean(chunk**2))))

    if len(rms_timeline) < 3:
        # §v10.93: < 3 RMS-Blöcke — Peak/RMS-Crest als Proxy
        peak = float(np.max(np.abs(mono)) + 1e-12)
        rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2) + 1e-12))
        crest = peak / rms if rms > 0 else 1.0
        return float(np.clip(crest / 15.0, 0.30, 0.70))

    rms_timeline = np.array(rms_timeline)  # type: ignore[assignment]
    rms_db = 20.0 * np.log10(rms_timeline + 1e-12)  # type: ignore[operator]

    # Fluktuation = Varianz des RMS über 1-Sekunden-Blöcke
    fluctuation = float(np.clip(np.std(rms_db) / 3.0, 0.1, 5.0))
    return fluctuation


# ═══════════════════════════════════════════════════════════════════════════
# Vergleich: Original vs. Restauriert
# ═══════════════════════════════════════════════════════════════════════════


def compare_pleasantness(
    original: np.ndarray,
    restored: np.ndarray,
    sr: int,
) -> dict:
    """Vergleicht die Angenehmheit von Original und restauriertem Audio.

    Gibt zurück, OB und WARUM das restaurierte Audio angenehmer (oder weniger
    angenehm) als das Original ist.

    Returns:
        dict mit 'improved', 'delta_score', 'original', 'restored', 'verdict'
    """
    orig = compute_pleasantness(original, sr)
    rest = compute_pleasantness(restored, sr)

    delta = rest.score - orig.score
    improved = delta > 0.03  # Mindestschwelle für „hörbare Verbesserung"

    if improved and rest.score >= 0.70:
        verdict = "Deutlich angenehmer — die Restaurierung verbessert den Höreindruck spürbar."
    elif improved:
        verdict = "Etwas angenehmer — leichte Verbesserung des Höreindrucks."
    elif delta > -0.03:
        verdict = "Kein signifikanter Unterschied in der Angenehmheit."
    else:
        verdict = f"Weniger angenehm — die Restaurierung könnte überbearbeitet sein. {rest.recommendation}"

    return {
        "improved": improved,
        "delta_score": float(delta),
        "original": {"score": orig.score, "label": orig.label, "issues": orig.issues},
        "restored": {"score": rest.score, "label": rest.label, "issues": rest.issues},
        "verdict": verdict,
    }


# Hör-Invarianten-Wächter (Hörordnung Ebene 1) — zentrale Schwellen, nicht
# phasenindividuell (§V7 (copilot-instructions.md)). Greifen nur bei strukturellem Signalkollaps;
# kalibriert entlang der Produktions-Watchdog-Werte (RMS-KRIT-Abfall 12 dB,
# Crest-Kollaps ≈ 12 dB). Alles darunter entscheidet der Wohlklang selbst.
_INVARIANT_CORR_MIN = 0.50
_INVARIANT_RMS_DB_MAX = 12.0
_INVARIANT_CREST_DB_MAX = 12.0


def wohlklang_objective_delta(
    original: np.ndarray,
    restored: np.ndarray,
    sr: int,
    *,
    original_result: PleasantnessResult | None = None,
) -> float:
    """Optimumsziel der Parameter-Suche: maximaler Wohlklang (Hörordnung §1–§3).

    Bugfix 2026-09-26 („Aurik berechnet nicht die optimalen Parameter des
    maximalen Wohlklangs"): Sämtliche Stärken-Suchen bewerteten Kandidaten
    über Signal-Ähnlichkeit (identisch = best) oder Proxy-Produkte
    (MR-STFT × tanh-Richtung → Δ ≈ 1e-5, in der Praxis blind). Dadurch
    SENKTE jede echte Reparatur den Zielfert, die Suche blieb bei
    Default-Stärken („0 boosted, 0 damped") und Regressionen liefen als
    „best_effort" durch. Maßgeblich ist jetzt ausschließlich das HPE-Delta:
    psychoakustische Angenehmheit (Zwicker-Schärfe, Rauigkeit, Lautheit,
    Tonalität, Fluktuation) — eine klarere Aufnahme DARF anders klingen.

    Die Hör-Invarianten (Ebene 1) wirken als Wächter statt als Ziel: bei
    strukturellem Kollaps (Korrelation, Pegel, Crest) wird der Kandidat
    ungeachtet des HPE-Werts abgelehnt (Delta = −1).

    Returns:
        float in [−1, 1]: >0 = Wohlklang-Gewinn, 0.0 = identisch/neutral,
        <0 = Wohlklang-Verlust bzw. Invarianten-Verletzung.
    """
    try:
        # §Stereo-Layout-Invariante (C,N)/(N,C) → Mono (Kanalmittel) +
        # §III NaN/Inf-Schutz — identische Normierung wie
        # compute_pleasantness/_metric_mono, sonst layout-abhängige Δ.
        pre = np.asarray(original, dtype=np.float64)
        if pre.ndim == 2:
            pre = pre.mean(axis=1) if pre.shape[1] <= 2 else pre.mean(axis=0)
        post = np.asarray(restored, dtype=np.float64)
        if post.ndim == 2:
            post = post.mean(axis=1) if post.shape[1] <= 2 else post.mean(axis=0)
        pre = np.nan_to_num(np.atleast_1d(pre).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
        post = np.nan_to_num(np.atleast_1d(post).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
        n = min(len(pre), len(post))
        if n < 256:
            return 0.0
        pre = pre[:n]
        post = post[:n]

        # ── Hör-Invarianten (Ebene 1) als Wächter ──────────────────────────
        step = max(1, n // 8192)
        pre_ds = pre[::step]
        post_ds = post[::step]
        corr = float(np.corrcoef(pre_ds, post_ds)[0, 1]) if len(pre_ds) > 2 else 1.0
        if not np.isfinite(corr):
            corr = 1.0
        pre_rms = float(np.sqrt(np.mean(pre**2))) + 1e-12
        post_rms = float(np.sqrt(np.mean(post**2))) + 1e-12
        rms_db = float(20.0 * np.log10(post_rms / pre_rms))
        pre_crest = float(20.0 * np.log10((float(np.max(np.abs(pre))) + 1e-12) / pre_rms))
        post_crest = float(20.0 * np.log10((float(np.max(np.abs(post))) + 1e-12) / post_rms))
        if (
            corr < _INVARIANT_CORR_MIN
            or abs(rms_db) > _INVARIANT_RMS_DB_MAX
            or abs(post_crest - pre_crest) > _INVARIANT_CREST_DB_MAX
        ):
            return -1.0

        # ── Wohlklang-Optimum: HPE-Delta ─────────────────────────────────
        orig_res = original_result if original_result is not None else compute_pleasantness(pre, sr)
        rest_res = compute_pleasantness(post, sr)
        return float(np.clip(rest_res.score - orig_res.score, -1.0, 1.0))
    except Exception:
        logger.warning(
            "§V6 (copilot-instructions.md) Wohlklang-Objektiv messbar nicht verfügbar → neutraler Return (0.0)"
        )
        return 0.0
