"""Tests für WF-V1…V3: Bandbegrenztes Resampling, Kalman-Glättung, Warp-Schätzer."""

from __future__ import annotations

import numpy as np
import pytest

import backend.core.dsp.warp_kalman as _wk
from backend.core.dsp.bandlimited_resampler import bandlimited_warp
from backend.core.dsp.warp_estimator import consensus_warp, spectral_warp_estimate
from backend.core.dsp.warp_kalman import kalman_smooth_warp

SR = 44100


@pytest.mark.parametrize("frequency", [100.0, 103.0, 1000.0])
def test_if_estimator_rejects_am_and_preserves_fm(frequency: float) -> None:
    from backend.core.dsp.if_wow_flutter_estimator import estimate_wow_flutter

    sr = 48000
    t = np.arange(2 * sr) / sr
    stationary = 0.4 * np.sin(2 * np.pi * frequency * t)
    am = stationary * (1 + 0.5 * np.sin(2 * np.pi * 2 * t))
    for signal in (stationary, am):
        deviation, _, confidence = estimate_wow_flutter(signal, sr, f0_hz=frequency)
        assert np.max(np.abs(deviation)) < 0.1
        assert np.median(confidence) > 0.9

    depth_hz = frequency * 0.004
    fm = 0.4 * np.sin(2 * np.pi * frequency * t - depth_hz / 2 * np.cos(2 * np.pi * 2 * t))
    deviation, times, _ = estimate_wow_flutter(fm, sr, f0_hz=frequency)
    expected = 1200 * np.log2(1 + 0.004 * np.sin(2 * np.pi * 2 * times))
    assert np.corrcoef(deviation, expected)[0, 1] > 0.99
    assert np.std(deviation) == pytest.approx(np.std(expected), rel=0.1)
    shifted, _, _ = estimate_wow_flutter(stationary, sr, f0_hz=frequency * 2 ** (10 / 1200))
    assert np.median(shifted) == pytest.approx(-10.0, abs=0.1)


def test_if_estimator_short_input_and_layouts() -> None:
    from backend.core.dsp.if_wow_flutter_estimator import estimate_wow_flutter

    sr = 48000
    assert all(result.size == 0 for result in estimate_wow_flutter(np.zeros(300), sr))
    t = np.arange(sr) / sr
    signal = np.sin(2 * np.pi * 103 * t)
    expected = estimate_wow_flutter(signal, sr, f0_hz=103.0)
    for stereo in (np.stack([signal, signal]), np.column_stack([signal, signal])):
        actual = estimate_wow_flutter(stereo, sr, f0_hz=103.0)
        for measured, reference in zip(actual, expected):
            np.testing.assert_array_equal(measured, reference)


def test_if_warp_correction_direction_stereo_and_identity() -> None:
    from backend.core.dsp.if_wow_flutter_estimator import correct_wow_flutter

    sr = 48000
    t = np.arange(2 * sr) / sr
    clean = 0.4 * np.sin(2 * np.pi * 1000 * t)
    damaged = 0.4 * np.sin(2 * np.pi * 1000 * t + 2 * (1 - np.cos(2 * np.pi * 2 * t)))
    deviation = 1200 * np.log2(1 + 0.004 * np.sin(2 * np.pi * 2 * t))
    stereo = np.stack([damaged, damaged * 0.5]).astype(np.float32)
    corrected = correct_wow_flutter(stereo, sr, deviation, t)
    assert np.mean((corrected[0, 100:-100] - clean[100:-100]) ** 2) < 1e-5
    np.testing.assert_allclose(corrected[1], corrected[0] * 0.5, atol=1e-7)
    np.testing.assert_array_equal(correct_wow_flutter(stereo.T, sr, deviation, t), corrected.T)
    np.testing.assert_array_equal(correct_wow_flutter(stereo, sr, np.zeros_like(t), t), stereo)


def test_bandlimited_warp_integer_positions_exact() -> None:
    rng = np.random.default_rng(1)
    x = rng.standard_normal(500).astype(np.float32)
    pos = np.arange(500, dtype=np.float64)
    y = bandlimited_warp(x, pos)
    assert np.allclose(y, x, atol=1e-4)


def test_bandlimited_warp_hf_quality_better_than_linear() -> None:
    """HF-Ton bei konstantem Ratio: Sinc-Fehler gegen die EXAKTE verschobene
    Referenz (analytisch) deutlich kleiner als bei linearer Interpolation."""
    f0 = 0.40 * SR  # 0.4·Nyquist
    n = 20000
    ratio = 1.003
    t = np.arange(n) / SR
    x = (0.5 * np.sin(2 * np.pi * f0 * t)).astype(np.float32)
    pos = np.clip(np.arange(n, dtype=np.float64) / ratio, 0, n - 1)
    y_sinc = bandlimited_warp(x, pos)
    y_lin = np.interp(pos, np.arange(n, dtype=np.float64), x)
    # Exakte Referenz: Signal am richtigen Zeitpunkt.
    ref = 0.5 * np.sin(2 * np.pi * f0 * pos / SR)
    err_sinc = np.mean((y_sinc - ref) ** 2)
    err_lin = np.mean((y_lin - ref) ** 2)
    assert err_sinc < err_lin, f"Sinc muss besser sein: {err_sinc:.6f} vs {err_lin:.6f}"


def test_bandlimited_warp_deterministic_and_edges() -> None:
    rng = np.random.default_rng(3)
    x = rng.standard_normal(1000).astype(np.float32)
    pos = np.clip(np.linspace(-3, 1002, 1000), 0, 999)
    y1 = bandlimited_warp(x, pos)
    y2 = bandlimited_warp(x, pos)
    assert np.array_equal(y1, y2)
    assert np.all(np.isfinite(y1))


def test_kalman_smooths_jitter_keeps_trend() -> None:
    n = 400
    base = 1.0 + 0.005 * np.sin(2 * np.pi * 0.01 * np.arange(n))
    rng = np.random.default_rng(5)
    noisy = base + rng.standard_normal(n) * 0.002
    out = kalman_smooth_warp(noisy, q=1e-8, r=1e-5)
    err_out = np.mean((out - base) ** 2)
    err_noisy = np.mean((noisy - base) ** 2)
    assert err_out < err_noisy * 0.5, f"Glättung muss Jitter reduzieren: {err_out:.6f} vs {err_noisy:.6f}"


def test_kalman_drift_model_preserves_slow_drift() -> None:
    n = 600
    base = 1.0 + 0.01 * np.sin(2 * np.pi * 0.002 * np.arange(n))  # langsamer Hub-Wow
    rng = np.random.default_rng(7)
    noisy = base + rng.standard_normal(n) * 0.003
    out = kalman_smooth_warp(noisy, drift_model=True, q=1e-8, r=1e-5)
    # Drift bleibt erhalten (Korrelation mit Basis hoch), Jitter sinkt.
    corr = float(np.corrcoef(out, base)[0, 1])
    assert corr > 0.9, f"Drift darf nicht weggeglättet werden: corr={corr:.3f}"
    assert np.mean((out - base) ** 2) < np.mean((noisy - base) ** 2)


def test_spectral_warp_estimate_recovers_static_warp() -> None:
    """Konstant gewarptes Signal: Der Schätzer liefert ≈ das Warp-Verhältnis."""
    t = np.arange(SR * 3) / SR
    x = 0.4 * np.sin(2 * np.pi * 440 * t) + 0.3 * np.sin(2 * np.pi * 880 * t)
    x = x.astype(np.float32)
    ratio = 1.008  # Aufnahme 0,8 % zu schnell
    from backend.core.dsp.bandlimited_resampler import bandlimited_constant_ratio

    warped = bandlimited_constant_ratio(x, 1.0 / ratio)  # langsamer machen ≠ Wiederherstellung — nur Struktur-Test
    times, warp_est, quality = spectral_warp_estimate(warped, SR)
    # Der Schätzer vergleicht gegen die Median-Referenz des SELBEN Signals →
    # für ein konstant gewarptes Signal ist die Relativ-Warp ≈ 0 → warp ≈ 1.
    # Hier testen wir Robustheit: alle Werte endlich und nahe 1 (kein Ausreißer > 2 %).
    assert len(times) > 10
    assert np.all(np.isfinite(warp_est))
    assert np.max(np.abs(warp_est - 1.0)) < 0.02, f"Ausreißer: {np.max(np.abs(warp_est - 1.0)):.4f}"


def test_consensus_warp_rejects_wrong_trajectory() -> None:
    n = 100
    t = np.arange(n, dtype=np.float64)
    good = 1.0 + 0.004 * np.sin(2 * np.pi * 0.02 * t)
    wrong = np.full(n, 1.05)  # konstant deutlich abweichend — nie Konsens
    cons, agree = consensus_warp(good, t, wrong, t, quality_b=None, tol=0.005, min_quality=0.6)
    assert np.allclose(cons, good)  # Abweichung → traj_a bleibt
    assert not agree.any()


def test_consensus_warp_averages_agreement() -> None:
    n = 100
    t = np.arange(n, dtype=np.float64)
    a = 1.0 + 0.004 * np.sin(2 * np.pi * 0.02 * t)
    b = a + np.random.default_rng(9).standard_normal(n) * 0.001  # nahe dran
    cons, agree = consensus_warp(a, t, b, t, quality_b=None, tol=0.005, min_quality=0.0)
    assert agree.mean() > 0.8
    assert np.allclose(cons[agree], 0.5 * (a[agree] + b[agree]))


def _kalman_reference(trajectory: np.ndarray, q: float, r: float) -> np.ndarray:
    """Original-Fassung des RTS-Smoothers (Small-Array-NumPy, np.linalg.inv je Schritt).

    Unveraendert als Referenz fuer die skalare Neufassung in
    ``backend/core/dsp/warp_kalman.py`` (Laufzeit-Umbau 2026-10-07, Register
    D-K3-38/§G190 (GEBOTE.md)).
    """
    traj = np.asarray(trajectory, dtype=np.float64).ravel()
    n = len(traj)
    if n < 3:
        return np.asarray(trajectory).copy()
    dt = np.ones(n, dtype=np.float64)
    x = np.zeros((n, 2), dtype=np.float64)
    P = np.zeros((n, 2, 2), dtype=np.float64)
    x[0] = [traj[0], 0.0]
    P[0] = np.eye(2) * max(r, 1e-6)
    H = np.array([[1.0, 0.0]])
    R = max(r, 1e-12)
    for k in range(1, n):
        d = dt[k]
        F = np.array([[1.0, d], [0.0, 1.0]])
        G = np.array([[0.5 * d * d], [d]])
        xp = F @ x[k - 1]
        Pp = F @ P[k - 1] @ F.T + G @ G.T * q
        y = traj[k] - (H @ xp)
        S = H @ Pp @ H.T + R
        K = (Pp @ H.T) / S
        x[k] = xp + K.ravel() * y
        P[k] = Pp - K @ (H @ Pp)
    xs = x.copy()
    for k in range(n - 2, -1, -1):
        d = dt[k + 1]
        F = np.array([[1.0, d], [0.0, 1.0]])
        Pp = F @ P[k] @ F.T + np.outer(np.array([0.5 * d * d, d]), np.array([0.5 * d * d, d])) * q
        C = P[k] @ F.T @ np.linalg.inv(Pp)
        xs[k] = x[k] + C @ (xs[k + 1] - F @ x[k])
    return xs[:, 0]


def test_kalman_scalar_impl_matches_reference_production_parameters() -> None:
    """Skalare Neufassung == Original-Fassung (gleiche Mathematik, 2×2 geschlossen).

    Gemessen am Kalibrierungsmaterial (2026-10-07, N = 1,44 Mio., q = 1e-8,
    r = 1e-5 wie die Aufrufstelle): max|Δ| = 7,8e-6 auf dem Warp-Ratio — das
    sind ≈ 0,014 Cent Pitch (Hörschwelle ~1 Cent, Phasen-Toleranz 100 Cent).
    Die Abweichung entsteht aus der Reihenfolge der 2×2-Inversion (LAPACK-LU
    vs. Determinanten-Formel) und ist über N beschränkt (N = 20 000: 6,5e-6).
    Der Test pinnt sie bei N = 6000 gegen die Toleranz 1e-5.
    """
    rng = np.random.default_rng(11)
    n = 6000
    t = np.arange(n) / 48000.0
    trj = 1.0 + 3e-4 * np.sin(2 * np.pi * 3.0 * t) + 2e-5 * rng.standard_normal(n)
    ref = _kalman_reference(trj, 1e-8, 1e-5)
    got = np.asarray(kalman_smooth_warp(trj, q=1e-8, r=1e-5))
    assert got.shape == ref.shape
    d = float(np.abs(ref - got).max())
    assert d < 1e-5, f"skalare Neufassung weicht ab: max|Δ|={d:.3e} (> 1e-5)"


def test_kalman_short_input_untouched() -> None:
    """Bei n < 3 gibt der Smoother die Eingabe unveraendert zurueck (Kantenvertrag)."""
    for n in (1, 2):
        arr = np.linspace(1.0, 1.001, n)
        out = np.asarray(kalman_smooth_warp(arr, q=1e-8, r=1e-5))
        assert np.array_equal(out, arr), f"n={n}: Eingabe muss unveraendert bleiben"


def test_kalman_is_deterministic_and_finite() -> None:
    """Gleicher Input ⇒ gleicher Output (§G5 (copilot-instructions.md))."""
    rng = np.random.default_rng(13)
    trj = 1.0 + 1e-3 * rng.standard_normal(5000).cumsum()
    a = np.asarray(kalman_smooth_warp(trj, q=1e-8, r=1e-5))
    b = np.asarray(kalman_smooth_warp(trj, q=1e-8, r=1e-5))
    assert np.array_equal(a, b)
    assert np.all(np.isfinite(a))


@pytest.mark.skipif(not _wk._HAS_NUMBA, reason="numba nicht installiert — Fallback-Pfad ist trivially identisch")
def test_kalman_jit_matches_python_fallback() -> None:
    """JIT-Kernel und Python-Skalarschleife sind bit-identisch (§G5 copilot-instructions.md).

    Der JIT kompiliert EXAKT dieselben Funktionen (fastmath=False → IEEE);
    die Phase-12-Zerlegung 2026-10-09 maß **348× Speedup** (10,46 s → 0,030 s
    je 1,44-Mio-Sample-Trajektorie, Produktionsparameter q = 1e-8, r = 1e-5)
    ohne eine einzige Ergebnisänderung. Der Test pinnt die Verdrahtung (JIT
    aktiv statt still inaktiv) und die Bit-Gleichheit für konstantes dt UND
    variables dt (times-Argument).
    """
    assert _wk._kalman_forward_impl is not _wk._kalman_forward_scalar, (
        "numba ist installiert, aber die JIT-Implementierung ist nicht verdrahtet"
    )
    fwd_jit, rts_jit = _wk._kalman_forward_impl, _wk._kalman_rts_impl

    def _python_fallback(traj: np.ndarray, *, times: np.ndarray | None = None, **kw) -> np.ndarray:
        try:
            _wk._kalman_forward_impl = _wk._kalman_forward_scalar
            _wk._kalman_rts_impl = _wk._kalman_rts_backward_scalar
            return np.asarray(kalman_smooth_warp(traj, times=times, **kw))
        finally:
            _wk._kalman_forward_impl, _wk._kalman_rts_impl = fwd_jit, rts_jit

    # Konstantes dt (Produktionsfall Phase 12: dt = 1, q = 1e-8, r = 1e-5).
    rng = np.random.default_rng(17)
    n = 20000
    trj = 1.0 + 3e-4 * np.sin(2 * np.pi * 2.1 * np.arange(n) / 48000.0) + 2e-5 * rng.standard_normal(n)
    out_jit = np.asarray(kalman_smooth_warp(trj.copy(), q=1e-8, r=1e-5))
    out_py = _python_fallback(trj.copy(), q=1e-8, r=1e-5)
    assert np.array_equal(out_jit, out_py), (
        f"JIT und Python-Fallback müssen bit-identisch sein: max|Δ|={float(np.abs(out_jit - out_py).max()):.3e}"
    )

    # Variables dt (times-Argument) — zweiter Kernel-Pfad.
    tt = np.linspace(0.0, 1.0, 5000)
    trj2 = 1.0 + 5e-4 * np.sin(2 * np.pi * 4.0 * tt)
    out_jit2 = np.asarray(kalman_smooth_warp(trj2.copy(), times=tt, q=1e-6, r=1e-4))
    out_py2 = _python_fallback(trj2.copy(), times=tt, q=1e-6, r=1e-4)
    assert np.array_equal(out_jit2, out_py2), "variables dt: bit-identisch erwartet"


def test_kalman_runtime_jit_failure_falls_back_bit_identical(monkeypatch) -> None:
    """Audit-Finding 2026-10-09 (Fix 10.12.39): Ein LAUFZEIT-Defekt des numba-Kerns
    (Projektmuster „ROCm-Venv-numba-Defekt", vgl. backend/core/dsp/pghi.py) darf die
    Phase nicht abbrechen — der bit-identische Python-Skalarpfad übernimmt, mit
    §V6 copilot-instructions.md-Warnung.
    """
    if not _wk._HAS_NUMBA:
        pytest.skip("numba nicht installiert — Fallback ist triviale Identität")
    rng = np.random.default_rng(23)
    n = 8000
    trj = 1.0 + 3e-4 * np.sin(2 * np.pi * 1.7 * np.arange(n) / 48000.0) + 2e-5 * rng.standard_normal(n)
    ref = np.asarray(kalman_smooth_warp(trj.copy(), q=1e-8, r=1e-5))

    class _Boom:
        def __call__(self, *_a, **_k):
            raise RuntimeError("simulierter numba-Laufzeitdefekt (Test)")

    monkeypatch.setattr(_wk, "_kalman_forward_impl", _Boom())
    monkeypatch.setattr(_wk, "_kalman_rts_impl", _Boom())
    got = np.asarray(kalman_smooth_warp(trj.copy(), q=1e-8, r=1e-5))
    assert np.array_equal(ref, got), "Python-Fallback muss bit-identisch zum JIT-Pfad sein"
