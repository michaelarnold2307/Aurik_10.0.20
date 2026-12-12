"""Unit-Tests: DiffusionInpaintingPhase._compute_inpainting_profile() (§2.56)."""

import numpy as np
import pytest

from backend.core.phases.phase_55_diffusion_inpainting import DiffusionInpaintingPhase


def _profile(material: str, qm: str = "balanced", rest: float = 50.0) -> dict:
    return DiffusionInpaintingPhase._compute_inpainting_profile(material, qm, rest)


@pytest.mark.unit
def test_analog_uses_higher_min_gap_than_digital():
    wax = _profile("wax_cylinder")
    cd = _profile("cd_digital")
    assert wax["min_gap_ms"] > cd["min_gap_ms"]


def test_quality_mode_relaxes_gate_and_extends_budget():
    base = _profile("tape", "balanced", 60.0)
    quality = _profile("tape", "quality", 60.0)
    assert quality["min_gap_ms"] < base["min_gap_ms"]
    assert quality["wall_budget_seconds"] > base["wall_budget_seconds"]


def test_fast_mode_tightens_runtime_budget():
    base = _profile("tape", "balanced", 60.0)
    fast = _profile("tape", "fast", 60.0)
    assert fast["min_gap_ms"] > base["min_gap_ms"]
    assert fast["wall_budget_seconds"] < base["wall_budget_seconds"]


def test_profile_bounds():
    p = _profile("unknown", "maximum", 10.0)
    assert 8.0 <= p["min_gap_ms"] <= 80.0
    assert 40.0 <= p["wall_budget_seconds"] <= 240.0


def test_gapwise_janssen_reconstructs_harmonics_without_reference_leak():
    from backend.core.dsp.adaptive_ar_prediction_burg import janssen_fill_gap

    sr = 48000
    t = np.arange(sr // 5) / sr
    clean = sum(0.2 / harmonic * np.sin(2 * np.pi * 440 * harmonic * t) for harmonic in (1, 2, 3))
    start, end = 3600, 4560
    damaged = clean.copy()
    damaged[start:end] = 0.0
    result = janssen_fill_gap(damaged, start, end, order=32, ctx=2048)
    contaminated = damaged.copy()
    contaminated[start:end] = np.nan
    np.testing.assert_array_equal(janssen_fill_gap(contaminated, start, end, order=32, ctx=2048), result)
    np.testing.assert_array_equal(result[:start], clean[:start])
    np.testing.assert_array_equal(result[end:], clean[end:])
    assert np.mean((result[start:end] - clean[start:end]) ** 2) < 0.25 * np.mean(clean[start:end] ** 2)


def test_gapwise_janssen_solve_matches_dense_least_squares(monkeypatch):
    from scipy.linalg import convolution_matrix

    from backend.core.dsp import adaptive_ar_prediction_burg as ar

    signal = np.random.default_rng(42).standard_normal(80)
    start, end = 30, 40
    coefficients = np.array([1.0, -0.8, 0.2])
    monkeypatch.setattr(ar, "burg_ar_coefficients", lambda *_: coefficients[1:])
    result = ar.janssen_fill_gap(signal, start, end, order=2, ctx=80, iterations=1)
    known = signal.copy()
    known[start:end] = 0.0
    operator = convolution_matrix(coefficients, len(signal), mode="full")
    expected = np.linalg.lstsq(operator[:, start:end], -(operator @ known), rcond=None)[0]
    np.testing.assert_allclose(result[start:end], expected, rtol=1e-10, atol=1e-12)


def test_process_metadata_contains_inpainting_profile(monkeypatch):
    phase = DiffusionInpaintingPhase()
    audio = np.zeros(2048, dtype=np.float32)

    monkeypatch.setattr(
        "backend.core.phases.phase_55_diffusion_inpainting._detect_gaps",
        lambda *_args, **_kwargs: [],
    )

    result = phase.process(
        audio,
        sample_rate=48000,
        quality_mode="quality",
        restorability_score=35.0,
        material_type="tape",
        strength=0.5,
    )

    assert result.success
    assert "inpainting_profile" in result.metadata
    assert "min_gap_ms" in result.metadata
    assert "wall_budget_seconds" in result.metadata


def test_s1_and_s4_never_expose_clean_gap_to_candidate(monkeypatch):
    from backend.core.phases import phase_55_diffusion_inpainting as phase55
    from scripts import benchmark_vocal_inpaint_baseline as s1
    from scripts import validate_vocal_inpaint_s4 as s4

    clean = np.full(1000, 0.25, dtype=np.float32)

    def copy_only(audio, start, end, sr):
        return audio[start:end]

    score, _ = s1._cascade_arm(copy_only, clean, 100, 200, 200 / 48)
    monkeypatch.setattr(phase55, "_try_cqtdiff_plus_plugin", copy_only)
    fill, _ = s4._kaskade_fill(clean, 100, 200)
    assert score == 0.0  # bloßes Kopieren darf nur Stille rekonstruieren
    assert not np.any(fill)
    assert np.all(clean == 0.25)


def test_short_gap_probe_hides_gap_from_all_q11_arms(monkeypatch):
    """Q11-Pfad (8–300 ms): jeder Arm sieht in der Lücke Nullen; Kopieren erzielt 0 dB, nie das Original."""
    import json
    from pathlib import Path

    from backend.core.dsp import adaptive_ar_prediction_burg as burg
    from backend.core.phases import phase_55_diffusion_inpainting as phase55
    from plugins import flow_audio_sota as flow_mod
    from scripts import beleg_identity
    from scripts import benchmark_vocal_inpaint_baseline as s1

    sr = 1000
    clean = np.random.default_rng(7).standard_normal(sr).astype(np.float32)
    start = 200
    seen = {"burg": [], "dsp": [], "flow": []}

    def burg_copy(audio, s, e, order=None, ctx=None):
        seen["burg"].append(audio[s:e].copy())
        return audio.copy()  # Kopier-Arm: Kontrollregionen identisch, Lücke bleibt Null

    def dsp_copy(audio, s, e, *args, **kwargs):
        seen["dsp"].append(audio[s:e].copy())
        return audio[s:e].copy()  # Kopier-Arm: Lücke bleibt Null

    class FlowCopy:
        def inpaint(self, audio, s, e, sr_):
            seen["flow"].append(audio[s:e].copy())
            return audio.copy()

    monkeypatch.setattr(burg, "ar_fill_gap", burg_copy)
    monkeypatch.setattr(phase55, "_inpaint_gap_dsp", dsp_copy)
    monkeypatch.setattr(phase55, "_adaptive_steps", lambda gap_ms: 50)
    monkeypatch.setattr(flow_mod, "FlowAudioModel", lambda: FlowCopy())
    monkeypatch.setattr(
        beleg_identity,
        "beleg_meta",
        lambda name, version="": {
            "schema": name,
            "version": version,
            "build": {"commit": "unit-test", "dirty": False},
        },
    )
    monkeypatch.setattr(s1, "_TARGET_SR", sr)
    monkeypatch.setattr(s1, "_load_vocals", lambda *_: clean)
    monkeypatch.setattr(s1, "_pick_gap_positions", lambda *_: [start])

    report = s1.short_gap_probe([Path("fake_track")], 1, 42)
    rows = {row["ms"]: row for row in report["rows"]}
    assert list(rows) == [8, 20, 50, 80, 150, 300]
    for arm in ("burg", "dsp", "flow"):
        assert seen[arm], f"Arm {arm} wurde nie aufgerufen"
        for view in seen[arm]:
            assert not np.any(view), f"Arm {arm} sah saubere Samples in der Lücke"
    # Identitätszeuge: bloßes Kopieren darf nur Stille rekonstruieren (0 dB), nie das Original.
    for ms_key in (8, 20, 50, 80, 150, 300):
        row = rows[ms_key]
        assert row["burg_ar_db"] == 0.0
        assert row["dsp_50_db"] == 0.0
        assert row["dsp_adaptive_db"] == 0.0
        assert row["flow_audio_db"] == 0.0
        assert row["flow_control_max"] == 0.0
    json.dumps(report, allow_nan=False)


def test_dsp_emergency_budget_reaches_solver(monkeypatch):
    from backend.core.phases import phase_55_diffusion_inpainting as phase55

    calls = []

    def fill(audio, start, end, sample_rate=48000, n_steps=50):
        calls.append((sample_rate, n_steps))
        return audio[start:end].copy()

    monkeypatch.setattr(phase55, "_is_ml_thrashing", lambda: True)
    monkeypatch.setattr("backend.core.dsp.audibility_gate.defect_audibility", lambda *a, **k: {"skippable": False})
    monkeypatch.setattr(phase55, "_inpaint_gap_dsp", fill)
    phase55._process_channel(np.ones(24000, dtype=np.float32) * 0.2, 48000, 20, precomputed_gaps=[(8000, 12000)])
    assert calls == [(48000, 50)]


def test_s1_report_distinguishes_unavailable_arms_from_silence(tmp_path, monkeypatch):
    import json
    import sys

    from backend.core.phases import phase_55_diffusion_inpainting as phase55
    from plugins import diffwave_plugin
    from scripts import benchmark_vocal_inpaint_baseline as s1

    track = tmp_path / "titel"
    track.mkdir()
    (track / "vocals.wav").touch()
    monkeypatch.setattr(s1, "_MUSDB", tmp_path)
    monkeypatch.setattr(s1, "_REPORT_DIR", tmp_path)
    monkeypatch.setattr(s1, "_TARGET_SR", 100)
    monkeypatch.setattr(s1, "_load_vocals", lambda *_: np.ones(300, dtype=np.float32))
    monkeypatch.setattr(s1, "_pick_gap_positions", lambda *_: [100])
    for arm in ("_try_cqtdiff_plus_plugin", "_try_consistency_model_inpainting", "_try_dac_token_inpainting"):
        monkeypatch.setattr(phase55, arm, lambda *_: None)
    monkeypatch.setattr(phase55, "_inpaint_gap_dsp", lambda audio, start, end, sr: audio[start:end])

    def diffwave(audio, start, end, sr, n_steps):
        assert not np.any(audio[start:end])
        return None

    monkeypatch.setattr(diffwave_plugin, "inpaint", diffwave)
    monkeypatch.setattr(sys, "argv", ["s1", "--tracks", "1"])
    assert s1.main() == 0
    data = json.loads(next(tmp_path.glob("*_vocal_inpaint_baseline.json")).read_bytes())
    gap = data["tracks"][0]["gaps"][0]
    assert gap["sdr_dsp_db"] == 0 and gap["sdr_diffwave_db"] is None and gap["sdr_gacela_db"] is None
    assert data["summary"]["n_diffwave"] == 0 and data["summary"]["diffwave_minus_dsp_mean_db"] is None
    json.dumps(data, allow_nan=False)


@pytest.mark.parametrize("defect", ["skip_witness", "missing_embedding", "early_nondeterminism"])
def test_s4_rejects_incomplete_per_gap_evidence(tmp_path, monkeypatch, defect):
    import json
    import sys

    from plugins import resemblyzer_plugin
    from scripts import validate_vocal_inpaint_s4 as s4

    (tmp_path / "track").mkdir()
    (tmp_path / "track/vocals.wav").touch()
    monkeypatch.setattr(s4, "_MUSDB", tmp_path)
    monkeypatch.setattr(s4, "_REPORT_DIR", tmp_path)
    monkeypatch.setattr(s4, "_TARGET_SR", 100)
    monkeypatch.setattr(s4, "_load_vocals", lambda *_: np.ones(300, dtype=np.float32))
    monkeypatch.setattr(s4, "_pick_gap_positions", lambda *_: [50, 180])
    n = 0

    def fill(_, p, length):
        nonlocal n
        n += 1
        return np.full(length, 0.5 if defect == "early_nondeterminism" and n == 2 else 0.9), "test_arm"

    monkeypatch.setattr(s4, "_kaskade_fill", fill)
    monkeypatch.setattr(
        resemblyzer_plugin, "ResemblyzerPlugin", lambda: type("R", (), {"available": True, "embed": 1})()
    )
    witness = iter([None if defect == "missing_embedding" else 1.0, 1.0])
    monkeypatch.setattr(s4, "_witness", lambda *_: next(witness))
    monkeypatch.setattr(sys, "argv", ["s4", "--tracks", "1"] + (["--skip-witness"] if defect == "skip_witness" else []))
    assert s4.main() == 1
    report = json.loads(next(tmp_path.glob("*_vocal_inpaint_s4.json")).read_text())
    assert report["summary"]["verdict"] == "S4-NICHT-BESTANDEN"
