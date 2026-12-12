"""Unit-Tests für scripts/build_mushra_stimuli.py (P1-4-Vorbereitung).

Geprüft: Quellen-Gate (50-Byte-/Kurzdateien → leer), deterministischer Cut,
Tiefpass, LUFS-Abgleich (±0,5 LUFS, Peak-Deckel), pegelgleiche Anker,
End-to-End-Build mit synthetischen Szenarien (Status „aurik_leer“,
Manifest-SHA, Reproduzierbarkeit — §G5 (GEBOTE.md)).
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

_SPEC = importlib.util.spec_from_file_location("mushra_builder", "scripts/build_mushra_stimuli.py")
mushra = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(mushra)


def _write_wav(path: Path, x: np.ndarray, sr: int) -> None:
    import soundfile as sf

    sf.write(str(path), x.astype(np.float32), sr)


def _tone(sr: int, seconds: float, freq: float = 440.0) -> np.ndarray:
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False, dtype=np.float32)
    return (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_load_mono_48k_rejects_tiny_files(tmp_path: Path) -> None:
    tiny = tmp_path / "tiny.wav"
    _write_wav(tiny, np.zeros(2, dtype=np.float32), 48000)  # 50-Byte-Export-Äquivalent
    assert mushra._load_mono_48k(tiny) is None
    assert mushra._load_mono_48k(tmp_path / "fehlt.wav") is None


def test_load_mono_48k_resamples(tmp_path: Path) -> None:
    wav = tmp_path / "x.wav"
    _write_wav(wav, _tone(44100, 2.0), 44100)
    out = mushra._load_mono_48k(wav)
    assert out is not None
    assert abs(len(out) - 2.0 * 48000) < 3


def test_cut_energetic_deterministic_and_bounded() -> None:
    rng = np.random.RandomState(0)
    x = rng.randn(30 * 48000).astype(np.float32) * 0.05
    a = x[mushra._paired_window(x, 10.0)]
    b = x[mushra._paired_window(x, 10.0)]
    assert len(a) == 10 * 48000
    assert np.array_equal(a, b)
    short = _tone(48000, 1.0)
    assert len(short[mushra._paired_window(short, 10.0)]) == len(short)
    almost = x[:100800]
    assert len(almost[mushra._paired_window(almost, 2.0)]) == 96000


def test_low_anchor_meets_bs1534_frequency_response() -> None:
    impulse = np.zeros(48000)
    impulse[24000] = 1.0
    response = np.abs(np.fft.rfft(mushra._anchor_lowpass(impulse, 3500.0)))
    assert np.max(np.abs(20 * np.log10(response[:3501]))) <= 0.1
    assert response[4000] <= 10 ** (-25 / 20)
    assert response[4500] <= 10 ** (-50 / 20)


def test_gain_to_lufs_within_tolerance() -> None:
    rng = np.random.RandomState(2)
    x = rng.randn(4 * 48000).astype(np.float32) * 0.02
    out, achieved = mushra._gain_to_lufs(x, -23.0)
    assert abs(achieved - (-23.0)) < 0.5
    assert float(np.max(np.abs(out))) <= 0.99


def test_build_study_end_to_end(tmp_path: Path) -> None:
    """2 synthetische Szenarien: eins ok, eins mit leerem Aurik — deterministisch."""
    import soundfile as sf

    in_a = tmp_path / "in_a.wav"
    in_b = tmp_path / "in_b.wav"
    aur_a = tmp_path / "aur_a.wav"
    aur_b = tmp_path / "aur_b.wav"  # leer (50-Byte-Äquivalent)
    rng = np.random.RandomState(42)
    _write_wav(in_a, (rng.randn(4 * 48000) * 0.02).astype(np.float32), 48000)
    _write_wav(in_b, (rng.randn(4 * 48000) * 0.02).astype(np.float32), 48000)
    _write_wav(aur_a, (rng.randn(4 * 48000) * 0.01).astype(np.float32), 48000)
    _write_wav(aur_b, np.zeros(2, dtype=np.float32), 48000)

    scenarios = [("s_ok", str(in_a), str(aur_a)), ("s_leer", str(in_b), str(aur_b))]
    out = tmp_path / "study"
    m1 = mushra.build_study(out, seed=42, duration_s=2.0, scenarios=scenarios)
    m2 = mushra.build_study(out, seed=42, duration_s=2.0, scenarios=scenarios)

    assert m1["scenarios"][0]["status"] == "ok"
    assert m1["scenarios"][1]["status"] == "aurik_leer"
    assert [s["condition"] for s in m1["scenarios"][0]["stimuli"]] == [
        "reference",
        "low_anchor",
        "mid_anchor",
        "aurik",
    ]  # BS.1534-3: beide Anker
    assert len(m1["scenarios"][1]["stimuli"]) == 3

    # LUFS-Abgleich: reference definiert das Ziel; aurik liegt im Toleranzband.
    ref_lufs = m1["scenarios"][0]["stimuli"][0]["integrated_lufs"]
    aur_lufs = m1["scenarios"][0]["stimuli"][3]["integrated_lufs"]
    mid_lufs = m1["scenarios"][0]["stimuli"][2]["integrated_lufs"]
    assert abs(mid_lufs - ref_lufs) < 0.6
    anchor_lufs = m1["scenarios"][0]["stimuli"][1]["integrated_lufs"]
    assert abs(aur_lufs - ref_lufs) < 0.6
    assert abs(anchor_lufs - ref_lufs) <= 0.5
    assert m1["release_evidence"] is False

    # Determinismus: identische SHA-Einträge über zwei Läufe (§G5 (GEBOTE.md)).
    h1 = [s["sha256"] for sc in m1["scenarios"] for s in sc["stimuli"]]
    h2 = [s["sha256"] for sc in m2["scenarios"] for s in sc["stimuli"]]
    assert h1 == h2

    # Manifest liegt als JSON vor und Stimuli-Dateien existieren.
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    for sc in manifest["scenarios"]:
        for stim in sc["stimuli"]:
            p = out / stim["path"]
            assert p.is_file()
            assert sf.info(str(p)).samplerate == 48000


def test_build_keeps_reference_window_when_candidate_energy_moves(tmp_path: Path) -> None:
    import soundfile as sf

    sr = 48000
    ref = _tone(sr, 9.0)
    candidate = ref.copy()
    ref[2 * sr : 3 * sr] *= 2
    candidate[5 * sr : 6 * sr] = _tone(sr, 1, 2000) * 2
    a, b = tmp_path / "input.wav", tmp_path / "candidate.wav"
    _write_wav(a, ref, sr)
    _write_wav(b, candidate, sr)
    conditions = [("pair", str(a), str(b))]
    out = tmp_path / "study"
    entry = mushra.build_study(out, duration_s=1, scenarios=conditions)["scenarios"][0]
    actual, _ = sf.read(out / "pair/aurik.wav")
    assert entry["start_sample_48k"] == 2 * sr
    assert np.argmax(abs(np.fft.rfft(actual))) == 440

    _write_wav(b, candidate[:sr], sr)
    entry = mushra.build_study(out, duration_s=1, scenarios=conditions)["scenarios"][0]
    assert entry["status"] == "aurik_zu_kurz"
    assert "aurik" not in entry["presentation_order"]
    assert all(stim["condition"] != "aurik" for stim in entry["stimuli"])
