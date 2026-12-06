"""Regression-Pins für ``scripts/wohlklang_ordnungs_sweep.lade_wav``.

Befund 2026-12-01 (§F-Kollaps): Die frühere Inline-Ladelogik des Sweeps
konvertierte int16-Rohwerte VOR der Skalen-Prüfung nach float32
(``np.asarray(roh[1], np.float32)``) — der Folge-Check
``d.dtype != np.float32`` war danach immer False, die /32768-Normierung
lief nie. Die Pipeline bekam ein ±32000-Signal, jede Probe galt als
Clipping (Schwelle 0.99), der ReparaturDenker interpolierte das GESAMTE
Signal zu Rampen (Dekorrelation rms 0.55, peak 1.0) → Voll-Rollbacks
und für die Hör-Instanz verzerrte Kandidaten.

Diese Tests pinnten die Defektklasse (analog zum Generator-Pin in
``test_wo_ordnung_hoerpaare.py``): Integer-Samples werden VOR der
float32-Konvertierung auf ±1 normiert; float32 bleibt Pass-Through;
Stereo bleibt channels-first erhalten; das Fenster schneidet aus der Mitte.
"""

from __future__ import annotations

import json
import sys
from hashlib import sha256
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf
from scipy.io import wavfile

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts import wohlklang_system_gate as system_gate
from scripts.wohlklang_ordnungs_sweep import lade_wav


@pytest.fixture()
def _schreibe_wav(tmp_path):
    def _schreibe(daten, sr=48000):
        pfad = tmp_path / "t.wav"
        wavfile.write(str(pfad), sr, np.asarray(daten))
        return pfad

    return _schreibe


def test_int16_wird_vor_konvertierung_normiert(_schreibe_wav):
    roh = np.array([0, 16384, -16384, 32767, -32768], dtype=np.int16)
    pfad = _schreibe_wav(roh)
    sr, d = lade_wav(pfad)
    assert sr == 48000
    assert d.dtype == np.float32
    assert np.allclose(d, roh.astype(np.float64) / 32768.0, atol=1e-6)
    assert float(np.abs(d).max()) > 0.5  # Skala wirklich normiert, nicht geclippt


def test_int32_wird_auf_fp32_normiert(_schreibe_wav):
    roh = np.array([0, 1073741824], dtype=np.int32)
    pfad = _schreibe_wav(roh)
    _, d = lade_wav(pfad)
    assert np.allclose(d, [0.0, 0.5], atol=1e-6)


def test_float32_bleibt_pass_through(_schreibe_wav):
    roh = np.array([0.0, 0.5, -0.25], dtype=np.float32)
    pfad = _schreibe_wav(roh)
    _, d = lade_wav(pfad)
    assert np.allclose(d, roh, atol=1e-6)


def test_stereo_bleibt_channels_first(_schreibe_wav):
    roh = np.array([[16384, 16384], [0, 0]], dtype=np.int16)
    pfad = _schreibe_wav(roh)
    _, d = lade_wav(pfad)
    assert d.shape == (2, 2)
    np.testing.assert_array_equal(d, [[0.5, 0.0], [0.5, 0.0]])


def test_fenster_schneidet_aus_der_mitte(_schreibe_wav):
    roh = (np.arange(48000 * 2, dtype=np.int64) % 30000).astype(np.int16)
    pfad = _schreibe_wav(roh, sr=48000)
    _, d = lade_wav(pfad, fenster_s=1.0)
    assert len(d) == 48000
    start = (len(roh) - 48000) // 2
    assert np.allclose(d, roh[start : start + 48000].astype(np.float64) / 32768.0, atol=1e-6)


def _source_entry(name, damage_hash, source_hash):
    return {
        "stamm": system_gate.recording_title(name),
        "source_sha256": source_hash,
        "clean_pcm_sha256": source_hash,
        "schaden_sha256": damage_hash,
        "source_sample_rate": 44100,
        "source_frames": 512,
        "source_start_frame": 0,
        "sample_rate": 44100,
        "frames": 512,
        "channels": 1,
    }


def _manifest(titles=None):
    from backend.core.version import AURIK_VERSION

    titles = titles or [f"probe_{index:02}.wav" for index in range(10)]
    sources = {title: sha256(title.encode()).hexdigest() for title in titles}
    return {
        "schema": system_gate.SWEEP_SCHEMA,
        "titles": titles,
        "recording_titles": [system_gate.recording_title(title) for title in titles],
        "sources": sources,
        "source_evidence": {
            title: _source_entry(title, sources[title], sha256(f"clean:{title}".encode()).hexdigest())
            for title in titles
        },
        "corpus_sha256": "c" * 64,
        "aurik_version": AURIK_VERSION,
        "requested_pairs": len(titles),
        "seed": 42,
        "window_seconds": 0.0,
    }


def _measured_row(**changes):
    row = {
        "stamm": "probe_00.wav",
        "wohlklang_ordnung": {"status": "PASS", "violations": []},
        "wohlklang_ordnung_enforcement": {},
        "violiert": False,
        "voll_rollback": False,
        "input_frames": 512,
        "input_channels": 1,
    }
    row.update(changes)
    return row


@pytest.mark.parametrize("content", [None, "", "\n", "{}\n", "[]\n", "{broken"])
def test_system_gate_rejects_missing_or_unmeasured_evidence(tmp_path, monkeypatch, content):
    monkeypatch.setattr(system_gate, "_REPORT_DIR", tmp_path)
    if content is not None:
        (tmp_path / "2026-12-06_wohlklang_ordnungs_sweep.jsonl").write_text(content, encoding="utf-8")
    assert system_gate.main() != 0


@pytest.mark.parametrize(
    ("manifest", "rows"),
    [
        (_manifest(["probe.wav", "missing.wav"]), [_measured_row()]),
        ({**_manifest(), "aurik_version": "0.0.0"}, [_measured_row()]),
        ({**_manifest(), "window_seconds": 10.0}, [_measured_row()]),
        (_manifest(), [_measured_row(), _measured_row()]),
        (_manifest(), [_measured_row(wohlklang_ordnung={})]),
        (_manifest(), [_measured_row(violiert="false")]),
        (_manifest(), [_measured_row(wohlklang_ordnung={"status": "VIOLATION"})]),
        (
            _manifest(),
            [_measured_row(wohlklang_ordnung_enforcement={"applied": True, "residual_violations": 1})],
        ),
    ],
)
def test_system_gate_rejects_incomplete_or_contradictory_sweeps(tmp_path, monkeypatch, manifest, rows):
    monkeypatch.setattr(system_gate, "_REPORT_DIR", tmp_path)
    report = tmp_path / "2026-12-06_wohlklang_ordnungs_sweep.jsonl"
    report.write_text("\n".join(json.dumps(row) for row in [manifest, *rows]) + "\n", encoding="utf-8")
    assert system_gate.main() != 0


def test_system_gate_rejects_fewer_than_ten_measured_titles(tmp_path, monkeypatch):
    monkeypatch.setattr(system_gate, "_REPORT_DIR", tmp_path)
    manifest = _manifest(["probe.wav"])
    report = tmp_path / "2026-12-06_wohlklang_ordnungs_sweep.jsonl"
    report.write_text(
        json.dumps(manifest) + "\n" + json.dumps(_measured_row(stamm="probe.wav")) + "\n", encoding="utf-8"
    )
    assert system_gate.main() != 0


def test_system_gate_rejects_multiple_variants_of_one_recording(tmp_path, monkeypatch):
    monkeypatch.setattr(system_gate, "_REPORT_DIR", tmp_path)
    titles = [f"Artist - Song (defect_{index}).wav" for index in range(10)]
    manifest = _manifest(titles)
    report = tmp_path / "2026-12-06_wohlklang_ordnungs_sweep.jsonl"
    report.write_text(
        json.dumps(manifest) + "\n" + "\n".join(json.dumps(_measured_row(stamm=title)) for title in titles) + "\n",
        encoding="utf-8",
    )
    assert system_gate.main() != 0


def test_system_gate_accepts_complete_measured_sweep(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(system_gate, "_REPORT_DIR", tmp_path)
    report = tmp_path / "2026-12-06_wohlklang_ordnungs_sweep.jsonl"
    manifest = _manifest()
    rows = [_measured_row(stamm=title) for title in manifest["titles"]]
    report.write_text("\n".join(json.dumps(row) for row in [manifest, *rows]) + "\n", encoding="utf-8")
    assert system_gate.main() == 0
    output = capsys.readouterr().out
    assert "10 gemessene Titel" in output
    assert "keine Gesamtfreigabe" in output


def test_newer_incomplete_sweep_cannot_fall_back_to_previous_pass(tmp_path, monkeypatch):
    monkeypatch.setattr(system_gate, "_REPORT_DIR", tmp_path)
    complete = tmp_path / "2026-12-05_wohlklang_ordnungs_sweep.jsonl"
    manifest = _manifest()
    complete.write_text(
        "\n".join(json.dumps(row) for row in [manifest, *[_measured_row(stamm=t) for t in manifest["titles"]]]) + "\n",
        encoding="utf-8",
    )
    assert system_gate.main() == 0
    (tmp_path / "2026-12-06_wohlklang_ordnungs_sweep.jsonl").write_text("", encoding="utf-8")
    assert system_gate.main() != 0


@pytest.mark.parametrize(
    ("applied", "action", "blend", "residual", "expected"),
    [
        (True, "REWEIGHT", 1.0, 0, (False, False)),
        (True, "CAP", 0.5, 1, (True, False)),
        (True, "CAP", 0.0, 0, (False, True)),
        (True, "ROLLBACK", 0.0, 0, (False, True)),
        (False, "ROLLBACK", 0.0, 1, (True, False)),
    ],
)
def test_enforcement_counts_delivered_state_not_unapplied_proposal(applied, action, blend, residual, expected):
    order = {"status": "VIOLATION", "violations": [{"improving_goal": "brillanz", "at_cost_of": "natuerlichkeit"}]}
    enforcement = {"applied": applied, "action": action, "blend_factor": blend, "residual_violations": residual}
    assert system_gate.measured_order_state(order, enforcement) == expected


@pytest.fixture
def sweep_run(tmp_path, monkeypatch):
    from scripts import wohlklang_ordnungs_sweep as sweep

    sources = tmp_path / "sources"
    sources.mkdir()
    clean = tmp_path / "clean"
    clean.mkdir()
    for index in range(10):
        audio = np.arange(512, dtype=np.int16) + index * 7
        wavfile.write(clean / f"damage_{index}.wav", 44100, audio)
        wavfile.write(sources / f"damage_{index}.wav", 44100, audio + 1)
    wavfile.write(sources / "damage_0_restauriert.wav", 44100, np.ones(512, dtype=np.int16))
    wavfile.write(sources / "damage_0_original.wav", 44100, np.ones(512, dtype=np.int16))
    report = tmp_path / "2026-12-06_wohlklang_ordnungs_sweep.jsonl"
    result = SimpleNamespace(metadata=_measured_row(), material="digital")
    denker = SimpleNamespace(denke=Mock(return_value=result))
    pre_analysis = Mock(return_value=object())
    bridge = ModuleType("backend.api.bridge")
    bridge.get_aurik_denker_instance = lambda: denker
    bridge.normalize_user_mode = lambda mode: mode
    bridge.run_pre_analysis = pre_analysis
    bootstrap = ModuleType("backend.core.librosa_bootstrap")
    bootstrap.ensure_librosa_ready = lambda: None
    monkeypatch.setitem(sys.modules, "backend.api.bridge", bridge)
    monkeypatch.setitem(sys.modules, "backend.core.librosa_bootstrap", bootstrap)
    monkeypatch.setattr(system_gate, "_REPORT_DIR", tmp_path)

    def write_manifest():
        songs = []
        for path in sweep._schadens_eingaenge(sources, set()):
            source = clean / f"{system_gate.recording_title(path.name)}.wav"
            entry = _source_entry(
                path.name, sha256(path.read_bytes()).hexdigest(), sha256(source.read_bytes()).hexdigest()
            )
            info = sf.info(str(path))
            entry.update(
                quelle=str(source),
                schaden=str(path),
                frames=info.frames,
                sample_rate=info.samplerate,
                channels=info.channels,
            )
            songs.append(entry)
        (sources / "schadens_manifest.json").write_text(
            json.dumps({"schema": system_gate.CORPUS_SCHEMA, "sekunden": 0.0, "songs": songs}),
            encoding="utf-8",
        )

    write_manifest()
    args = ["--verzeichnis", str(sources), "--ausgang", str(report), "--paare", "10"]
    return SimpleNamespace(
        sweep=sweep,
        args=args,
        denker=denker,
        pre_analysis=pre_analysis,
        result=result,
        report=report,
        sources=sources,
        write_manifest=write_manifest,
    )


def test_sweep_failure_remains_open_and_resume_retries_only_missing_title(sweep_run):
    run = sweep_run
    call_count = 0

    def fail_one_title(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise RuntimeError("simulated processing failure")
        return run.result

    run.denker.denke.side_effect = fail_one_title
    assert run.sweep.main(run.args) != 0
    manifest, rows = system_gate.read_sweep_evidence(run.report)
    assert len(manifest["titles"]) == 10 and len(rows) == 9
    assert all(not name.endswith(("_restauriert.wav", "_original.wav")) for name in manifest["titles"])
    assert system_gate.main() != 0

    run.denker.denke.side_effect = None
    assert run.sweep.main(run.args) == 0
    assert run.denker.denke.call_count == 11
    assert len(system_gate.read_sweep_evidence(run.report)[1]) == 10
    assert system_gate.main() == 0
    for call in run.pre_analysis.call_args_list:
        assert call.kwargs["sr_native"] == 44100
        assert "audio_48k" not in call.kwargs


def test_sweep_unmeasured_metadata_is_not_completed(sweep_run):
    run = sweep_run
    run.denker.denke.return_value = SimpleNamespace(metadata={})
    assert run.sweep.main(run.args) != 0
    assert not system_gate.read_sweep_evidence(run.report)[1]
    assert system_gate.main() != 0


def test_sweep_resume_keeps_previous_violations(sweep_run):
    run = sweep_run
    run.result.metadata = _measured_row(
        wohlklang_ordnung={"status": "VIOLATION", "violations": [{"at_cost_of": "natuerlichkeit"}]},
        violiert=True,
    )
    assert run.sweep.main(run.args) != 0
    assert run.sweep.main(run.args) != 0
    assert run.denker.denke.call_count == 10
    assert system_gate.main() != 0


def test_sweep_resume_rejects_changed_source(sweep_run):
    run = sweep_run
    assert run.sweep.main(run.args) == 0
    wavfile.write(run.sources / "damage_0.wav", 44100, np.ones(512, dtype=np.int16))
    assert run.sweep.main(run.args) != 0
    assert run.denker.denke.call_count == 10


def test_sweep_resume_does_not_skip_corrupt_rows(sweep_run):
    run = sweep_run
    run.report.write_text("{invalid", encoding="utf-8")
    assert run.sweep.main(run.args) != 0
    assert run.report.read_text(encoding="utf-8") == "{invalid"
    run.denker.denke.assert_not_called()


def test_sweep_selects_only_degraded_inputs(sweep_run):
    eligible = sweep_run.sweep._schadens_eingaenge(sweep_run.sources, set())
    names = {path.name for path in eligible}
    assert len(names) == 10
    assert "damage_0_restauriert.wav" not in names
    assert "damage_0_original.wav" not in names


def test_sweep_selects_only_one_variant_per_recording(sweep_run):
    run = sweep_run
    wavfile.write(run.sources / "damage_0 (clicks).wav", 44100, np.ones(512, dtype=np.int16))
    run.write_manifest()
    assert run.sweep.main(run.args) == 0
    manifest, rows = system_gate.read_sweep_evidence(run.report)
    assert len(rows) == 10
    assert len(set(manifest["recording_titles"])) == 10
    assert manifest["recording_titles"].count("damage_0") == 1


def test_empty_sweep_cannot_succeed(tmp_path, caplog):
    from scripts import wohlklang_ordnungs_sweep as sweep

    report = tmp_path / "result.jsonl"
    assert sweep.main(["--verzeichnis", str(tmp_path), "--ausgang", str(report)]) != 0
    assert not report.exists()
    assert "keine passenden WAV-Titel" in caplog.text


def test_sweep_requires_distinct_recordings_before_creating_evidence(tmp_path, caplog):
    from scripts import wohlklang_ordnungs_sweep as sweep

    sources = tmp_path / "sources"
    sources.mkdir()
    for defect in range(10):
        wavfile.write(sources / f"Artist - Song (defect_{defect}).wav", 44100, np.zeros(512, dtype=np.int16))
    report = tmp_path / "result.jsonl"
    assert sweep.main(["--verzeichnis", str(sources), "--ausgang", str(report), "--paare", "10"]) != 0
    assert not report.exists()
    assert "unterschiedliche Songtitel verfügbar" in caplog.text


def test_sweep_preserves_stereo_at_the_production_boundary(sweep_run):
    run = sweep_run
    audio = np.column_stack((np.arange(512), -np.arange(512))).astype(np.int16)
    wavfile.write(run.sources / "damage_0.wav", 44100, audio)
    run.write_manifest()
    assert run.sweep.main(run.args) == 0
    calls = [call for call in run.pre_analysis.call_args_list if Path(call.kwargs["file_path"]).name == "damage_0.wav"]
    np.testing.assert_array_equal(calls[0].kwargs["audio_native"], audio.T.astype(np.float32) / 32768.0)


def test_sweep_gate_requires_full_source_provenance(tmp_path):
    manifest = _manifest()
    manifest.pop("source_evidence", None)
    path = tmp_path / "unproven.jsonl"
    path.write_text(json.dumps(manifest) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Quellbeleg"):
        system_gate.read_sweep_evidence(path)


@pytest.mark.parametrize("change", [{"frames": 256}, {"source_start_frame": 1}, {"source_frames": 441000}])
def test_sweep_gate_rejects_clips_presented_as_full_recordings(tmp_path, change):
    manifest = _manifest()
    manifest["source_evidence"]["probe_00.wav"].update(change)
    path = tmp_path / "clip.jsonl"
    path.write_text(json.dumps(manifest) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="vollständiger"):
        system_gate.read_sweep_evidence(path)


def test_sweep_gate_rejects_copied_sources_with_different_names(tmp_path):
    manifest = _manifest()
    evidence = manifest["source_evidence"]
    evidence["probe_01.wav"]["source_sha256"] = evidence["probe_00.wav"]["source_sha256"]
    path = tmp_path / "renamed.jsonl"
    path.write_text(json.dumps(manifest) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unabhängiger"):
        system_gate.read_sweep_evidence(path)


def test_preflight_checks_real_provenance_without_running_or_creating_measurements(sweep_run):
    run = sweep_run
    assert run.sweep.main([*run.args, "--vorpruefung"]) == 0
    assert not run.report.exists()
    run.denker.denke.assert_not_called()
    wavfile.write(run.sources / "damage_0.wav", 44100, np.ones(256, dtype=np.int16))
    assert run.sweep.main([*run.args, "--vorpruefung"]) != 0
    assert not run.report.exists()
    run.denker.denke.assert_not_called()


def test_limited_sweep_keeps_remaining_titles_open_and_can_resume(sweep_run):
    run = sweep_run
    assert run.sweep.main([*run.args, "--max-titel", "1"]) != 0
    manifest, rows = system_gate.read_sweep_evidence(run.report)
    assert len(manifest["titles"]) == 10 and len(rows) == 1
    assert system_gate.main() != 0
    assert run.sweep.main(run.args) == 0
    assert run.denker.denke.call_count == 10


def test_full_title_corpus_uses_mixtures_not_stems_and_binds_sources(tmp_path, monkeypatch):
    from scripts import erstelle_schadens_proben as generator

    def decode_stereo(path, *, floating):
        assert floating
        audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
        assert sr == generator.SR
        return audio.T

    monkeypatch.setattr(generator, "_decode_48k_stereo", decode_stereo)
    monkeypatch.setattr(generator, "_decode_48k", lambda path, **kw: decode_stereo(path, **kw).mean(axis=0))
    source_root = tmp_path / "test"
    for index in range(10):
        directory = source_root / f"Artist - Song {index}"
        directory.mkdir(parents=True)
        t = np.arange(48000, dtype=np.float32) / 48000
        mono = 0.1 * np.sin(2 * np.pi * (100 + index * 11) * t)
        sf.write(directory / "mixture.wav", np.column_stack((mono, mono * 0.8)), 48000, subtype="FLOAT")
        sf.write(directory / "vocals.wav", mono * 0.2, 48000, subtype="FLOAT")
    output = tmp_path / "corpus"
    assert (
        generator.main(
            [
                "--verzeichnis",
                str(source_root),
                "--ausgang",
                str(output),
                "--songs",
                "10",
                "--sekunden",
                "0",
                "--nur-schaden",
                "--rezepte",
                "clicks,stereo_imbalance",
                "--sweep-korpus",
            ]
        )
        == 0
    )
    manifest = json.loads((output / "schadens_manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema"] == "aurik.schadensproben/2"
    assert len(manifest["songs"]) == 10
    assert len({row["source_sha256"] for row in manifest["songs"]}) == 10
    assert {row["channels"] for row in manifest["songs"]} == {1, 2}
    for row in manifest["songs"]:
        info = sf.info(row["schaden"])
        assert Path(row["quelle"]).name == "mixture.wav"
        assert info.frames == row["frames"] == row["source_frames"] == 48000
        assert info.subtype == "FLOAT"
        assert row["source_start_frame"] == 0

    first_files = {path.name: path.read_bytes() for path in output.glob("*.wav")}
    second = tmp_path / "repeat"
    generator.erstelle_sweep_korpus(source_root, second, 10, 42, ["clicks", "stereo_imbalance"])
    assert {path.name: path.read_bytes() for path in second.glob("*.wav")} == first_files
    with pytest.raises(FileExistsError, match="nichts überschrieben"):
        generator.erstelle_sweep_korpus(source_root, output, 10, 42, ["clicks"])
