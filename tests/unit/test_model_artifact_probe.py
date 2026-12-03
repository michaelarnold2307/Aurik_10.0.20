"""Vertragstests von ``scripts/model_artifact_probe.py`` (§III.13-Qualifikation, Pfeiler 4).

Zwei Wurzel-Befunde vom 2026-12-03 sind hier gepinnt:

1. **Single-Writer / Teil-Probe:** Commit ``c1501093`` hat
   ``.github/ML_ARTIFACT_FINGERPRINTS.md`` (alle Modelle) durch den Teil-Lauf
   ``--dirs witness_*`` auf 6 von 95 Verzeichnissen überschrieben. Ein
   ``--dirs``-Lauf mischt jetzt in die bestehende DB ein, schreibt ohne DB die
   Dokumentation NICHT, entfernt verschwundene Verzeichnisse, und ein zweites
   ``_archive_*`` zählt nie als „deployter" Partner.
2. **Artefakt-Identität:** Der SHA-256 einer ``.onnx`` identifiziert die Gewichte
   nicht, wenn sie in einer ``.onnx.data`` liegen (bei gleichem Layout bleibt die
   Graph-Datei nach einem Retraining byte-identisch); endungslose Checkpoints
   (``g_best_dns``) und ``.th``/``.npz`` fielen komplett durch die Probe.

Modell-frei: nur winzige Dateien in ``tmp_path``.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scripts import model_artifact_probe as probe


def _make_models(root: Path, layout: dict[str, list[str]]) -> Path:
    models = root / "models"
    for dir_name, files in layout.items():
        directory = models / dir_name
        directory.mkdir(parents=True)
        for index, name in enumerate(files):
            np.save(directory / name, np.arange(3 + index, dtype=np.float32))
    return models


def _run(models: Path, out: Path, md: Path, *extra: str) -> int:
    return probe.main(["--models-dir", str(models), "--out", str(out), "--md", str(md), "--quiet", *extra])


def _dirs_of(path: Path) -> list[str]:
    return [r["dir"] for r in json.loads(path.read_text(encoding="utf-8"))["directories"]]


def test_partial_run_without_base_leaves_canonical_md_untouched(tmp_path: Path) -> None:
    models = _make_models(tmp_path, {"a": ["w.npy"], "b": ["w.npy"]})
    md = tmp_path / "canon.md"
    md.write_text("KANONISCH", encoding="utf-8")
    out = tmp_path / "db.json"

    assert _run(models, out, md, "--dirs", "a") == 0

    assert md.read_text(encoding="utf-8") == "KANONISCH"
    assert _dirs_of(out) == ["a"]


def test_partial_run_with_base_merges_into_full_document(tmp_path: Path) -> None:
    models = _make_models(tmp_path, {"a": ["w.npy"], "b": ["w.npy"]})
    out, md = tmp_path / "db.json", tmp_path / "canon.md"
    assert _run(models, out, md) == 0
    before = {r["dir"]: r for r in json.loads(out.read_text(encoding="utf-8"))["directories"]}

    np.save(models / "a" / "neu.npy", np.zeros(7, dtype=np.float32))
    assert _run(models, out, md, "--dirs", "a") == 0

    merged = json.loads(out.read_text(encoding="utf-8"))
    assert [r["dir"] for r in merged["directories"]] == ["a", "b"]
    assert merged["directory_count"] == 2
    assert merged["artifact_count"] == 3
    assert {r["dir"]: r for r in merged["directories"]}["b"] == before["b"]
    text = md.read_text(encoding="utf-8")
    assert "### `a`" in text and "### `b`" in text
    assert "neu.npy" in text


def test_merge_prunes_directories_that_vanished(tmp_path: Path) -> None:
    models = _make_models(tmp_path, {"a": ["w.npy"], "b": ["w.npy"]})
    out, md = tmp_path / "db.json", tmp_path / "canon.md"
    assert _run(models, out, md) == 0

    for artifact in (models / "b").iterdir():
        artifact.unlink()
    (models / "b").rmdir()
    assert _run(models, out, md, "--dirs", "a") == 0

    assert _dirs_of(out) == ["a"]
    assert "### `b`" not in md.read_text(encoding="utf-8")


def test_unknown_dirs_argument_writes_nothing(tmp_path: Path) -> None:
    models = _make_models(tmp_path, {"a": ["w.npy"]})
    out, md = tmp_path / "db.json", tmp_path / "canon.md"

    assert _run(models, out, md, "--dirs", "gibt_es_nicht") == 2

    assert not out.exists()
    assert not md.exists()


def _record(dir_name: str, sha: str, params: int = 10) -> dict[str, Any]:
    artifact = {"path": "m.onnx", "sha256": sha, "param_count": params, "size_bytes": 1}
    return {
        "dir": dir_name,
        "artifact_count": 1,
        "total_bytes": 1,
        "artifacts": [artifact],
        "doc_evidence": {"docs": [], "configs": {}},
    }


def test_second_archive_is_never_a_deployed_partner() -> None:
    records = [_record("_archive_20260920", "aa"), _record("_archive_20261028", "aa"), _record("live", "bb")]

    relations = {r["archive_path"]: r for r in probe._provenance_relations(records)}

    assert set(relations) == {"_archive_20260920/m.onnx", "_archive_20261028/m.onnx"}
    for relation in relations.values():
        assert relation["relation"] == "architektur-gleich"
        assert relation["partners"] == ["live/m.onnx"]


def test_assembled_report_sorts_directories_and_recomputes_totals() -> None:
    loose = [{"path": "x.npy", "size_bytes": 5}]

    report = probe._assemble_report([_record("zz", "1"), _record("aa", "2")], loose)

    assert [r["dir"] for r in report["directories"]] == ["aa", "zz"]
    assert report["directory_count"] == 2
    assert report["artifact_count"] == 3
    assert report["total_bytes"] == 7


def test_markdown_is_identical_after_json_round_trip(tmp_path: Path) -> None:
    """Die Bestands-DB speichert mit sort_keys=True — die MD aus der DB muss der MD aus dem Speicher gleichen.

    Regression (2026-12-03): `op_mix` (Top-Operatoren nach Häufigkeit) wurde nach dem Round-Trip alphabetisch
    gekürzt, sodass jeder Merge-Lauf die Fingerabdruck-Dokumentation still veränderte.
    """
    report = probe._assemble_report([_record("a", "1")], [])
    report["directories"][0]["artifacts"][0]["op_mix"] = {"Mul": 9, "Add": 5, "Conv": 5, "Slice": 3, "Zeta": 1}
    from_memory, from_db = tmp_path / "memory.md", tmp_path / "db.md"

    probe.write_markdown(report, from_memory)
    probe.write_markdown(json.loads(json.dumps(report, sort_keys=True)), from_db)

    assert from_memory.read_text(encoding="utf-8") == from_db.read_text(encoding="utf-8")
    assert "ops: Mul×9, Add×5, Conv×5, Slice×3" in from_db.read_text(encoding="utf-8")


def test_markdown_has_no_trailing_whitespace_and_one_final_newline(tmp_path: Path) -> None:
    """Hook-sauber (markdownlint/end-of-file-fixer): sonst churnt jede Neugenerierung gegen die Pre-Commit-Hooks."""
    report = probe._assemble_report([_record("a", "1")], [])
    report["directories"][0]["doc_evidence"] = {
        "docs": [{"file": "README.md", "size_bytes": 1, "head": "Titel mit Leerzeichen am Ende  "}],
        "configs": {},
    }
    md = tmp_path / "out.md"

    probe.write_markdown(report, md)

    text = md.read_text(encoding="utf-8")
    assert text.endswith("\n") and not text.endswith("\n\n")
    assert all(line == line.rstrip() for line in text.splitlines())
    assert "`Titel mit Leerzeichen am Ende`" in text


def _write_checkpoint_zip(path: Path, size: int) -> None:
    with zipfile.ZipFile(path, "w") as archive:  # ZIP_STORED: Größe bleibt erhalten
        archive.writestr("archive/data.pkl", b"\x80\x02}q\x00.")
        archive.writestr("archive/pad", b"0" * size)


def test_extensionless_torch_checkpoint_is_an_artifact(tmp_path: Path) -> None:
    ckpt = tmp_path / "g_best_dns"
    _write_checkpoint_zip(ckpt, probe.EXTENSIONLESS_MIN_BYTES)

    assert probe.is_artifact_candidate(ckpt)
    assert probe.probe_file(ckpt, 8192)["sha256"] == hashlib.sha256(ckpt.read_bytes()).hexdigest()


def test_plain_files_without_suffix_are_no_artifacts(tmp_path: Path) -> None:
    (tmp_path / "LICENSE").write_text("MIT", encoding="utf-8")
    (tmp_path / "RECORD").write_bytes(b"x" * (probe.EXTENSIONLESS_MIN_BYTES + 1))
    small_zip = tmp_path / "klein"
    _write_checkpoint_zip(small_zip, 16)

    assert not probe.is_artifact_candidate(tmp_path / "LICENSE")
    assert not probe.is_artifact_candidate(tmp_path / "RECORD")
    assert not probe.is_artifact_candidate(small_zip)


def test_th_and_npz_suffixes_are_probed(tmp_path: Path) -> None:
    th = tmp_path / "w.th"
    _write_checkpoint_zip(th, 16)
    npz = tmp_path / "w.npz"
    np.savez(npz, alpha=np.zeros(3, dtype=np.float32))

    assert probe.is_artifact_candidate(th)
    assert probe.is_artifact_candidate(npz)
    assert probe.probe_file(npz, 8192)["format"] == "npz"


def _save_onnx_with_external_weights(directory: Path, weights: np.ndarray) -> Path:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    initializer = numpy_helper.from_array(weights, name="w")
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "w"], ["y"])],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        initializer=[initializer],
    )
    directory.mkdir(parents=True)
    path = directory / "m.onnx"
    onnx.save_model(
        helper.make_model(graph),
        str(path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="m.onnx.data",
        size_threshold=0,
    )
    return path


def test_onnx_external_data_weights_are_hashed(tmp_path: Path) -> None:
    path = _save_onnx_with_external_weights(tmp_path / "a", np.arange(16, dtype=np.float32).reshape(4, 4))
    data = path.parent / "m.onnx.data"

    entry = probe.probe_file(path, 8192)

    assert [e["file"] for e in entry["external_data"]] == ["m.onnx.data"]
    assert entry["external_data"][0]["sha256"] == hashlib.sha256(data.read_bytes()).hexdigest()
    assert probe._entry_total_bytes(entry) == path.stat().st_size + data.stat().st_size


def test_retrained_weights_change_the_external_data_hash(tmp_path: Path) -> None:
    first = _save_onnx_with_external_weights(tmp_path / "a", np.zeros((4, 4), dtype=np.float32))
    second = _save_onnx_with_external_weights(tmp_path / "b", np.ones((4, 4), dtype=np.float32))

    sha_first = probe.probe_file(first, 8192)["external_data"][0]["sha256"]
    sha_second = probe.probe_file(second, 8192)["external_data"][0]["sha256"]

    assert sha_first != sha_second


def test_external_data_above_hash_limit_is_reported_not_silently_skipped(tmp_path: Path) -> None:
    path = _save_onnx_with_external_weights(tmp_path / "a", np.zeros((4, 4), dtype=np.float32))

    entry = probe.probe_file(path, 0)

    record = entry["external_data"][0]
    assert record["sha256"] is None
    assert "übersprungen" in record["hash_note"]


def test_missing_external_data_file_is_flagged(tmp_path: Path) -> None:
    path = _save_onnx_with_external_weights(tmp_path / "a", np.zeros((4, 4), dtype=np.float32))
    (path.parent / "m.onnx.data").unlink()

    entry = probe.probe_file(path, 8192)

    assert entry["external_data"] == [{"file": "m.onnx.data", "missing": True}]
    assert "FEHLT" in probe._artifact_fingerprint(entry)
