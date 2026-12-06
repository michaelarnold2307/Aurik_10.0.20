"""Tests der Ratchet-Messfunktionen (N6/N10/N11/N12): die Baseline-Zahlen sind nur so gut wie ihre Messung."""

from __future__ import annotations

import ast
from pathlib import Path

from scripts import ratchet_baselines as rb


def _tree(source: str) -> ast.AST:
    return ast.parse(source)


def test_live_ram_counts_reads_but_not_comments() -> None:
    text = (
        "avail = psutil.virtual_memory().available / (1024**3)\n"
        "swap = psutil.swap_memory()\n"
        "# psutil.virtual_memory().available / x\n"
        "pct = psutil.virtual_memory().percent\n"
        "total = psutil.virtual_memory().total\n"
    )
    assert rb.measure_live_ram([("a.py", text), ("b.py", "x = 1\n")]) == {"a.py": 3}


def test_unseeded_rng_counts_only_constructions_without_a_seed() -> None:
    source = (
        "import numpy as np, random\n"
        "a = np.random.default_rng()\n"
        "b = np.random.RandomState()\n"
        "c = np.random.default_rng(None)\n"
        "d = random.Random()\n"
        "ok1 = np.random.default_rng(42)\n"
        "ok2 = np.random.RandomState(seed)\n"
        "ok3 = random.Random(7)\n"
    )
    assert rb.measure_unseeded_rng([("m.py", _tree(source))]) == {"m.py": 4}


def test_type_ignore_counts_reasonless_and_misc() -> None:
    text = (
        "a = f()  # type: ignore[arg-type]\n"
        "b = f()  # type: ignore\n"
        "c = f()  # type: ignore[misc]\n"
        "d = f()  # type: ignore[attr-defined]  # numpy-Stub kennt das Attribut nicht\n"
        "e = f()  # type: ignore[misc]  # Entpacken des Loader-Dicts, bewusst\n"
    )
    result = rb.measure_type_ignore([("m.py", text)])
    assert result["no_reason"] == {"m.py": 3}
    assert result["misc"] == {"m.py": 2}


def test_vacuous_tests_detect_missing_assertions_and_assert_true() -> None:
    source = (
        "import pytest\n"
        "def test_nothing():\n    x = 1\n"
        "def test_assert():\n    assert 1 + 1 == 2\n"
        "def test_raises():\n    with pytest.raises(ValueError):\n        int('x')\n"
        "def test_numpy_assert(np):\n    np.testing.assert_allclose(1, 1)\n"
        "def test_helper_check():\n    check_invariants(1)\n"
        "def test_true():\n    assert True\n"
        "def helper():\n    pass\n"
        "class TestK:\n    def test_method_without_check(self):\n        y = 2\n"
    )
    result = rb.measure_vacuous_tests([("test_m.py", _tree(source))])
    assert result["no_assertion"] == {"test_m.py": 2}  # test_nothing, test_method_without_check
    assert result["assert_true"] == {"test_m.py": 1}


def test_bridge_measures_duplicates_and_orphans(tmp_path: Path) -> None:
    (tmp_path / "bridge.py").write_text(
        "def get_a():\n    pass\n\ndef get_b():\n    pass\n\ndef _private():\n    pass\n"
    )
    (tmp_path / "bridge_audio.py").write_text("def get_a():\n    pass\n")
    texts = [("caller.py", "bridge.get_a()\n"), ("bridge_audio.py", "get_b get_a\n")]
    result = rb.measure_bridge(tmp_path, texts)
    assert result["public_functions"] == 2
    assert result["duplicates"] == {"get_a": ["bridge_audio.py"]}
    assert result["orphans"] == ["get_b"]  # Treffer in Bridge-Modulen selbst zählen nicht als Aufrufer


def test_compare_flags_growth_new_files_and_new_bridge_duplicates() -> None:
    baseline = {
        "live_ram": {"a.py": 2},
        "type_ignore": {"no_reason": {"a.py": 3}, "misc": {}},
        "bridge": {"duplicates": {"f": ["bridge_audio.py"]}, "orphans": ["g"]},
    }
    current = {
        "live_ram": {"a.py": 3, "new.py": 1},
        "type_ignore": {"no_reason": {"a.py": 2}, "misc": {"b.py": 1}},
        "bridge": {"duplicates": {"f": ["bridge_audio.py", "bridge_core.py"]}, "orphans": ["g", "h"]},
    }
    regressions, slack = rb.compare(current, baseline)
    joined = "\n".join(regressions)
    assert "live_ram: a.py 2 → 3" in joined
    assert "live_ram: new.py 0 → 1" in joined
    assert "type_ignore.misc: b.py 0 → 1" in joined
    assert "type_ignore.no_reason" not in joined, "ein gesunkener Bestand ist keine Regression"
    assert "bridge: f jetzt auch in bridge_core.py definiert" in joined
    assert "bridge: h ist verwaist" in joined
    assert slack["type_ignore"] == 1, "Spielraum zum Senken der Baseline wird gemeldet"


def test_a_clean_state_equals_the_baseline() -> None:
    state = {
        "live_ram": {"a.py": 1},
        "unseeded_rng": {},
        "v6_pegel": {"a.py": 2},
        "type_ignore": {"no_reason": {"a.py": 1}, "misc": {}},
        "vacuous_tests": {"no_assertion": {"t.py": 1}, "assert_true": {}},
        "bridge": {"duplicates": {}, "orphans": []},
    }
    regressions, slack = rb.compare(state, state)
    assert regressions == []
    assert not any(slack.values())
