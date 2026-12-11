"""§0b / D-K4-4: UTMOSv2-Musik-Finetune-Datensatz — Pins.

Determinismus (§G5 (GEBOTE.md)), Musik-Domänen-Regel (kein Speech), MOS-Skalen
(1–5), alle referenzierten WAVs existieren.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest


def test_finetune_set_deterministisch_und_struktur(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import scripts.erstelle_utmos_musik_finetune_set as mod

    monkeypatch.setattr(mod, "AUSGANG", tmp_path / "out")
    assert mod.main([]) == 0
    erste = (tmp_path / "out" / "data_config.json").read_text(encoding="utf-8")
    assert mod.main([]) == 0
    zweite = (tmp_path / "out" / "data_config.json").read_text(encoding="utf-8")
    assert erste == zweite  # §G5 (GEBOTE.md)

    cfg = json.loads(erste)
    assert cfg["schema"] == "aurik.utmos_finetune_data/1"
    assert cfg["n_gesamt"] > 0
    for eintrag in cfg["data"]:
        assert Path(eintrag["dir"]).is_dir()
        mos_csv = Path(eintrag["mos_list"])
        assert mos_csv.is_file()
        df = pd.read_csv(mos_csv)
        assert {"utt_id", "mos"}.issubset(set(df.columns))
        assert df["mos"].between(0.5, 5.0).all()
        for uid in df["utt_id"]:
            assert (Path(eintrag["dir"]) / f"{uid}.wav").is_file()


def test_finetune_set_kein_speech_odaq() -> None:
    """Musik-Domänen-Regel: keine Sprach-Trials (SH_*/speech) in der ODAQ-Quelle."""
    import scripts.erstelle_utmos_musik_finetune_set as mod

    df = mod._odaq()
    assert not df.empty
    for uid in df["utt_id"]:
        assert "SH_" not in uid
        assert "speech" not in uid.lower()
        assert uid.startswith("odaq_DE_")
