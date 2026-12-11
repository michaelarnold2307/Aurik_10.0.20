"""D-K3-164: Arbiter-Instrumentierung — Pass-Zählung + Rechenzeit (ergebnis-neutral).

Pin: `resolve_never_worsen` zählt jeden Scorer-Aufruf (KEIN Zusatz-Aufruf),
`LadderResolution.metadata()` trägt `arbiter_pass_count` + `arbiter_compute_s`,
und die Rechenzeit wird mit perf_counter um die Schätzer-Pässe gemessen.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from backend.core.dsp.autonomous_quality_arbiter import resolve_never_worsen


def _score(wert: float) -> SimpleNamespace:
    return SimpleNamespace(
        overall=wert,
        hf_presence=1.0,
        transient_density=1.0,
        spectral_naturalness=1.0,
        dynamic_range_health=1.0,
        noise_floor_continuity=1.0,
    )


class _ZaehlScorer:
    def __init__(self, werte: list[float]) -> None:
        self._werte = werte
        self.aufrufe = 0

    def __call__(self, audio: np.ndarray) -> SimpleNamespace:
        del audio
        self.aufrufe += 1
        return _score(self._werte[min(self.aufrufe - 1, len(self._werte) - 1)])


def test_accepted_pfad_zaehlt_zwei_paesse_ohne_zusatzaufruf() -> None:
    scorer = _ZaehlScorer([70.0, 80.0])
    erg = resolve_never_worsen(
        np.zeros(4096, dtype=np.float32),
        np.ones(4096, dtype=np.float32),
        retry_fn=lambda: None,
        scorer=scorer,
    )
    assert erg.status == "accepted"
    assert erg.arbiter_pass_count == 2
    assert erg.arbiter_compute_s >= 0.0
    assert scorer.aufrufe == 2  # kein Zusatz-Aufruf
    md = erg.metadata
    assert md["arbiter_pass_count"] == 2
    assert isinstance(md["arbiter_compute_s"], float)
    assert md["status"] == "accepted"


def test_retry_pfad_zaehlt_drei_paesse() -> None:
    scorer = _ZaehlScorer([70.0, 60.0, 75.0])
    erg = resolve_never_worsen(
        np.zeros(4096, dtype=np.float32),
        np.ones(4096, dtype=np.float32),
        retry_fn=lambda: np.full(4096, 0.5, dtype=np.float32),
        scorer=scorer,
    )
    assert erg.status == "retry_balanced"
    assert erg.arbiter_pass_count == 3
    assert scorer.aufrufe == 3
    assert erg.metadata["retry_out"] == pytest.approx(75.0)


def test_reverted_pfad_zaehlt_zwei_paesse_ohne_retry_score() -> None:
    scorer = _ZaehlScorer([70.0, 60.0])
    erg = resolve_never_worsen(
        np.zeros(4096, dtype=np.float32),
        np.ones(4096, dtype=np.float32),
        retry_fn=lambda: None,
        scorer=scorer,
    )
    assert erg.status == "reverted"
    assert erg.arbiter_pass_count == 2
    assert scorer.aufrufe == 2
    assert erg.metadata["status"] == "reverted"
