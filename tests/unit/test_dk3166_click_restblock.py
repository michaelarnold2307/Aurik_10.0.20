"""Vertragstests D-K3-166 — Click-Detector-Rest-Block (thresholds=0.0-Fehler).

Befund (2026-12-09, Sweep-Hänger Doppler stereo_imbalance):
`_detect_clicks` nutzte `n_windows = n // window` (floor). Der Rest-Block
`[n_windows*window, n)` blieb in `thresholds` bei 0.0 => `grad > 0.0`
zählte dort JEDEN Sample mit Gradient != 0 als Klick. Sauberer Sinus mit
n mod 200 != 0 lieferte click_count = n mod 200 und Score 0.0. Der
af-Proxy (fast_af_proxy) stürzte damit auf ~0 => af_fast_never_worsen
sah Schein-Regressionen => Rollback-Kaskaden in der Feedback-Chain.

Fix: ceil statt floor. Bei n mod 200 == 0 ist ceil == floor => der
Fenster-Teil bleibt bit-identisch; der Rest-Block erhält eine echte
Schwelle (mu + 6*std seines Teilfensters). Echte Klicks bleiben
erkannt (Positiv-Kontrolle, auch im ehemaligen Rest-Block).

§G9 (copilot-instructions.md): Vertragstests pinnen das Verhalten.
"""

import numpy as np

from backend.core.artifact_detector import ArtifactDetector
from backend.core.dsp.artifact_freedom_guard import af_fast_never_worsen

SR = 44100


def _sine(n: int, offset: int = 0) -> np.ndarray:
    t = np.arange(n) / float(SR)
    return (0.5 * np.sin(2.0 * np.pi * 440.0 * (t + offset))).astype(np.float32)


def test_sauberes_signal_restblock_keine_klicks():
    """Sauberer Sinus mit n mod 200 != 0 => 0 Klicks, Score 1.0."""
    det = ArtifactDetector(SR)
    sig = _sine(44100)  # 44100 mod 200 == 100
    assert len(sig) % 200 != 0
    count, score = det._detect_clicks(sig)
    assert count == 0
    assert score == 1.0


def test_sauberes_signal_teilbare_laenge_bitidentisch():
    """n mod 200 == 0 bleibt unverändert sauber (ceil == floor)."""
    det = ArtifactDetector(SR)
    sig = _sine(44000)  # 44000 mod 200 == 0
    count, score = det._detect_clicks(sig)
    assert count == 0
    assert score == 1.0


def test_echter_klick_bleibt_erkannt_im_restblock():
    """Positiv-Kontrolle: Impuls im ehemaligen Rest-Block wird erkannt."""
    det = ArtifactDetector(SR)
    sig = _sine(44100)
    sig[43950] += 0.9  # liegt in [43800, 44100) = ehemaliger 0.0-Block
    count, score = det._detect_clicks(sig)
    assert count > 0
    assert score < 1.0


def test_af_fast_never_worsen_feuert_nicht_auf_sauberem_paar():
    """Guard-Paar mit minimaler Pegel-Differenz loest keine Schein-Regression aus."""
    sig = _sine(44100)
    out, meta = af_fast_never_worsen(sig, sig * 0.999, SR)
    assert meta["af_guard_applied"] is False
    assert meta["af_delta"] >= -0.02
    assert out is not None
