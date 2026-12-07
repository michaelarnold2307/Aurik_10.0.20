"""Vertragstests für die Ganzsong-/Chunked-Paritätsmessung (D-K3-150, modell-frei).

Pins für `scripts/paritaet_ganzsong_chunked.py`:
- der §v10.720-Dispatch (`_should_use_chunked_path`) ist der gemessene Vertrag
  (Audio > 120 s → Chunked; `whole_song=True`/`in_chunked` → Ganzsong),
- Fenster-Arithmetik, PCM-Identität, Vergleichs-Logik und Metrik-Helfer.
Die eigentlichen Messläufe sind GPU-/CPU-schwer und laufen nach dem
Systemnachweis-Sweep (Parallel-Last-Verbot).
"""

from __future__ import annotations

import numpy as np

from backend.core.unified_restorer_v3 import _should_use_chunked_path
from scripts import paritaet_ganzsong_chunked as paritaet


def test_dispatch_ueber_120s_ist_chunked() -> None:
    assert _should_use_chunked_path(121 * 48000, 48000, in_chunked=False, whole_song=False) is True


def test_dispatch_unter_120s_ist_ganzsong() -> None:
    assert _should_use_chunked_path(119 * 48000, 48000, in_chunked=False, whole_song=False) is False


def test_dispatch_whole_song_erzwingt_ganzsong() -> None:
    assert _should_use_chunked_path(600 * 48000, 48000, in_chunked=False, whole_song=True) is False


def test_dispatch_im_chunk_kontext_kein_verschachteltes_chunking() -> None:
    assert _should_use_chunked_path(600 * 48000, 48000, in_chunked=True, whole_song=False) is False


def test_fenster_aus_mitte_klemmt_an_den_raendern() -> None:
    sr = 48000
    start, end = paritaet._fenster_aus_mitte(sr * 30, sr, 0.0, 10.0)
    assert (start, end) == (0, sr * 10)
    start, end = paritaet._fenster_aus_mitte(sr * 30, sr, 29.9, 10.0)
    assert end == sr * 30 and end - start < sr * 10  # am Ende gekürzt (Design)
    start, end = paritaet._fenster_aus_mitte(sr * 30, sr, 15.0, 10.0)
    assert end - start == sr * 10  # in der Mitte: volle Fensterbreite


def test_sha256_pcm_ist_stabil_und_inhaltsabhaengig() -> None:
    a = np.zeros(48000, dtype=np.float32)
    b = np.zeros(48000, dtype=np.float32)
    b[1000] = 0.5
    assert paritaet._sha256_pcm(a) == paritaet._sha256_pcm(a)
    assert paritaet._sha256_pcm(a) != paritaet._sha256_pcm(b)


def test_vergleiche_identischer_audios() -> None:
    a = np.zeros((1, 48000), dtype=np.float32)
    vergleich = paritaet.vergleiche(
        {"phases_executed": ["phase_01", "phase_09"]},
        {"phases_executed": ["phase_01", "phase_09"]},
        a,
        a,
    )
    assert vergleich["abweichende_samples"] == 0
    assert vergleich["max_abs_delta"] == 0.0
    assert vergleich["phasen_gleich"] is True


def test_vergleiche_erkennt_phasen_differenz() -> None:
    a = np.zeros((1, 100), dtype=np.float32)
    b = np.zeros((1, 100), dtype=np.float32)
    vergleich = paritaet.vergleiche(
        {"phases_executed": ["phase_01", "phase_09"]},
        {"phases_executed": ["phase_01", "phase_63"]},
        a,
        b,
    )
    assert vergleich["phasen_gleich"] is False
    assert vergleich["nur_in_a"] == ["phase_09"]
    assert vergleich["nur_in_b"] == ["phase_63"]


def test_vergleiche_erkennt_laengen_differenz() -> None:
    a = np.zeros((1, 100), dtype=np.float32)
    b = np.zeros((1, 90), dtype=np.float32)
    vergleich = paritaet.vergleiche({"phases_executed": []}, {"phases_executed": []}, a, b)
    assert vergleich["frames_gleich"] is False
    assert vergleich["frames_a"] == 100
    assert vergleich["frames_b"] == 90


def test_messe_metriken_liefert_endliche_werte() -> None:
    sr = 48000
    t = np.arange(sr) / sr
    ton = (0.3 * np.sin(2 * np.pi * 173.3 * t)).astype(np.float32)
    werte = paritaet.messe_metriken(ton[np.newaxis, :], sr, (0, sr), 173.3)
    assert np.isfinite(werte["hnr_db"])
    assert np.isfinite(werte["h5h1"])
    assert np.isfinite(werte["h3h1"])
