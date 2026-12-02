"""KP-7-BW-V5-Härtung (2026-12-02): Loss-Obergrenze + Gate-Plausibilität.

Pinnt die deterministischen Loss-Komponenten aus ``scripts/train_bw_v5.py``
(HF-Gain-Cap + Natürlichkeits-Term) und die referenzbasierte
Plausibilitäts-Entscheidung aus ``scripts/validate_bw_v5_hf_gate.py`` —
pure Logik, KEIN Modell-Load. Layout-sicher (channels-first (B, 1, T)),
NaN-sicher (§0a (copilot-instructions.md)), deterministisch (§G5
(copilot-instructions.md): Seeds pro Test).

Hintergrund: Der BW-V5-Retrain wurde abgelehnt, weil der HF-Gain 51,0–85,8
linear (~ +17 dB gegenüber dem Eingang) physikalisch unplausibel ist und das
numerische Gate (≥ 1,02) für diese Größenordnung blind war
(docs/reports/current/2026-10-27_kp7_hf_gate_v2.json,
.github/WETTBEWERBS_PARITAET.md Zeile „HF-/Bandbreiten-Rekonstruktion“).
"""

from __future__ import annotations

import inspect
import json

import pytest

torch = pytest.importorskip("torch")

from scripts.train_bw_v5 import (
    HF_GAIN_CAP_LINEAR,
    HF_LOSS_BAND_HZ,
    hf_gain_cap_loss,
    naturalness_loss,
    train,
)
from scripts.validate_bw_v5_hf_gate import (
    GAIN_BAND_HZ,
    GAIN_PLAUSIBILITY_TOLERANCE_LINEAR,
    _plausibility_ceiling,
    hf_gate_decision,
)

_SR = 22050
_DUR_S = 1.0


# ═══════════════════════════════════════════════════════════════════════════
# Deterministische Signal-Helfer (Seeds pro Test, §G5 (copilot-instructions.md))
# ═══════════════════════════════════════════════════════════════════════════


def _basis(seed: int) -> torch.Tensor:
    """Tiefes Basissignal (440-Hz-Sinus + deterministisches Grundrauschen), mono (T,)."""
    g = torch.Generator().manual_seed(seed)
    n = int(_SR * _DUR_S)
    t = torch.arange(n, dtype=torch.float64) / _SR
    low = 0.5 * torch.sin(2 * torch.pi * 440.0 * t)
    noise = torch.randn(n, generator=g, dtype=torch.float64) * 0.01
    return (low + noise).to(torch.float32)


def _add_hf_ton(basis: torch.Tensor, amp: float) -> torch.Tensor:
    """Deterministischer HF-Ton bei 8 kHz (oberhalb des Loss-/Gate-Bands > 3 kHz)."""
    n = basis.shape[-1]
    t = torch.arange(n, dtype=torch.float64) / _SR
    ton = amp * torch.sin(2 * torch.pi * 8000.0 * t)
    return basis + ton.to(torch.float32)


def _add_hf_rauschen(basis: torch.Tensor, seed: int, amp: float) -> torch.Tensor:
    """Breitbandiges HF-Rauschen > 3 kHz (flaches Spektrum), deterministisch."""
    g = torch.Generator().manual_seed(seed)
    n = basis.shape[-1]
    noise = torch.randn(n, generator=g, dtype=torch.float64)
    spec = torch.fft.rfft(noise)
    freqs = torch.fft.rfftfreq(n, d=1.0 / _SR)
    spec *= (freqs > 3000.0).double()
    band = torch.fft.irfft(spec, n)
    band = band / (band.abs().max() + 1e-8)
    return basis + (amp * band).to(torch.float32)


def _c1(x: torch.Tensor) -> torch.Tensor:
    """Layout-Normalisierung auf den Loss-Vertrag channels-first (B, 1, T)."""
    return x.unsqueeze(0).unsqueeze(1)


# ═══════════════════════════════════════════════════════════════════════════
# Vertragspins: Defaults erhalten das Bestandsverhalten (§V7 (copilot-instructions.md))
# ═══════════════════════════════════════════════════════════════════════════


def test_default_gewichte_erhalten_bestandsverhalten() -> None:
    """Beide neuen Loss-Terme sind per Default AUS (0.0) — kein Verhaltens-Drift."""
    sig = inspect.signature(train)
    assert sig.parameters["hf_gain_cap_weight"].default == 0.0
    assert sig.parameters["naturalness_weight"].default == 0.0
    assert sig.parameters["hf_gain_cap_linear"].default == HF_GAIN_CAP_LINEAR


def test_kapazitaetsobergrenzen_und_band_sind_gepint() -> None:
    """Die +3-dB-Obergrenzen (linear 2.0) sind physikalisch begründet und gepinnt."""
    assert HF_GAIN_CAP_LINEAR == 2.0
    assert GAIN_PLAUSIBILITY_TOLERANCE_LINEAR == 2.0
    # Loss- und Gate-Bandgrenze müssen deckungsgleich bleiben (§V7 (copilot-instructions.md)):
    # Loss und Gate messen dieselbe Frequenzregion.
    assert HF_LOSS_BAND_HZ == GAIN_BAND_HZ == 3000.0


# ═══════════════════════════════════════════════════════════════════════════
# HF-Gain-Cap-Loss (scripts/train_bw_v5.py)
# ═══════════════════════════════════════════════════════════════════════════


def test_gain_cap_loss_null_wenn_pred_gleich_target() -> None:
    """Identische Signale ⇒ Gain 1.0 ⇒ unter der Obergrenze ⇒ kein Beitrag."""
    target = _add_hf_ton(_basis(seed=1), amp=0.2)
    loss = hf_gain_cap_loss(_c1(target), _c1(target))
    assert torch.isfinite(loss)
    assert loss.item() == pytest.approx(0.0, abs=1e-6)


def test_gain_cap_loss_null_unterhalb_der_obergrenze() -> None:
    """HF-Energie(pred)/HF-Energie(target) ≤ 2.0 (≈ +3 dB) ⇒ keine Strafe."""
    target = _add_hf_ton(_basis(seed=2), amp=0.2)
    pred = _add_hf_ton(_basis(seed=2), amp=0.25)  # (0.25/0.2)^2 = 1.5625 ≤ 2.0
    loss = hf_gain_cap_loss(_c1(pred), _c1(target))
    assert loss.item() == pytest.approx(0.0, abs=1e-6)


def test_gain_cap_loss_bestraft_ueberschreitung_monoton() -> None:
    """Über der Obergrenze greift die quadratische Strafe — mehr Überschuss ⇒ mehr Loss."""
    target = _add_hf_ton(_basis(seed=3), amp=0.2)
    pred_leicht = _add_hf_ton(_basis(seed=3), amp=0.35)  # (0.35/0.2)^2 ≈ 3.06 > 2
    pred_stark = _add_hf_ton(_basis(seed=3), amp=0.5)  # (0.5/0.2)^2 = 6.25
    loss_leicht = hf_gain_cap_loss(_c1(pred_leicht), _c1(target))
    loss_stark = hf_gain_cap_loss(_c1(pred_stark), _c1(target))
    assert loss_stark.item() > loss_leicht.item() > 0.0
    assert torch.isfinite(loss_stark)


def test_gain_cap_loss_batch_layout_sicher_und_permutationsinvariant() -> None:
    """Batch-Mittel (B, 1, T) == Mittel der Einzel-Losses; Reihenfolge egal."""
    target_a = _add_hf_ton(_basis(seed=4), amp=0.2)
    target_b = _add_hf_ton(_basis(seed=5), amp=0.2)
    pred_a = _add_hf_ton(_basis(seed=4), amp=0.5)
    pred_b = _add_hf_ton(_basis(seed=5), amp=0.4)
    batch = torch.stack([pred_a, pred_b]).unsqueeze(1)
    batch_t = torch.stack([target_a, target_b]).unsqueeze(1)
    loss_batch = hf_gain_cap_loss(batch, batch_t)
    loss_a = hf_gain_cap_loss(_c1(pred_a), _c1(target_a))
    loss_b = hf_gain_cap_loss(_c1(pred_b), _c1(target_b))
    assert loss_batch.item() == pytest.approx((loss_a.item() + loss_b.item()) / 2.0, abs=1e-6)
    batch_swap = torch.stack([pred_b, pred_a]).unsqueeze(1)
    batch_t_swap = torch.stack([target_b, target_a]).unsqueeze(1)
    assert hf_gain_cap_loss(batch_swap, batch_t_swap).item() == pytest.approx(loss_batch.item(), abs=1e-6)


def test_gain_cap_loss_deterministisch_mit_seed() -> None:
    """§G5 (copilot-instructions.md): gleiche Eingaben ⇒ bit-identischer Loss."""
    target = _add_hf_ton(_basis(seed=6), amp=0.2)
    pred = _add_hf_ton(_basis(seed=6), amp=0.45)
    assert hf_gain_cap_loss(_c1(pred), _c1(target)).item() == hf_gain_cap_loss(_c1(pred), _c1(target)).item()


def test_gain_cap_loss_nan_sicher_bei_stille() -> None:
    """§0a (copilot-instructions.md): Stille ⇒ endlicher Loss 0 (eps-Böden, kein NaN/Inf)."""
    stille = torch.zeros(int(_SR * _DUR_S), dtype=torch.float32)
    loss = hf_gain_cap_loss(_c1(stille), _c1(stille))
    assert torch.isfinite(loss)
    assert loss.item() == pytest.approx(0.0, abs=1e-6)
    # HF im Ausgang ohne HF im Target: endlich und > 0 statt NaN/Inf.
    pred = _add_hf_ton(stille, amp=0.3)
    loss2 = hf_gain_cap_loss(_c1(pred), _c1(stille))
    assert torch.isfinite(loss2)
    assert loss2.item() > 0.0


# ═══════════════════════════════════════════════════════════════════════════
# Natürlichkeits-Term (scripts/train_bw_v5.py)
# ═══════════════════════════════════════════════════════════════════════════


def test_naturalness_loss_null_wenn_pred_gleich_target() -> None:
    """Identische Signale ⇒ identische HF-Flachheit ⇒ kein Beitrag."""
    target = _add_hf_ton(_basis(seed=7), amp=0.2)
    loss = naturalness_loss(_c1(target), _c1(target))
    assert torch.isfinite(loss)
    assert loss.item() == pytest.approx(0.0, abs=1e-6)


def test_naturalness_loss_bestraft_flacheres_hf_rauschen() -> None:
    """Ausgangs-HF flacher (rausch-ähnlicher) als das tonale Referenz-HF ⇒ Strafe > 0."""
    target = _add_hf_ton(_basis(seed=8), amp=0.2)
    pred = _add_hf_rauschen(_basis(seed=8), seed=80, amp=0.2)
    loss = naturalness_loss(_c1(pred), _c1(target))
    assert torch.isfinite(loss)
    assert loss.item() > 0.0


def test_naturalness_loss_einseitig_steileres_hf_nicht_bestraft() -> None:
    """Einseitig: steileres (natürlicheres) Ausgangs-HF als das Referenz-Rauschen ⇒ 0."""
    target = _add_hf_rauschen(_basis(seed=9), seed=90, amp=0.2)
    pred = _add_hf_ton(_basis(seed=9), amp=0.2)
    loss = naturalness_loss(_c1(pred), _c1(target))
    assert loss.item() == pytest.approx(0.0, abs=1e-6)


def test_naturalness_loss_deterministisch_mit_seed() -> None:
    """§G5 (copilot-instructions.md): gleiche Eingaben ⇒ bit-identischer Loss."""
    target = _add_hf_ton(_basis(seed=10), amp=0.2)
    pred = _add_hf_rauschen(_basis(seed=10), seed=100, amp=0.2)
    assert naturalness_loss(_c1(pred), _c1(target)).item() == naturalness_loss(_c1(pred), _c1(target)).item()


def test_naturalness_loss_nan_sicher_bei_stille() -> None:
    """§0a (copilot-instructions.md): Stille ⇒ endlicher Loss 0 (kein NaN/Inf)."""
    stille = torch.zeros(int(_SR * _DUR_S), dtype=torch.float32)
    loss = naturalness_loss(_c1(stille), _c1(stille))
    assert torch.isfinite(loss)
    assert loss.item() == pytest.approx(0.0, abs=1e-6)


# ═══════════════════════════════════════════════════════════════════════════
# Gate-Plausibilität (scripts/validate_bw_v5_hf_gate.py)
# ═══════════════════════════════════════════════════════════════════════════


def test_ceiling_ist_referenzbasiert_mit_toleranz() -> None:
    """Obergrenze = (Referenz-HF / Eingangs-HF) × Toleranz — delta-basiert (§V7 (copilot-instructions.md))."""
    assert _plausibility_ceiling(hf_energy_ref=8.0, hf_energy_in=1.0) == pytest.approx(16.0)


def test_ceiling_degenerierte_referenz_fail_closed() -> None:
    """Referenz ohne HF-Energie ⇒ Obergrenze ~0 — jeder Ausgangs-HF unplausibel (§0a)."""
    assert _plausibility_ceiling(hf_energy_ref=0.0, hf_energy_in=1.0) <= 1e-12


def test_entscheidung_besteht_bei_plausiblem_gain() -> None:
    """Gain über der Untergrenze UND unter der Referenz-Obergrenze ⇒ bestanden."""
    decision = hf_gate_decision(gain_out_in=4.0, hf_energy_ref=8.0, hf_energy_in=1.0, gate_threshold_linear=1.02)
    assert decision["gate_passed"] is True
    assert decision["fail_closed"] is False
    assert decision["gain_implausible"] is False
    assert decision["untergrenze_ok"] is True


def test_a1_retrain_groessenordnung_ist_implausibel() -> None:
    """Der Ablehnungsbefund ist gepinnt: 51,0 linear (A1-Retrain, Breitband) scheitert
    an der referenzbasierten Obergrenze — das einseitige Untergrenzen-Gate war blind."""
    # Referenz-Gain gegenüber dem mild gedämpften Eingang: realistische
    # Größenordnung ~8× (6 dB/oct-Rolloff ab 2 kHz ⇒ Referenz-HF ≈ 8× Eingangs-HF).
    decision = hf_gate_decision(gain_out_in=50.98, hf_energy_ref=8.0, hf_energy_in=1.0, gate_threshold_linear=1.02)
    assert decision["gate_passed"] is False
    assert decision["gain_implausible"] is True
    assert decision["untergrenze_ok"] is True  # Untergrenze allein hätte bestanden (blind)
    assert float(decision["ceiling_linear"]) == pytest.approx(16.0)


def test_untergrenze_allein_reicht_nicht() -> None:
    """Gain 0,73 (historischer Alt-Wert) ist plausibel, verfehlt aber die Untergrenze."""
    decision = hf_gate_decision(gain_out_in=0.73, hf_energy_ref=8.0, hf_energy_in=1.0, gate_threshold_linear=1.02)
    assert decision["gate_passed"] is False
    assert decision["gain_implausible"] is False
    assert decision["untergrenze_ok"] is False


def test_zeugen_aendern_die_entscheidung_nicht() -> None:
    """Hörordnung §8a (hoerordnung.instructions.md): HNR/musik_mos sind ZEUGEN —
    auch katastrophale Zeugenwerte drehen eine plausible Messung nicht um."""
    decision = hf_gate_decision(
        gain_out_in=4.0,
        hf_energy_ref=8.0,
        hf_energy_in=1.0,
        gate_threshold_linear=1.02,
        hnr_in_db=20.0,
        hnr_out_db=0.0,  # HNR-Kollaps −20 dB
        musik_mos_in=4.5,
        musik_mos_out=2.5,  # MOS-Absturz −2.0
    )
    assert decision["gate_passed"] is True
    witnesses = decision["witnesses"]
    assert witnesses["zeugen_entscheiden_nicht"] is True
    assert witnesses["hnr_delta_db"] == pytest.approx(-20.0)
    assert witnesses["musik_mos_delta"] == pytest.approx(-2.0)


def test_nan_eingaben_fail_closed() -> None:
    """§0a (copilot-instructions.md): NaN/Inf oder leere Eingangs-HF ⇒ fail-closed."""
    decision = hf_gate_decision(
        gain_out_in=float("nan"), hf_energy_ref=8.0, hf_energy_in=1.0, gate_threshold_linear=1.02
    )
    assert decision["gate_passed"] is False
    assert decision["fail_closed"] is True
    assert decision["gain_implausible"] is True
    decision_leer = hf_gate_decision(gain_out_in=1.5, hf_energy_ref=8.0, hf_energy_in=0.0, gate_threshold_linear=1.02)
    assert decision_leer["gate_passed"] is False
    assert decision_leer["fail_closed"] is True


def test_zeugen_nan_werden_zu_none() -> None:
    """NaN-Zeugen werden report-fähig als None geführt, finite bleiben erhalten."""
    decision = hf_gate_decision(
        gain_out_in=4.0,
        hf_energy_ref=8.0,
        hf_energy_in=1.0,
        gate_threshold_linear=1.02,
        hnr_in_db=float("nan"),
        hnr_out_db=15.0,
        musik_mos_in=4.0,
        musik_mos_out=float("inf"),
    )
    witnesses = decision["witnesses"]
    assert witnesses["hnr_delta_db"] is None
    assert witnesses["musik_mos_delta"] is None
    assert decision["gate_passed"] is True  # Zeugen entscheiden nicht (§8a, hoerordnung.instructions.md)


def test_entscheidung_ist_json_serialisierbar() -> None:
    """Der Report-Block ist ohne Sonderbehandlung JSON-serialisierbar (None/Float/bool)."""
    decision = hf_gate_decision(gain_out_in=4.0, hf_energy_ref=8.0, hf_energy_in=1.0, gate_threshold_linear=1.02)
    text = json.dumps({"entscheidung": decision})
    assert '"gate_passed": true' in text
    assert '"zeugen_entscheiden_nicht": true' in text
