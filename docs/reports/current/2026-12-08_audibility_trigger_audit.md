# Audibility-Trigger-Audit — Zielformel-Verdrahtungs-Vertrag Punkt 3 (2026-12-08)

**Norm (`.github/copilot-instructions.md`, §0-Zielformel, Prinzip 3):**
„Ein Reparatur-Eingriff (Phase/Plugin/Witness-Kopf) triggert **nur**, wenn der
Defekt über der Maskierungsschwelle hörbar ist — Standard-Eingriff = 0.“

## Befund (gemessen am Arbeitsbaum, 2026-12-08)

1. **Witness-Köpfe triggern ohne Audibility-Bezug.** Alle 17
   `backend/core/dsp/witness_kopf_*.py` aktivieren den Kopf allein auf
   `P(schaden) > threshold` (gelernte Detektor-Wahrscheinlichkeit,
   `_DEFAULT_THRESHOLD = 0.5`) plus DRT-11-Kontext-Sperre und
   Never-worsen-Guard. Ein Trigger-Fenster unter der Maskierungsschwelle
   wurde **trotzdem** repariert — Norm-Punkt 3 verletzt (Lücke D-K3-156).
   Runtime-Relevanz heute: alle Flags Default AUS; die perzeptive Schranke
   (D-K3-155) verhindert zusätzlich die Annahme ohne Hörbefund. Der
   Audibility-Trigger ist die dritte, produktionsseitige Schranke für den
   Fall des §4-Flips.
2. **Klassische NR-/Reparatur-Phasen sind bereits verdrahtet.**
   `backend/core/dsp/audibility_gate.py` (`defect_audibility`: Defekt-Δ gegen
   Kontext-Masker, ISO 11172-3 bzw. Zwicker, JND-Floor) wird von den Phasen
   01, 06, 07_harmonic, 08, 09, 19, 23, 27, 36, 43, 50, 55, 56, 59, 64 sowie
   `backend/core/defect_audibility_gate.py` als Vor-Reparatur-Trigger
   genutzt; Phase 03 (mask_ratio) und Phase 18 (masking_gain_floors) steuern
   die Stärke über den Masking-Guard; `psychoacoustics.py` trägt den
   §2.62-NR-Stopp an der Maskierungsschwelle. **Keine Lücke dort.**
3. **Declip-Pfad (phase_07_declipper, PCHIP/A-SPADE):** Trigger ist die
   physische Clip-Schwelle (|x| ≥ ~0,85) — flache Deckel sind per
   Konstruktion hörbar, solange Signalenergie vorhanden ist; ein
   Maskierungs-Bezug fehlt, ist aber für Flat-Tops zweitrangig.
   Dokumentiert, kein Sofort-Eingriff (Never-worsen + §4 bleiben maßgeblich).

## Umgesetzt (kanonisches Muster)

`backend/core/dsp/witness_kopf_clicks.py`: Je Trigger-Fenster
(`P > threshold`) entscheidet jetzt `defect_audibility(x, 44100, start, end)`
über die Hörbarkeit oberhalb der Maskierungsschwelle; subaudible Fenster
bleiben Passthrough und werden gezählt + geloggt („Audibility-Trigger
übersprungen“). Quelltext-Pin:
`tests/unit/test_witness_kopf_wiring.py::test_clicks_modul_traegt_audibility_trigger_pin`.

## Rollout-Plan (16 verbleibende Köpfe, je Modul baugleich)

compression, dropout_head, dropout_oxide, dropouts, dynamic_compression,
groove_echo, hum, jitter, phase_rotation, sibilance, sticky_shed,
tape_head_clog, tape_head, tape_splice_artifact, transport_bump, wow —
dieselbe Trigger-Erweiterung nach dem clicks-Muster; je Modul Quelltext-Pin.
Bandgrenzen (`lo_hz`/`hi_hz`) ggf. kanal-spezifisch (z. B. hum: 50–500 Hz
Band prüfen, `defect_audibility(lo_hz=..., hi_hz=...)`).

## Verifikation

- `pytest tests/unit/test_witness_kopf_wiring.py` — **9/9 grün**
- `py_compile backend/core/dsp/witness_kopf_clicks.py` — sauber
- Runtime-neutral heute: Flag `use_witness_kopf_clicks` Default AUS
  (Pin `test_witness_kopf_wiring.py::test_flag_default_aus`).
