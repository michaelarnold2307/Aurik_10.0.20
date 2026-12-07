"""scripts/erstelle_witness_kopf_hoerproben.py — §4-Hörproben für die Witness-Kopf-Kanäle.

D-K3-95-Folge (2026-11-15), Produktions-Parität-Neubau (2026-11-28). Erzeugt
deterministische A/B-Proben-Paare für die Hör-Instanz (§4-Verfahren):
A = voller Schadens-Song MIT musikalischem Kontext (unverändert),
B = derselbe Song, wobei die Defekt-Region durch den gate-bestandenen
Witness-Kopf (Produktions-DSP-Modul, Trigger-Maske + Never-worsen) ersetzt ist.

Befund 28.11. (drei Runden der Hör-Instanz): die Vorgänger-Versionen waren
nicht hörbar — (a) nackte 0,1-s-Regionen ohne Kontext, (b) 1-s-Fenster, deren
reparierte Seite nach Pegel-Ausgleich zum immergleichen Verstärkungs-Rauschen
wurde, (c) Voll-Song-Anwendung ohne Trigger (Module feuern nur auf detektierten
Regionen). Diese Fassung baut das Fenster aus dem VOLLEN Song um die
Manifest-Region (start/end-Offsets) und wendet das Modul nur auf das 1-s-
Regions-Fenster an — exakt die Produktions-Semantik (gefensterte Anwendung).

Verblindet über manifest.jsonl (Zuordnung A/B → Kondition, Seed 42) — die
Hör-Instanz sieht nur die Nummern. Pegel-Ausgleich beider Seiten auf Ziel-RMS
0,15 mit Peak-Deckel 0,95 (Hörordnung §7 (hoerordnung.instructions.md):
Lautheit entscheidet nicht). CPU-only, Seed 42 (§G5 (copilot-instructions.md)),
kein Flag-Flip, keine Verdrahtung berührt.

Befund 2026-12-07 (D-K3-151): Die Voll-Song-Quellen der k398-Regionen existieren
nicht mehr — VOLL_SONG_BASE enthält nur 10-s-Schadens-Fenster, die Manifest-
Offsets liegen außerhalb. Fallback: Ausschnitt-Modus mit deterministischer
Trigger-Suche (Mitte zuerst, dann aufsteigend), §V6-warning.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Callable
from datetime import date
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

logger = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from backend.core.dsp.witness_kopf_clicks import witness_kopf_clicks
from backend.core.dsp.witness_kopf_compression import witness_kopf_compression_artifacts
from backend.core.dsp.witness_kopf_dropout_head import witness_kopf_dropout_head_contact
from backend.core.dsp.witness_kopf_dropout_oxide import witness_kopf_dropout_oxide
from backend.core.dsp.witness_kopf_dropouts import witness_kopf_dropouts
from backend.core.dsp.witness_kopf_dynamic_compression import witness_kopf_dynamic_compression_excess
from backend.core.dsp.witness_kopf_groove_echo import witness_kopf_groove_echo
from backend.core.dsp.witness_kopf_hum import witness_kopf_hum
from backend.core.dsp.witness_kopf_jitter import witness_kopf_jitter_artifacts
from backend.core.dsp.witness_kopf_phase_rotation import witness_kopf_phase_rotation
from backend.core.dsp.witness_kopf_sibilance import witness_kopf_sibilance
from backend.core.dsp.witness_kopf_sticky_shed import witness_kopf_sticky_shed_residue
from backend.core.dsp.witness_kopf_tape_head import witness_kopf_tape_head_level_dip
from backend.core.dsp.witness_kopf_tape_head_clog import witness_kopf_tape_head_clog
from backend.core.dsp.witness_kopf_tape_splice_artifact import witness_kopf_tape_splice_artifact
from backend.core.dsp.witness_kopf_transport_bump import witness_kopf_transport_bump
from backend.core.dsp.witness_kopf_wow import witness_kopf_wow

MANIFEST = _ROOT / "data" / "klassen_paare" / "manifest.jsonl"
AUSGANG_BASE = _ROOT / "study_stimuli" / "hoerproben" / "witness_kopf"
# Voll-Song-Quellen der k398-Witness-Regionen: 10-s-Schadens-Fenster (48 kHz).
VOLL_SONG_BASE = Path.home() / "Musik" / "schadens_proben_k398"
# Rezept-Schaden für Kanäle, deren Witness-Modul auf clipping/kassette nicht
# triggert (D-K3-151-Folge 2026-12-07): zusätzliche 10-s-Schadens-Fenster aus
# `scripts/erstelle_schadens_proben.py --nur-schaden`.
RECEPT_BASE = Path.home() / "Musik" / "schadens_proben_k398_rezepte"
REZEPT_SUCHE: dict[str, tuple[str, ...]] = {
    "transport_bump": ("verzerrung", "kammfilter", "kassette", "vinyl", "dropout"),
    "tape_head_level_dip": ("amp_drift", "kassette", "vinyl"),
    "dropout_head_contact": ("dropout", "vinyl", "kassette"),
    "dropouts": ("dropout", "vinyl", "kassette"),
    "dropout_oxide": ("dropout", "vinyl", "kassette"),
    "tape_splice_artifact": ("dropout", "clicks", "kassette"),
}
SR = 44100
SR_QUELLE = 48000
SEED = 42
SCHEMA = "aurik.hoerproben_witness_kopf/1"
KONTEXT_S = 2.5  # Sekunden Kontext je Seite um die Region (→ ~5-s-Fenster)
CROSSFADE_S = 0.010  # 10-ms-Linear-Crossfade an den Splice-Kanten

KANAELE = frozenset(
    {
        "groove_echo",
        "tape_head_level_dip",
        "clicks",
        "compression_artifacts",
        "tape_head_clog",
        "phase_rotation",
        "sibilance",
        "transport_bump",
        "hum",
        "wow",
        "sticky_shed_residue",
        "dynamic_compression_excess",
        "dropouts",
        "dropout_oxide",
        "dropout_head_contact",
        "tape_splice_artifact",
        "jitter_artifacts",
    }
)

_LADE_FUNKTIONEN: dict[str, Callable] = {
    "clicks": witness_kopf_clicks,
    "compression_artifacts": witness_kopf_compression_artifacts,
    "dropout_head_contact": witness_kopf_dropout_head_contact,
    "dropout_oxide": witness_kopf_dropout_oxide,
    "dropouts": witness_kopf_dropouts,
    "dynamic_compression_excess": witness_kopf_dynamic_compression_excess,
    "groove_echo": witness_kopf_groove_echo,
    "hum": witness_kopf_hum,
    "jitter_artifacts": witness_kopf_jitter_artifacts,
    "phase_rotation": witness_kopf_phase_rotation,
    "sibilance": witness_kopf_sibilance,
    "sticky_shed_residue": witness_kopf_sticky_shed_residue,
    "tape_head_level_dip": witness_kopf_tape_head_level_dip,
    "tape_head_clog": witness_kopf_tape_head_clog,
    "tape_splice_artifact": witness_kopf_tape_splice_artifact,
    "transport_bump": witness_kopf_transport_bump,
    "wow": witness_kopf_wow,
}


def _parse_klassen(wert: str) -> list[str]:
    klassen = [k.strip() for k in wert.split(",") if k.strip()]
    unbekannt = [k for k in klassen if k not in KANAELE]
    if unbekannt:
        raise argparse.ArgumentTypeError(f"Unbekannte Klassen: {', '.join(unbekannt)}")
    return klassen


def _lade_funktion(klasse: str) -> Callable:
    fun = _LADE_FUNKTIONEN.get(klasse)
    if fun is None:
        raise argparse.ArgumentTypeError(f"Keine Lade-Funktion für {klasse}")
    return fun


def _lade_mono(pfad: str) -> np.ndarray:
    _res = wavfile.read(pfad)
    _sr = int(_res[0])
    d = _res[1]
    d = np.asarray(d, dtype=np.float32)
    if d.dtype == np.int16:
        d = d / 32768.0
    elif d.dtype == np.int32:
        d = d / 2147483648.0
    d = np.clip(d, -1.0, 1.0)
    if d.ndim == 2:
        d = d.mean(axis=1)
    return np.asarray(d, dtype=np.float32)


def _schreibe_wav(pfad: Path, x: np.ndarray) -> None:
    x = np.clip(x, -1.0, 1.0)
    wavfile.write(str(pfad), SR, (x * 32767.0).astype(np.int16))


def _splice(basis: np.ndarray, ersatz: np.ndarray, von: int, fade_n: int) -> np.ndarray:
    """Ersetzt basis[von:von+len(ersatz)] durch ersatz mit Linear-Crossfade."""
    out = basis.copy()
    n = min(len(ersatz), len(basis) - von)
    if n <= 0:
        return out
    fade_n = max(0, min(fade_n, n // 2))
    seg = ersatz[:n].astype(np.float32)
    if fade_n > 0:
        rampe = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
        seg[:fade_n] = seg[:fade_n] * rampe + basis[von : von + fade_n] * (1.0 - rampe)
        seg[-fade_n:] = seg[-fade_n:] * rampe[::-1] + basis[von + n - fade_n : von + n] * (1.0 - rampe[::-1])
    out[von : von + n] = seg
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--klassen",
        type=_parse_klassen,
        default=["groove_echo", "tape_head_level_dip"],
        help="Komma-Liste",
    )
    ap.add_argument("--paare", type=int, default=6, help="A/B-Paare je Klasse")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args(argv)

    eintraege: dict[str, list[dict]] = {}
    for line in MANIFEST.open(encoding="utf-8"):
        d = json.loads(line)
        eintraege.setdefault(d["klasse"], []).append(d)

    gesamt = {"schema": SCHEMA, "datum": date.today().isoformat(), "seed": args.seed, "klassen": {}}
    for klasse in args.klassen:
        f = _lade_funktion(klasse)
        regionen = [e for e in eintraege.get(klasse, []) if Path(e["schaden"]).is_file()]
        rng = np.random.default_rng(args.seed)
        kandidaten = [regionen[i] for i in rng.permutation(len(regionen))]
        ziel = AUSGANG_BASE / klasse
        ziel.mkdir(parents=True, exist_ok=True)
        zeilen = []
        # Ein Paar je (Titel, Rezept)-Kombination: echter Musik-Kontext.
        gesehen: set[tuple[str, str]] = set()
        for e in kandidaten:
            if len(zeilen) >= args.paare:
                break
            schluessel = (str(e["titel"]), str(e["rezept"]))
            if schluessel in gesehen:
                continue
            voll_pfad = VOLL_SONG_BASE / f"{e['titel']} ({e['rezept']}).wav"
            if not voll_pfad.is_file():
                continue
            try:
                x48 = _lade_mono(str(voll_pfad))
            except Exception as _voll_exc:
                logger.warning("VOLL_SONG-Lader fehlgeschlagen fuer %s: %s — ueberspringe Paar", voll_pfad, _voll_exc)
                continue
            # 48 kHz → Modul-Rate; Offsets mitskalieren.
            x = np.asarray(resample_poly(x48.astype(np.float64), SR, SR_QUELLE), dtype=np.float32)
            skala = float(SR) / float(SR_QUELLE)
            start = int(round(int(e["start"]) * skala))
            end = int(round(int(e["end"]) * skala))
            if 0 < start < end <= len(x):
                s0 = max(0, start - int(KONTEXT_S * SR))
                s1 = min(len(x), end + int(KONTEXT_S * SR))
                if s1 - s0 < 2 * SR:
                    continue
                fenster = x[s0:s1]
                # 1-s-Regions-Fenster (Produktions-Semantik: Modul arbeitet auf dem
                # detektierten Regionen-Fenster, nicht auf dem Voll-Song).
                mitte = (start + end) // 2
                r0 = max(0, mitte - SR // 2)
                r1 = min(len(x), mitte + SR // 2)
                region = np.pad(x[r0:r1], (max(0, SR // 2 - mitte), max(0, mitte + SR // 2 - len(x))))
                region = np.asarray(region[:SR], dtype=np.float32)
                repariert = f(region, SR)
                if repariert is None:
                    # Trigger ohne Gewinn/Never-worsen ⇒ nur WIRKSAME Paare.
                    continue
                repariert = np.asarray(repariert, dtype=np.float32).reshape(-1)[:SR]
                if np.array_equal(repariert, region):
                    continue
                # Splice in das Kontext-Fenster (10-ms-Crossfade).
                von = r0 - s0
                b = _splice(fenster, repariert, von, int(CROSSFADE_S * SR))
            else:
                # Fallback (2026-12-07, D-K3-151): Voll-Song-Quellen der k398-
                # Regionen fehlen; VOLL_SONG_BASE enthält nur 10-s-Schadens-Fenster,
                # die Manifest-Offsets liegen außerhalb. Ausschnitt-Modus: der
                # 10-s-Ausschnitt IST der Schadens-Kontext (A); das Witness-Modul
                # wird deterministisch auf 1-s-Fenstern gesucht (Mitte zuerst,
                # dann aufsteigend), gespleißt wird an der ersten Trigger-Position.
                # §V6 (copilot-instructions.md): Fallback mit warning + Begründung.
                logger.warning(
                    "Voll-Song-Fenster %d..%d liegt ausserhalb der Quelle %s (%d Samples): "
                    "Ausschnitt-Modus mit Trigger-Suche (D-K3-151)",
                    start,
                    end,
                    voll_pfad.name,
                    len(x),
                )
                # Quellen-Reihenfolge deterministisch: zuerst der direkte
                # 10-s-Ausschnitt des Manifest-Eintrags, dann die Rezept-Fenster
                # der Klasse (REZEPT_SUCHE). Erste Quelle mit Trigger liefert das
                # Paar; A = diese Quelle (Schadens-Kontext), B = Witness-Reparatur
                # an der Trigger-Position (10-ms-Crossfade).
                quellen: list[tuple[str, np.ndarray]] = [(voll_pfad.name, x)]
                for rezept in REZEPT_SUCHE.get(klasse, ()):
                    alt = RECEPT_BASE / f"{e['titel']} ({rezept}).wav"
                    if not alt.is_file():
                        continue
                    try:
                        _x48 = _lade_mono(str(alt))
                        _x = np.asarray(resample_poly(_x48.astype(np.float64), SR, SR_QUELLE), dtype=np.float32)
                    except Exception as _rezept_exc:
                        logger.warning("Rezept-Quelle %s nicht ladbar: %s", alt, _rezept_exc)
                        continue
                    if len(_x) >= 2 * SR:
                        quellen.append((alt.name, _x))
                fund = None
                for _name, _x in quellen:
                    _schritt = SR // 2
                    _mitte = max(0, min(len(_x) - SR, len(_x) // 2))
                    _kandidaten = list(range(_mitte, -1, -_schritt)) + list(
                        range(_mitte + _schritt, len(_x) - SR + 1, _schritt)
                    )
                    for r0 in _kandidaten:
                        if r0 < 0 or r0 + SR > len(_x):
                            continue
                        region = np.asarray(_x[r0 : r0 + SR], dtype=np.float32)
                        repariert = f(region, SR)
                        if repariert is None:
                            continue
                        repariert = np.asarray(repariert, dtype=np.float32).reshape(-1)[:SR]
                        if np.array_equal(repariert, region):
                            continue
                        fund = (_x, r0, repariert)
                        break
                    if fund is not None:
                        break
                if fund is None:
                    continue
                fenster, von, repariert = fund
                b = _splice(fenster, repariert, von, int(CROSSFADE_S * SR))
            # Gemeinsames Lautheits-Normalisieren BEIDER Seiten (Befund 28.11.):
            # A (Schaden-Fenster) ist teils vollgesättigt (rms ≈ 0,97, Peak 1,0)
            # und bis zu ~6 dB lauter als B — Lautheit entscheidet nicht
            # (Hörordnung §7 (hoerordnung.instructions.md)). Beide Seiten auf
            # Ziel-RMS 0,15 (Peak-Deckel 0,95) — der Charakter-Unterschied
            # (Defekt vs. repariert) bleibt vollständig hörbar.
            for _arr in (fenster, b):
                _r = float(np.sqrt(np.mean(_arr.astype(np.float64) ** 2) + 1e-12))
                _pk = float(np.max(np.abs(_arr))) + 1e-12
                if _r > 1e-9:
                    _g = min(0.15 / _r, 0.95 / _pk)
                    _arr *= float(_g)
            n = len(zeilen) + 1
            a_pfad = ziel / f"probe{n:02d}_a.wav"
            b_pfad = ziel / f"probe{n:02d}_b.wav"
            _schreibe_wav(a_pfad, fenster)
            _schreibe_wav(b_pfad, b)
            zeilen.append(
                {
                    "probe": n,
                    "a": str(a_pfad.relative_to(_ROOT)),
                    "b": str(b_pfad.relative_to(_ROOT)),
                    "titel": e["titel"],
                }
            )
            gesehen.add(schluessel)
        (ziel / "manifest.jsonl").write_text(
            "\n".join(json.dumps(z, ensure_ascii=False) for z in zeilen) + "\n", encoding="utf-8"
        )
        gesamt["klassen"][klasse] = {"paare": len(zeilen), "ziel": str(ziel.relative_to(_ROOT))}
        print(json.dumps({klasse: gesamt["klassen"][klasse]}, ensure_ascii=False))
    beleg = _ROOT / "docs" / "reports" / "current" / f"{date.today().isoformat()}_hoerproben_witness_kopf.json"
    beleg.write_text(json.dumps(gesamt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Beleg: {beleg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
