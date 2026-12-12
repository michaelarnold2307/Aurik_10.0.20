#!/usr/bin/env python
"""Wohlklang-System-Gate — vollständige, versionsgebundene Sweep-Evidenz.

Fehlende, ungemessene, widersprüchliche oder unvollständige Belege blockieren.
Das Manifest bindet Auswahl, Eingangs-Hashes, Version, Seed und Fenster.
Ein bestandener Ganz-Titel-Sweep belegt nur dessen Ordnungs-/Rollback-Zähler,
nicht die vollständige Klang-, Modul- oder Release-Abnahme.

Verwendung: .venv_aurik/bin/python -B scripts/wohlklang_system_gate.py
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from backend.core.version import AURIK_VERSION

_REPORT_DIR = _ROOT / "docs" / "reports" / "current"
SWEEP_SCHEMA = "aurik.wohlklang-sweep/3"
CORPUS_SCHEMA = "aurik.schadensproben/2"
MIN_SWEEP_TITLES = 10


def recording_title(filename: str) -> str:
    """Normalisiert Varianten mit Defekt-Rezept auf den zugrunde liegenden Songtitel."""
    stem = Path(filename).stem
    if "(" in stem and stem.rstrip().endswith(")"):
        return stem.rsplit("(", 1)[0].rstrip()
    return stem


def _belege() -> list[Path]:
    return sorted(p for p in _REPORT_DIR.glob("*_wohlklang_ordnungs_sweep.jsonl"))


def validate_source_evidence(evidence: object, titles: list[str], sources: dict[str, str]) -> None:
    """Prüft Titel-Unabhängigkeit und vollständige zeitliche Abdeckung der Quellen."""
    if not isinstance(evidence, dict) or set(evidence) != set(titles):
        raise ValueError("Volltitel-Quellbeleg fehlt oder deckt die Auswahl nicht ab")
    source_hashes: set[str] = set()
    pcm_hashes: set[str] = set()
    for name in titles:
        entry = evidence[name]
        if not isinstance(entry, dict) or entry.get("stamm") != recording_title(name):
            raise ValueError(f"Quellbeleg hat einen abweichenden Songtitel: {name}")
        for field in ("source_sha256", "clean_pcm_sha256", "schaden_sha256"):
            value = entry.get(field)
            if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
                raise ValueError(f"Quellbeleg ohne gültigen {field}: {name}")
        if entry["schaden_sha256"] != sources[name]:
            raise ValueError(f"Quellbeleg gehört nicht zum gemessenen Schadens-Input: {name}")
        for field in ("source_sample_rate", "source_frames", "sample_rate", "frames", "channels"):
            value = entry.get(field)
            if type(value) is not int or value <= 0:
                raise ValueError(f"Quellbeleg ohne gültigen {field}: {name}")
        if (
            type(entry.get("source_start_frame")) is not int
            or entry["source_start_frame"] != 0
            or entry["channels"] not in (1, 2)
            or abs(entry["frames"] - round(entry["source_frames"] * entry["sample_rate"] / entry["source_sample_rate"]))
            > 1
        ):
            raise ValueError(f"Quellbeleg ist kein vollständiger Mono-/Stereo-Titel: {name}")
        if entry["source_sha256"] in source_hashes or entry["clean_pcm_sha256"] in pcm_hashes:
            raise ValueError("Mehrfach verwendete Quelle ist kein unabhängiger Songtitel")
        source_hashes.add(entry["source_sha256"])
        pcm_hashes.add(entry["clean_pcm_sha256"])


def measured_order_state(order: object, enforcement: object) -> tuple[bool, bool]:
    """Leitet Restverletzung und tatsächlichen Voll-Rollback aus Messfeldern ab."""
    if not isinstance(order, dict) or order.get("status") not in ("PASS", "VIOLATION"):
        raise ValueError("auswertbare Ordnungs-Messung fehlt")
    violations = order.get("violations")
    if not isinstance(violations, list) or any(not isinstance(v, dict) for v in violations):
        raise ValueError("Ordnungs-Verletzungsliste fehlt oder ist ungültig")
    if bool(violations) != (order["status"] == "VIOLATION"):
        raise ValueError("Ordnungs-Status widerspricht der Verletzungsliste")
    if not isinstance(enforcement, dict):
        raise ValueError("Enforcement-Messfelder fehlen")
    if not enforcement:
        return order["status"] == "VIOLATION", False

    applied = enforcement.get("applied")
    residual = enforcement.get("residual_violations")
    blend = enforcement.get("blend_factor")
    action = enforcement.get("action")
    if type(applied) is not bool or type(residual) is not int or residual < 0:
        raise ValueError("Enforcement-Anwendung oder Restzählung fehlt/ist ungültig")
    if (
        isinstance(blend, bool)
        or not isinstance(blend, (int, float))
        or not math.isfinite(blend)
        or not 0.0 <= blend <= 1.0
    ):
        raise ValueError("Enforcement-Blend fehlt/ist ungültig")
    if action not in ("ACCEPT", "REWEIGHT", "CAP", "ROLLBACK"):
        raise ValueError("Enforcement-Aktion fehlt/ist ungültig")
    if action == "ROLLBACK" and blend != 0.0:
        raise ValueError("ROLLBACK ohne vollständige Rücknahme")
    if action in ("ACCEPT", "REWEIGHT") and blend != 1.0:
        raise ValueError("Enforcement-Aktion widerspricht dem Blend")
    if not applied and residual != len(violations):
        raise ValueError("Nicht angewendetes Enforcement widerspricht dem Ordnungs-Befund")
    return (residual > 0 if applied else bool(violations)), applied and blend == 0.0


def read_sweep_evidence(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Liest auch einen teilfertigen Sweep; ungültige Zeilen werden nie übersprungen."""
    manifest: dict[str, Any] = {}
    rows: dict[str, dict[str, Any]] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("JSON-Objekt erforderlich")
            if not manifest:
                if row.get("schema") != SWEEP_SCHEMA:
                    raise ValueError("Sweep-Manifest fehlt; Altbelege benötigen eine Neumessung")
                titles = row.get("titles")
                if not isinstance(titles, list) or not titles or any(not isinstance(t, str) or not t for t in titles):
                    raise ValueError("nichtleere Titelauswahl fehlt")
                if len(set(titles)) != len(titles):
                    raise ValueError("Titelauswahl enthält Duplikate")
                requested = row.get("requested_pairs")
                if type(requested) is not int or requested < MIN_SWEEP_TITLES or len(titles) != requested:
                    raise ValueError("Sweep braucht die angeforderte Mindeststichprobe von 10 vollständigen Titeln")
                recording_titles = row.get("recording_titles")
                if (
                    not isinstance(recording_titles, list)
                    or len(recording_titles) != len(titles)
                    or any(not isinstance(title, str) or not title for title in recording_titles)
                    or len(set(recording_titles)) != len(recording_titles)
                    or any(recording_title(filename) != title for filename, title in zip(titles, recording_titles))
                ):
                    raise ValueError("Sweep muss mindestens zehn unterschiedliche, dateigebundene Songtitel enthalten")
                sources = row.get("sources")
                if not isinstance(sources, dict) or set(sources) != set(titles):
                    raise ValueError("Eingangs-Fingerabdrücke fehlen")
                if any(not isinstance(h, str) or not re.fullmatch(r"[0-9a-f]{64}", h) for h in sources.values()):
                    raise ValueError("ungültiger Eingangs-Fingerabdruck")
                validate_source_evidence(row.get("source_evidence"), titles, sources)
                corpus_hash = row.get("corpus_sha256")
                if not isinstance(corpus_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", corpus_hash):
                    raise ValueError("Korpus-Manifest-Fingerabdruck fehlt")
                window = row.get("window_seconds")
                if (
                    isinstance(window, bool)
                    or not isinstance(window, (int, float))
                    or not math.isfinite(window)
                    or window < 0
                ):
                    raise ValueError("Fenster-Konfiguration fehlt/ist ungültig")
                if (
                    type(row.get("seed")) is not int
                    or row["seed"] < 0
                    or not isinstance(row.get("aurik_version"), str)
                    or not row["aurik_version"].strip()
                ):
                    raise ValueError("Seed oder Aurik-Version fehlt/ist ungültig")
                manifest = row
                continue
            title = row.get("stamm")
            if not isinstance(title, str) or title not in manifest["titles"] or title in rows:
                raise ValueError("Titel nicht ausgewählt oder mehrfach gemessen")
            evidence = manifest["source_evidence"][title]
            frames = row.get("input_frames")
            channels = row.get("input_channels")
            if (
                type(frames) is not int
                or not 0 < frames <= evidence["frames"]
                or type(channels) is not int
                or channels != evidence["channels"]
                or (manifest["window_seconds"] == 0 and frames != evidence["frames"])
            ):
                raise ValueError("Gemessener Eingang deckt die belegte Länge oder Kanalzahl nicht ab")
            violation, rollback = measured_order_state(
                row.get("wohlklang_ordnung"), row.get("wohlklang_ordnung_enforcement")
            )
            if type(row.get("violiert")) is not bool or row["violiert"] != violation:
                raise ValueError("Verletzungs-Flag widerspricht den Messfeldern")
            if type(row.get("voll_rollback")) is not bool or row["voll_rollback"] != rollback:
                raise ValueError("Rollback-Flag widerspricht den Messfeldern")
            rows[title] = row
        except ValueError as exc:
            raise ValueError(f"{path.name}:{line_number}: {exc}") from exc
    if not manifest:
        raise ValueError(f"{path.name}: leerer Sweep-Beleg")
    return manifest, rows


def main() -> int:
    belege = _belege()
    if not belege:
        print("❌ Wohlklang-System-Gate: kein Sweep-Beleg vorhanden — Nachweis offen.", file=sys.stderr)
        return 1
    neuester = belege[-1]
    try:
        manifest, rows = read_sweep_evidence(neuester)
        if manifest["aurik_version"] != AURIK_VERSION:
            raise ValueError(
                f"VERSION GEÄNDERT: Beleg stammt von {manifest['aurik_version']}, aktuell ist {AURIK_VERSION} "
                "(D-K3-159: der Sweep-Beleg ist versionsgebunden, §G5 (copilot-instructions.md)). "
                "Gegenmaßnahme: Neu-Sweep unter der neuen Version einplanen "
                "(scripts/wohlklang_ordnungs_sweep.py) — der Beleg bleibt bis dahin offen, nie bestanden."
            )
        if manifest["window_seconds"] != 0:
            raise ValueError("Fenster-Messung ersetzt keinen Ganz-Titel-Sweep")
        missing = set(manifest["titles"]) - rows.keys()
        if missing:
            raise ValueError(f"{len(missing)} ausgewählte Titel ungemessen: {', '.join(sorted(missing))}")
    except (OSError, UnicodeError, ValueError) as exc:
        print(f"❌ Wohlklang-System-Gate: Nachweis offen — {exc}", file=sys.stderr)
        return 1
    verletzungen = sum(row["violiert"] for row in rows.values())
    rollbacks = sum(row["voll_rollback"] for row in rows.values())
    if verletzungen or rollbacks:
        print(
            f"❌ Wohlklang-System-Gate: {neuester.name} weist {verletzungen} Ordnungs-Verletzungen "
            f"und {rollbacks} Voll-Rollbacks aus — Zielformel-Kriterium (Zähler → 0) verletzt.",
            file=sys.stderr,
        )
        return 1
    print(
        f"✅ Wohlklang-System-Gate: {neuester.name} — {len(rows)} gemessene Titel, "
        "0 Verletzungen, 0 Voll-Rollbacks; keine Gesamtfreigabe."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
