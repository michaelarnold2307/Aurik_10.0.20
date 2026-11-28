# D2-Runde 2: Echtes Clipping gemessen — Algorithmus-Defizit bestätigt, Flach-Top vs. Energie aufgeschlüsselt

**Datum:** 2026-11-27 (nachts) · **Material:** regenerierter DRT-Clipping-Korpus
(adaptives np.clip, 93. Perzentil, pinned 3,5 %, Scanner: CLIPPING sev 0,500 / 352 Regionen)

## 1. Q-Nachmessung auf echtem Clipping (frische Pipeline-Renderings)

Q-Werte (10 Titel): −0,527 … +0,013 · **Q-Median −0,044** · Ziel 0,5 erreicht: **0/10**
→ Die Pipeline repariert echtes Clipping nicht (Q ≈ 0, teils negativ = Störung
an den Clipping-Regionen). (Rollback-Quote der Renderings erklärt den
Null-Anteil: nie-werden-Arbiter verwirft Verarbeitung ⇒ Ausgabe = Eingang.)

## 2. Deklipper allein (erzwungen, volle Stärke)

`declip_applied=False, reason=never_worsen_proxy` — der interne Veto schlägt
auch auf echtem Clipping zu. Zur Klärung: PCHIP direkt erzwungen, gemessen:

| Größe | Ergebnis |
|---|---|
| Audio-Änderung | maxdiff 0,169 (deutlich) |
| Harmonik-Proxy | +0,0002 (flach) |
| **Q (PCHIP erzwungen)** | **0,000** (delta 0,000) |
| `delta_flat_top` je Region | **+0,047 … +0,086** (Plateaus verschwinden!) |

**Aufschlüsselung:** PCHIP entfernt die flachen Plateaus (flat_top-Delta
positiv), lässt aber die Verzerrungs-Energie unangetastet (Hauptmetrik 0,
Proxy flach). Die hörbare Clipping-Schärfe entsteht an den Clip-Punkten
(Verzerrung), nicht durch die flachen Tops — **Interpolation glättet die
Oberfläche, rekonstruiert aber nicht die Wellenform.**

## 3. Drei Instanzen stimmen überein (und eine ist offen)

| Instanz | Urteil |
|---|---|
| Metrik (defektlast_lang) | keine Verbesserung |
| Harmonik-Proxy (interne Veto) | keine Verbesserung — **Veto ist ehrlich** |
| Q-Formel-Hinweis (D-K4-9) | „Richtungs-Zertifizierung über Hör-Labels erforderlich" — **offen** |
| Mensch (Hörprobe 27.11.) | „Artefakte kaum reduziert" (auf Sättigungs-Material) |

## 4. Konsequenz (die Reparatur-Offensive hat jetzt eine klare Baustelle)

1. **Algorithmus ersetzen:** echtes Declipping = Wellenform-Rekonstruktion
   (ML-Declipping, z. B. Siganet/EFDN-artige Modelle) — die vorhandenen
   Kandidaten (PCHIP/Sparse/ASPADE/CQT-Diff) sind Interpolatoren und
   prinzipiell zu schwach. Bestand in `models/` prüfen; ggf. Modell
   trainieren (DRT-Korpus + Clean-Referenzen sind jetzt Trainings-/Validierungs-
   geeignet!).
2. **Hör-Zertifizierung (D-K4-9):** A/B „Schaden vs. PCHIP-repariert" auf
   echtem Clipping — ob der Mensch trotz flacher Metrik eine Verbesserung
   hört. Falls ja: Metrik kalibrieren; falls nein: PCHIP-Ende bestätigt.
3. **Veto-Logik bleibt** (sie ist durch Metrik + Proxy doppelt gedeckt).
