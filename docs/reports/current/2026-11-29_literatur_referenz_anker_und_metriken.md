# Literatur-Beleg: Referenz-Ankerung am Schaden, referenzfreie Metriken und psychoakustische Maskierung

**Datum:** 2026-11-29 · **Anlass:** Phantom-Delta-Befund (Bericht
`2026-11-28_dosis_solver_wohlklang_ordnung.md` §7c/§7d) — die
Ordnungs-Delta-Basis maß den Ausgang gegen den **degradierten Eingang als
Referenz** und verwandelte jede Reparatur per Konstruktion in einen
Verstoß (Authentizität = Chroma-Korrelation gegen den Schaden). Quellen per
arXiv-API abgefragt (29.11.).

## 1. Referenz-Disziplin: saubere Referenz oder referenzfrei — nie der Schaden

- **Torcoli, Kastner, Herre — „Objective Measures of Perceptual Audio
  Quality Reviewed: An Evaluation of Their Application Domain Dependence“**
  (IEEE/ACM TASLP 29, 2021, arXiv:2110.11438, DOI 10.1109/TASLP.2021.3069302).
  Befund: objektive Qualitätsmaße sind **anwendungsdomänen-gebunden** und
  werden außerhalb ihres Kontexts unzuverlässig; robustes auditorisches
  Modell + Domänen-Kalibrierung gegen Hör-Urteile ist die Abhilfe. → Aurik:
  Referenz-basierte Authentizität gegen den Schaden = Domänen-Fehlgebrauch.
- **Manocha, Xu, Kumar — „NORESQA: Speech Quality Assessment using
  Non-Matching References“** (arXiv:2109.08125) und **Ragano, Skoglund,
  Hines — „NOMAD: Unsupervised Learning of Perceptual Embeddings … Non-matching
  Reference Audio Quality Assessment“** (ICASSP 2024, arXiv:2309.16284):
  die ehrlichen Auswege ohne saubere Referenz — referenzfrei messen oder
  gegen eine **saubere, nicht-passende** Referenz vergleichen. Den Schaden
  selbst als Referenz zu nehmen ist in der Literatur unbekannt, weil es die
  Qualitätsrichtung invertiert.
- Standard-Metrik-Verträge (PESQ ITU-T P.862, POLQA ITU-T P.863, PEAQ
  ITU-R BS.1387) setzen durchgehend die saubere Referenz voraus; gegen eine
  degradierte Referenz degenerieren sie.

## 2. Psychoakustische Maskierung statt Mess-Null (unsere Hörordnung ist SOTA-konform)

- **Záviška, Rajmic, Schimmel — „Psychoacoustically Motivated Audio
  Declipping Based on Weighted ℓ1 Minimization“** (TSP 2019,
  arXiv:1905.00628): Gewichtung des Restaurations-Fehlers mit **absoluter
  Hörschwelle und globaler Maskierungsschwelle**; konkurriert damit mit dem
  SOTA. → Entspricht Hörordnung §4 „Maskierungsschwelle statt Mess-Null“
  und der §5b.4-Schwellen-Kalibrierung.

## 3. Mehr-Metriken-Disziplin + Musik-geeignete Maße

- **Záviška, Rajmic, Ozerov, Rencker — „A survey and an extensive
  evaluation of popular audio declipping methods“** (IEEE JSTSP 15(1),
  2021, arXiv:2007.07663) und **Gaultier, Kitić, Gribonval, Bertin —
  „Sparsity-based audio declipping methods: selected overview, new
  algorithms, and large-scale evaluation“** (arXiv:2005.10228): messen
  bewusst SDR **plus** perzeptive Metriken **plus** formelle Hörtests —
  kein Metrik-Monopol (Metrik-Blindheit wie Auriks D-K3-95/97 ist die
  bekannte Motivation).
- **Chinen, Lim, Skoglund, Gureev, O‘Gorman, Hines — „ViSQOL v3: An Open
  Source Production Ready Objective Speech and Audio Metric“** (QoMEX 2020,
  arXiv:2004.09584): etabliertes Musik-geeignetes perzeptives Maß; aus
  diesem Umfeld stammt die Linie „Sprach-Metriken (PESQ) sind für Musik
  ungeeignet“.

## 4. ML-Geschwisterfehler: Regression auf den Schaden

- **Tzinis, Adi, Ithapu, Xu, Smaragdis, Kumar — „RemixIT: Continual
  self-training of speech enhancement models via bootstrapped remixing“**
  (IEEE JSTSP 2022, arXiv:2202.08862): selbstüberwachtes Training aus
  degradierten Pseudo-Targets muss explizit gegen die Konvergenz zum
  Schaden abgesichert werden — die Trainings-Seite desselben Fehlers, den
  Auriks Enforcer gemacht hat (am Schaden geankerte Zielfunktion → Kollaps).

## 5. Verschreibung für Aurik (Literatur → umgesetzt)

1. Nie der Schaden als Qualitäts-Referenz → **umgesetzt 29.11.**
   (WO-Delta-Basis: beide Seiten `reference=None`; Pins
   `tests/unit/test_wo_delta_basis_gleichmessung.py`).
2. Hörbarkeits-/Maskierungsschwellen statt Abweichungs-Null → Hörordnung
   Ebene 2 + §5b.4-Kurve (bestehend).
3. Mehrere Zeugen + Hör-Kalibrierung → D-K4-9 (Hör-Zertifizierung der
   Ziel-Metriken, offen) + MUSHRA-Kalibrierung (n=150, 28.11.).
