# EdgeAI – Systematischer Optimierungsplan für Bildverarbeitung und Erkennung

> Vorgabe des Projektverantwortlichen (übernommen wie vorgegeben, nur Markdown-Formatierung).
> Umsetzungsstand: [`image_optimization_experiments.md`](image_optimization_experiments.md) ·
> Baseline: [`image_optimization_baseline.md`](image_optimization_baseline.md) ·
> Fehlerkatalog: [`image_failure_catalog.md`](image_failure_catalog.md) ·
> Vergleichsberichte: [`evaluation_runs/`](evaluation_runs/) ·
> Abschlussbericht: [`image_optimization_final.md`](image_optimization_final.md)

## 0. Ziel

Das bestehende EdgeAI-System zur visuellen Qualitätsprüfung von Metallbauteilen soll systematisch hinsichtlich
Erkennungsqualität, Robustheit und Bildverarbeitung verbessert werden. Nicht einfach möglichst viele Filter einbauen,
sondern jede Änderung experimentell prüfen:

```
Baseline → eine gezielte Änderung → Tests → Messwerte → Vergleich mit Baseline
→ Verbesserung? ja: übernehmen / nein: verwerfen → nächster Versuch
```

Die bestehende funktionierende Erkennung darf nicht durch unkontrollierte Änderungen verschlechtert werden.

## 1. Grundprinzipien

**1.1 Eine Änderung pro Experiment.** Niemals gleichzeitig CLAHE, Sharpening, neue Thresholds, neue Morphologie, neue
Edge Detection, neue PCA-Parameter einführen. Pro Experiment genau eine fachlich klar definierte Änderung; Ausnahme:
technisch untrennbar zusammengehörende Änderungen.

## 2. Zuerst den aktuellen Zustand sichern

Repository analysieren, Git-Stand sichern, Tests, Linting, Typprüfung, bestehende Evaluation ausführen, Ergebnisse
dokumentieren (`git status`, `git rev-parse HEAD`, `pytest`, `ruff check .`, `mypy .`, `qc evaluate --synthetic`).
Die aktuelle Version ist die Baseline.

## 3. Baseline unveränderlich dokumentieren

`docs/image_optimization_baseline.md`: Commit, Python-/OpenCV-/NumPy-Version, Konfiguration, Kameraeinstellungen,
Testdaten, Anzahl Good Parts und Defekte, Erkennungsraten, False Positives, False Negatives, Laufzeit, relevante
Methodenscores. Die Baseline darf später nicht überschrieben werden.

## 4. Reproduzierbarer Testdatensatz

* **Dataset A – Good Parts:** nur fehlerfreie Teile (False-Positive-Rate).
* **Dataset B – Defekte** mit bekannter Ground Truth (Defekttyp je Bild).
* **Dataset C – schwierige Fälle:** leichte Beleuchtungsänderungen, unterschiedliche Position, kleine Rotation,
  leichte Verschmutzung, schwache Kratzer, kleine Geometrieabweichungen, Grenzfälle, leicht unscharfe Bilder,
  unterschiedliche Reflexionen. Darf nicht zum Optimieren einzelner Parameter missbraucht werden – unabhängige
  Robustheitsprüfung.

## 5. Aufteilung

Teach-in (Good) → Modell; Validation → Parameter auswählen; Final Test → endgültige Bewertung (etwa 70/15/15).
Der Final-Test darf während der Optimierung nicht verwendet werden.

## 6. Ground Truth

Je Bild `expected = OK` oder `expected = NOK` + `defect_type`. Auswertung: TP, TN, FP, FN.

## 7. Kennzahlen

Accuracy = (TP+TN)/alle, Precision = TP/(TP+FP), Recall = TP/(TP+FN). Für die Qualitätsprüfung ist besonders der
Recall wichtig.

## 8. Pro Defekttyp messen

Welche Defekte sind das eigentliche Problem?

## 9. Laufzeit messen

Capture, Preprocessing, Alignment, Geometry, Diff, PCA, Fusion, Gesamtzeit; CPU, RAM – besonders auf dem
Raspberry Pi 3. „Recall +1 %, CPU +300 %“ ist möglicherweise keine gute Änderung.

## 10. Experiment-Log

`docs/image_optimization_experiments.md`; jedes Experiment mit ID (IMG-001 …): Änderung, Parameter, Hypothese,
Baseline, Ergebnis, Entscheidung (BEHALTEN / VERWERFEN) mit Grund.

## 11.–14. PHASE 1 – Kamera und Rohbild

Fokus (manuell, Autofokus, Fokusposition, Schärfe bei Bewegung; Sharpness Score z. B. Laplacian-Varianz – nicht
einfach den höchsten Wert wählen, der kann Rauschen bedeuten). Belichtungszeit (lang/mittel/kurz; Bewegungsunschärfe
vs. Helligkeit, Kanten, Erkennung, Rauschen). Gain (Gain ↑ → Noise ↑). Beleuchtung (Front, diffus, seitlich,
Backlight) – jede Variante ein eigenes Experiment.

## 15.–18. PHASE 2 – Rauschunterdrückung

Gaussian Blur (3×3, 5×5; Gefahr: kleine Defekte verschwinden), Median (3, 5), Bilateral (5, 50, 50; CPU-Kosten auf dem
Pi). Jede Filterung einzeln bewerten (Recall, FP, Laufzeit); die beste Bildqualität ist nicht automatisch die beste
Erkennung.

## 19.–20. PHASE 3 – Kontrast

CLAHE (clipLimit 1.5/2.0/3.0, tileGrid 4×4/8×8; Kratzer, Verfärbungen, Kanten, FP), Histogram Equalization – nur wenn
es tatsächlich hilft.

## 21.–22. PHASE 4 – Schärfung

Unsharp Mask (alpha 1.1/1.3/1.5 kontrolliert variieren; Noise und FP beobachten), Laplacian Sharpening – nur wenn
messbar hilfreich.

## 23.–25. PHASE 5 – Kanten

Sobel, Scharr, Canny (mehrere Threshold-Strategien).

## 26.–28. PHASE 6 – Morphologie

Opening (3×3, 5×5), Closing, morphologischer Gradient.

## 29.–31. PHASE 7 – Segmentierung

Otsu als Baseline; Adaptive / Gaussian Adaptive Threshold; Konturmerkmale (Fläche, Umfang, Bounding Box, Rotated
Box, Convex Hull, Solidity, Circularity).

## 32.–36. PHASE 8 – Geometrie

Außenkontur (Contour-, Hausdorff-, Chamfer-Distanz), Distance Transform, Löcher (Zentrum, Durchmesser, Fläche,
Circularity), Lochposition dx/dy gegen gelernte Verteilung, Durchmesser mit mean/std/min/max → robuste Toleranzen;
bestehende Regelstruktur nicht ungeprüft ersetzen.

## 37.–38. PHASE 9 – Robuste Statistik

Mean/Std vs. Median/MAD, Trimmed Mean, Perzentile. Teach-in-Qualität: Schärfe, Position, Größe, Helligkeit,
Kontrast, Kantenqualität; ein schlechtes Teach-in-Bild darf das Modell nicht unbemerkt verschlechtern.

## 39.–41. PHASE 10 – Alignment

Separat evaluieren (Alignment-Fehler); 360°-Suche (Winkelschritte, Laufzeit, Genauigkeit – nicht einfach feinere
Schritte, wenn die Pi-Performance stark sinkt); Subpixel (ECC).

## 42.–43. PHASE 11 – Diff

Zusammenhängende Flächen, Maximum, Median, Perzentile, lokale Abweichung; lokale statt globale Schwellen
(Toleranzkarte) – sehr sorgfältig gegen FP und FN testen.

## 44.–46. PHASE 12 – PCA

Dimension/Varianzanteil; Repräsentationen (Grau, normiert, Kanten, CLAHE) einzeln; Verteilungen des
Reconstruction Errors für Good und Defekt – möglichst geringe Überlappung.

## 47. PHASE 13 – Fusion

Welche Methode erkennt welchen Defekt? Die bestehende Regel (starker Einzelbefund oder mehrere schwächere) ist
sinnvoll; keinen komplexen ML-Klassifikator davorsetzen; zuerst bessere Eingangsdaten.

## 48. PHASE 14 – Multi-Shot

Wann reicht Shot 1, wann 3? Scores je Shot speichern (Unsicherheit aus Bild oder Modell?).

## 49.–51. PHASE 15 – Bildqualität automatisch bewerten (Quality Gate)

Sharpness, Helligkeit, Kontrast, Hintergrund, Teilegröße, Kantenstärke, Bewegungsunschärfe; bei schlechter Qualität
`NOT_INSPECTED / RETAKE` statt NOK. Schwellen aus echten Good-Bildern lernen, nicht ausdenken.

## PHASE 16 – Robustheitstests

Position ±1/2/5 px, Rotation ±0.5/1/2°, Helligkeit ±10/20 %, Kontrast, Blur, Noise, Skalierung 99–101 %.

## 52. PHASE 17 – Defekt-Stresstest und Detection Limit

Defektstärke je Typ variieren → Detection Curve; ab welcher Abweichung wird zuverlässig erkannt?

## PHASE 18 – Regression Tests

Jede übernommene Verbesserung bekommt einen Regressionstest (was sie verbessert, was sie nicht verschlechtern darf).

## 53. PHASE 19 – Raspberry-Pi-Test

Erst akzeptiert, wenn es auf der Zielhardware funktioniert (Pi 3, gleiche Kamera/Konfiguration/Daten): FPS, CPU, RAM,
Inspektionszeit, Temperatur, Stabilität; Speicherverbrauch, keine unnötigen Bildkopien.

## 54. Keine unnötigen Deep-Learning-Modelle

Kein YOLO/CNN/Transformer als erster Schritt; erst die vorhandene Pipeline optimieren.

## 55. PHASE 20 – Automatische Experimentauswertung

Reproduzierbarer Evaluationsbefehl: Daten laden, Modell trainieren, Vorhersagen, Confusion Matrix, Precision,
Recall, FP, FN, Laufzeit, Markdown nach `docs/evaluation_runs/IMG-xxx.md` mit Vergleichsreport (Baseline vs. neu,
Δ) und Entscheidung KEEP/REJECT.

## 56. Entscheidungsregeln

* **KEEP:** Erkennung besser oder gleich, FP nicht relevant schlechter, keine wichtige Defektklasse schlechter,
  Laufzeit akzeptabel, Regressionstests bestehen.
* **REJECT:** wichtige Defekte schlechter, FN steigen, Good Parts deutlich häufiger NOK, Pi-Performance unbrauchbar,
  nicht reproduzierbar.
* **INVESTIGATE:** Gesamtwert besser, aber eine Defektklasse deutlich schlechter → nicht automatisch übernehmen.

## 57.–58. Keine Toleranz-Tricks, kein Test-Overfitting

Keine ±0.005-Regeln, keine Rundungstricks, keine Testdatenmanipulation, keine Thresholds für einzelne Testbilder. Wird
ein Parameter wegen eines bestimmten Bildes geändert: auf unbekannten Bildern prüfen, sonst verwerfen.

## 59.–61. Visualisierung, Priorisierung, Fehlerkatalog

Interessante Fehlerfälle als Bilder speichern (original, normalized, sharpened, edges, contour, diff, result.json).
Priorität: 1. False Negatives, 2. kritische Geometriefehler, 3. False Positives, 4. schwache Oberflächendefekte,
5. Performance, 6. kosmetische Bildqualität. Fehlerkatalog `docs/image_failure_catalog.md` (FAIL-xxx).

## 62.–63. Nächste Hypothese, endgültige Pipeline

Nur übernehmen, was experimentell einen Vorteil bringt; eine Zielpipeline darf nicht vorausgesetzt werden.

## 64. Abschluss-Evaluation

Final-Test genau einmal mit der finalen Version: Accuracy, Precision, Recall, FPR, FNR, Erkennung pro Defekttyp,
Laufzeit, RAM, CPU, Pi-Performance – Baseline vs. Final.

## 65.–68. Entwicklungsprozess, Schutz bestehender Funktionen, Git

Hypothese → Implementierung → Test → Vergleich → Entscheidung → Dokumentation; bei Verschlechterung zurücksetzen.
Nicht unbeabsichtigt verändern: Teach-in, Reference Screening, Alignment, Geometry, Diff, PCA, Fusion, Multi-Shot,
Continuous Improvement, Release Check, Drift Monitoring, Security, Logging. Jedes Experiment ein Commit.
Selbstständig arbeiten; bei Architekturänderungen, Datenformatänderungen oder Änderungen an fachlichen
Erkennungsregeln vorher stoppen und berichten.

## 69. Priorisierte Reihenfolge

01 Baseline · 02 Dataset/Ground Truth · 03 Kamera-Fokus · 04 Belichtungszeit · 05 Gain · 06 Bildqualitäts-Metriken ·
07 Gaussian · 08 Median · 09 Bilateral · 10 CLAHE · 11 Histogram Equalization · 12 Unsharp Mask · 13 Laplacian ·
14 Sobel · 15 Scharr · 16 Canny · 17 Opening · 18 Closing · 19 Adaptive Threshold · 20 Konturverbesserung ·
21 Geometrie-Metriken · 22 Distance Transform · 23 Kontur-Distanz · 24 Lochmessung · 25 robuste Statistik ·
26 Teach-in Quality Gate · 27 Alignment · 28 Subpixel · 29 Diff · 30 lokale Diff-Toleranzen · 31 PCA-Repräsentationen
· 32 PCA-Komponenten · 33 Fusion · 34 Multi-Shot · 35 Bildqualitätsprüfung · 36 Robustheit · 37 Defekt-Stresstest ·
38 Detection Limits · 39 Pi-Performance · 40 Regression Test · 41 Final Test · 42 Dokumentation.
Die Reihenfolge darf geändert werden, wenn die Codebasis zeigt, dass ein anderer Schritt technisch zuerst nötig ist.

## 70. Wichtigste Regel

Ziel ist nicht ein schönes Bild, sondern eine zuverlässige, reproduzierbare und auf dem Raspberry Pi performante
Trennung zwischen guten und fehlerhaften Teilen. Ein schönerer, aber nicht besser erkennender Filter wird verworfen;
ein hässlicherer, nachweislich besser erkennender kann übernommen werden.

## 71. Abschlussbericht

`docs/image_optimization_final.md`: Ausgangszustand, Testdatensatz, Baseline, alle Experimente, verworfene und
übernommene Änderungen mit Begründung, finale Pipeline, Baseline vs. Final, Erkennung pro Defekttyp, FP, FN,
Laufzeit, Pi-Ressourcen, bekannte Grenzen, Empfehlungen. Auch verworfene Experimente dokumentieren.

## 72. Endzustand

Code nicht unnötig komplizierter. Jede übernommene Verarbeitung: technisch begründet, messbar nützlich, getestet,
dokumentiert, reproduzierbar, Pi-tauglich. Wenn von zehn Experimenten drei einen echten Vorteil bringen, werden nur
diese drei übernommen – ausdrücklich ein erfolgreicher Ausgang.
