# Image optimisation plan – EdgeAI OK/NOK inspection

> Note: this file did not exist in the repository. It was created from the process and the constraints given in the
> task description (the original plan document was not available in the session). Experiment log:
> [`docs/experiments/LOG.md`](experiments/LOG.md).

## Goal

Better *real* separation between OK and NOK parts – as few false negatives (missed defects) as possible at an
acceptable false-positive rate – with sufficient performance on the Raspberry Pi. Not: nicer looking images.

## Rules

* No manipulation of test data; no thresholds tuned to single test images; no rounding/tolerance tricks.
* No overfitting to the test data: decisions are taken on the **development seeds**; the **hold-out seeds** are only
  used for the final confirmation.
* No unnecessary complexity. No deep learning before the existing OpenCV / geometry / diff / PCA pipeline has been
  optimised systematically.
* Teach-in, alignment, geometry, diff, PCA, fusion, multi-shot, continuous improvement, release check, drift
  monitoring and security must not change unintentionally (all tests must pass after every experiment).
* Changes to the detection logic or architecture beyond image pre-processing → stop and report first.

## Process per experiment

1. understand the current state → 2. baseline → 3. one hypothesis → 4. exactly one change → 5. existing tests →
6. targeted evaluation → 7. quantitative comparison with the baseline → 8. KEEP / REJECT / INVESTIGATE →
9. document → 10. KEEP: commit → 11. REJECT: revert completely → 12. choose the next experiment.

A change that improves one important defect type but worsens another is not simply kept: analyse first.

## Evaluation (`tools/img_eval.py`)

* Production configuration (config defaults: geometry + diff[norm] + pca[edges], fusion decision).
* Scenarios: part A/B front light, part A/B backlight, part C/D front light in any rotation.
* Conditions (fixed before the first experiment):
  `nominal`; `noise` (+5 grey levels sensor noise, teach-in and inspection); `blur` (defocus σ = 1 px, both);
  `drift` (lighting −20 % during inspection only); `subtle` (scratch contrast × 0.5, stain size × 0.6).
* Per scenario × condition × seed: 15 references, 40 good parts, 10 parts per defect type (8 types).
* Seeds: development `1, 2, 3` (3 × 6 × 5 × 120 = 10 800 test images); hold-out `1001, 1002`.
* Metrics: FP / FN at the fixed thresholds, per defect type; threshold-free fused score (continuous form of the
  fusion rule, NOK ⇔ score ≥ 1): AUROC, recall at the largest OK score, 95th percentile of good parts; per-method
  AUROC; image flips against the baseline; inspection time (indicative; parallel workers, single-threaded OpenCV)
  plus `timing` (sequential) for candidates.

### Decision rule

* **KEEP**: FN total decreases or the threshold-free separation (AUROC / recall@maxOK) improves clearly, FP does not
  increase beyond noise, no important defect type worsens, all tests pass, run time increase acceptable (< 15 %).
* **REJECT**: no clear benefit, or regressions.
* **INVESTIGATE**: mixed result (one defect type better, another worse) or a result that needs an explanation.

## Experiment backlog (image pre-processing only, ordered by expected value)

Order chosen *after* the baseline (see LOG.md, "Baseline analysis"). CLAHE / sharpening deliberately not first.

| ID | Area | Hypothesis (short) |
|---|---|---|
| IMG-001 … | see LOG.md | chosen from the weaknesses the baseline shows |
