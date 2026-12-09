# Image optimisation – experiment log

Plan: [`image_optimization_plan.md`](image_optimization_plan.md) · immutable baseline:
[`image_optimization_baseline.md`](image_optimization_baseline.md) · failure catalogue:
[`image_failure_catalog.md`](image_failure_catalog.md) · comparison reports: [`evaluation_runs/`](evaluation_runs/).
Harness: `tools/img_eval.py` (summaries in `experiments/results/`, per-image records in the git-ignored
`data/experiments/`).

## Overview

| ID | Plan step | Change | Decision | FN (dev) | FP (dev) |
|---|---|---|---|---|---|
| INF-001 | 01/02/20 | reproducible evaluation harness, dev/final seeds, difficult-case conditions | – | 839 (baseline) | 0 |
| IMG-001 | 07 Gaussian | `diff_blur` 5 → 3 | **KEEP** | 839 → 817 | 0 → 0 |
| IMG-002 | 41 Subpixel/warp | bicubic alignment warp | REJECT | 817 → 810 | 0 → 0 |
| IMG-003 | 32 PCA | `pca_size` 96 → 128 | REJECT | 817 → 825 | 0 → 0 |
| IMG-004 | 07 Gaussian | `diff_blur` 3 → 1 | REJECT | 817 → 815 | 0 → 0 |
| IMG-005 | 14 Sobel | edge pre-blur 5 × 5 → 3 × 3 | REJECT | 817 → 816 | 0 → 0 |
| IMG-006 | 10 CLAHE | diff on CLAHE image | REJECT | 817 → 1054 | 0 → 0 |
| IMG-007 | 12 Unsharp | unsharp mask (whole image) | INVESTIGATE | 817 → 781 | 0 → 0 |
| INF-002 | 26/18 | clean teach-in check | – | – | – |
| IMG-008 | 12 Unsharp | unsharp mask inside the material only, new representation `sharp` | **KEEP** | 817 → 784 | 0 → 0 |
| IMG-009 | 08 Median | 3 × 3 median instead of 3 × 3 Gaussian before the comparison | REJECT | 784 → 805 | 0 → 0 |
| IMG-010 | 09 Bilateral | bilateral filter instead of 3 × 3 Gaussian before the comparison | REJECT | 784 → 802 | 0 → 0 |
| IMG-011 | 11 Histogram equalisation | diff on the globally equalised grey image | REJECT | 784 → 1591 | 0 → 14 |
| IMG-012a | 12 Unsharp (vary) | sharpening amount 1.0 → 0.5 | REJECT | 784 → 803 | 0 → 0 |
| IMG-012b | 12 Unsharp (vary) | sharpening amount 1.0 → 1.5 | REJECT | 784 → 774 | 0 → 0 |
| IMG-013 | 13 Laplacian | Laplacian instead of unsharp detail (interior) | REJECT | 784 → 811 | 0 → 0 |
| IMG-014 | 15 Scharr | Scharr instead of Sobel in the PCA edge image | REJECT | 784 → 784 | 0 → 0 |
| IMG-015 | 31 PCA representation | `pca_representation` edges → norm | REJECT | 784 → 785 | 0 → 0 |
| IMG-016 | 31 PCA representation | `pca_representation` edges → sharp | REJECT | 784 → 786 | 0 → 0 |

Numbering note: experiment IDs are in the order the experiments were run; the plan step (section 69) is given
alongside. Phase 1 (camera) and phase 19 (Raspberry Pi) need the hardware – see the end of this file.
All runs: development seeds 1–3, 6 scenarios × 5 conditions, 10 800 test images (3 600 good, 7 200 defective);
production configuration (geometry + diff[norm] + pca[edges], fusion). Times: this x86 container, one worker per
core and single-threaded OpenCV (indicative; relative comparison only – the Pi is roughly 5–10× slower).

## INF-001 – Evaluation infrastructure (before any pipeline change)

**State found.** `qc evaluate --synthetic` trains/evaluates one seed (0), 40 good + 10 per defect, nominal
conditions only, and reports only binary rates. With the production configuration it already reaches 0 % false
alarms and 99–100 % detection under front light – a change could not show a benefit, and a 10 %-step per defect
type cannot show small regressions. No held-out data, no robustness conditions, no score margins.

**Change.** New `tools/img_eval.py` (no change to `qc/`): dev/hold-out seeds, fixed camera conditions, a "subtle
defects" variant, a continuous fused score (exact continuous form of the fusion rule), AUROC, recall at the
largest good-part score, per-image flip comparison, sequential timing.

**Reproducibility check.** Two complete runs of the baseline: bit-identical (0 image flips, all metrics equal).

## Baseline (commit before IMG-001) – `experiments/results/baseline_dev.json`

Full, immutable record: [`image_optimization_baseline.md`](image_optimization_baseline.md).

| condition | FP | FN | FPR | FNR | AUROC fused | recall@maxOK | OK p95 | ms/part |
|---|---|---|---|---|---|---|---|---|
| nominal | 0 | 144 | 0.000 | 0.100 | 0.9587 | 0.9118 | 0.404 | 13.1 |
| noise | 0 | 147 | 0.000 | 0.102 | 0.9571 | 0.9104 | 0.388 | 12.6 |
| blur | 0 | 161 | 0.000 | 0.112 | 0.9574 | 0.9042 | 0.393 | 13.0 |
| drift | 0 | 140 | 0.000 | 0.097 | 0.9587 | 0.9111 | 0.407 | 12.9 |
| subtle | 0 | 247 | 0.000 | 0.172 | 0.9485 | 0.8313 | 0.404 | 13.0 |
| **total** | **0** | **839** | 0.000 | 0.117 | 0.9561 | 0.8929 | 0.400 | 12.9 |

FN per defect type (all conditions, n = 900 each): missing 0, blind 0, position 0, diameter 0, extra 0, corner 0,
**scratch 528**, **stain 311**. Sequential timing (`timing`): 12.3 ms/part mean (C, any rotation: 16.1 ms).
Per-method AUROC: diff 0.9486, pca 0.9469, geometry 0.8956 (geometry is not meant to see surface defects).

### Baseline analysis

* **Geometry defects** (missing, blind, position, diameter, extra, corner): 0 FN in every scenario and condition.
* **Backlight** (A_back, B_back): 600 of the 839 FN – all scratches and stains (2 × 30 per scenario × condition).
  Backlight shows the silhouette; surface defects are physically (almost) invisible (simulated contrast ≈ 9 grey
  levels on a dark part). Not a pre-processing target; monitored for regressions only.
* **Front light, nominal**: FN are scratches only (3–9 of 30 per scenario). The missed scratches have diff scores
  0.6–0.97 and PCA 0.7–1.3 – close misses (fusion needs diff ≥ 1, or PCA ≥ 1.5, or both ≥ 1).
* **Front light, subtle** (half scratch contrast): all scratches missed, diff score exactly 0.
* **No false alarms** anywhere; the largest good-part fused score is 0.43–0.70 → the decision has margin on OK parts.
* **Root causes in the diff method** (diagnosis on dev seeds 1–2, part A):
  1. The learned per-pixel spread is at the floor `diff_sigma_floor = 0.04` on 98 % of the part area – the
     z-threshold (6) effectively becomes an absolute threshold of 0.24 (normalised grey). The 5 × 5 Gaussian
     (`diff_blur = 5`) therefore barely reduces relevant noise, but lowers the peak of a 2 px scratch to ≈ 64 %.
  2. The 3 × 3 morphological opening after the threshold (`DiffMethod._clean`) removes structures thinner than 3 px:
     missed scratches have 100–230 px above the z-threshold, but 0–30 px after the opening. This is detection
     logic, not pre-processing → **not changed without approval** (reported).
  3. Bilinear interpolation in the alignment warp attenuates thin lines additionally (sub-pixel low-pass).

## IMG-001 – Less smoothing before the reference comparison (`diff_blur` 5 → 3) — **KEEP**

* **Hypothesis.** The learned spread is at the floor on 98 % of the part, so the 5 × 5 Gaussian before the z-map
  removes no relevant noise but lowers the contrast of thin defects. A 3 × 3 Gaussian keeps more of a scratch's peak
  → fewer missed scratches, no additional false alarms.
* **Change.** `MethodConfig.diff_blur` default 5 → 3 (`qc/config.py`, `config.example.json`). Pre-processing of the
  diff representation only; models saved earlier keep their own stored value.
* **Parameters.** Gaussian kernel 3 × 3 (σ = 0.8, OpenCV default for the size). Nothing else changed.
* **Data.** Dev seeds 1–3, all scenarios and conditions (10 800 test images). `results/img001_dev.json`.

| condition | FP base→new | FN base→new | recall@maxOK base→new |
|---|---|---|---|
| nominal | 0→0 | 144→137 | 0.9118→0.9146 |
| noise | 0→0 | 147→140 | 0.9104→0.9132 |
| blur | 0→0 | 161→155 | 0.9042→0.9090 |
| drift | 0→0 | 140→138 | 0.9111→0.9132 |
| subtle | 0→0 | 247→247 | 0.8313→0.8313 |
| **total** | **0→0** | **839→817 (−22)** | 0.8929→0.8954 |

* **Defect types.** Scratch FN 528→506 (front light 228→206, −10 %); median scratch score 0.613→0.649. All other
  types unchanged in FN (geometry types stay at 0 FN, their minimum scores stay ≫ 1). Stain unchanged (311).
* **Image flips.** 25 improved, 3 worsened (all scratches; score 1.10–1.17 → 0.90–0.93). Cause of the three: the
  narrower above-threshold region is removed a little more by the 3 × 3 opening (confirms root cause 2 of the
  baseline analysis). Sign test 25 : 3 → clearly not noise.
* **False positives.** 0 → 0. The diff score of all 3 600 good parts stays exactly 0 (no pixel above the threshold
  survives) – the margin on good parts is unchanged.
* **Run time.** Sequential `timing`: 11.8 → 11.9 ms/part (no measurable change; the parallel ms column shows
  12.9 → 14.7 due to machine load, not the change). Training 0.62 → 0.70 s (parallel, same caveat).
* **Tests.** 72 passed. ruff clean. mypy: 14 errors before and after (environment: newer NumPy/OpenCV stubs on
  Python 3.13; pre-existing, not related).
* **Decision: KEEP.** Fewer FN, no FP, no defect type worse in total, no run-time cost.

## IMG-002 – Bicubic instead of bilinear interpolation in the alignment warp — **REJECT**

* **Hypothesis.** Bilinear resampling during rotation/sub-pixel shift is a low-pass filter that weakens thin lines;
  bicubic interpolation keeps more contrast → fewer missed scratches.
* **Change.** `alignment._warp`: `cv2.INTER_LINEAR` → `cv2.INTER_CUBIC` for all grey/colour warps (masks stay
  nearest-neighbour). Affects every method.
* **Data.** Dev seeds 1–3, all scenarios/conditions. Baseline = IMG-001. `results/img002_dev.json`.
* **Result.** FN 817 → 810 (−7; nominal +1, noise ±0, blur −6, drift −2, subtle ±0); FP 0 → 0. Flips 9 improved /
  2 worsened, all scratches (sign test p ≈ 0.07 – not clearly above noise). Scratch FN 506 → 499, all other types
  unchanged. Good-part fused p95 0.400 → 0.403, PCA AUROC 0.9469 → 0.9458 (slightly worse), diff AUROC
  0.9489 → 0.9495.
* **Run time.** Sequential 11.9 → 13.2 ms/part (+11 %), training 0.70 → 0.85 s.
* **Decision: REJECT.** Benefit too small and not clearly significant for +11 % inspection time on the Pi;
  slight loss of margin on good parts. Change reverted completely (`git checkout qc/alignment.py`).

## IMG-003 – Higher input resolution for the PCA anomaly detection (`pca_size` 96 → 128) — **REJECT**

* **Hypothesis.** The edge image (~450 px wide canvas) is shrunk to 96 px with INTER_AREA (factor ≈ 4.6), which
  dilutes a 2 px scratch; 128 px keeps more of its energy → higher PCA residual on scratches.
* **Change.** `MethodConfig.pca_size` default 96 → 128. **Data.** Dev seeds, baseline = IMG-001.
  `results/img003_dev.json`.
* **Result.** FN 817 → 825 (+8), FP 0 → 0. Flips: 0 improved, 8 worsened (all scratches, front light, seed 2).
  Scratch median score 0.649 → 0.633; PCA AUROC 0.9469 → 0.9450; all other defect types unchanged.
* **Run time.** 11.9 → 11.5 ms/part (no relevant difference).
* **Analysis.** The PCA threshold is calibrated leave-one-out on the good parts (1.5 × max LOO residual). At the
  higher resolution the residual of good parts (texture, edge jitter) grows more than the scratch residual, so the
  threshold rises faster than the signal. Hypothesis refuted.
* **Decision: REJECT.** Reverted (`git checkout qc/config.py`).

## IMG-004 – No smoothing before the reference comparison (`diff_blur` 3 → 1) — **REJECT**

* **Hypothesis.** Continuation of IMG-001: without any Gaussian the full scratch peak is kept; the spread floor
  absorbs the extra pixel noise → fewer missed scratches.
* **Change.** `MethodConfig.diff_blur` default 3 → 1 (no blur). **Data.** Dev seeds, baseline = IMG-001.
  `results/img004_dev.json`.
* **Result.** FN 817 → 815 (−2), FP 0 → 0. Flips 14 improved / 12 worsened (all scratches). By condition: blur −11,
  but nominal +3, noise +3, drift +3, subtle ±0. Scratch median score 0.649 → 0.631. The margins of geometry defects
  shrink (diameter median 19.9 → 17.4, position 19.4 → 18.6 – the diff contribution) although none is missed.
* **Run time.** 11.9 → 11.4 ms/part.
* **Analysis.** Without smoothing the above-threshold region of a scratch becomes narrower than 3 px and is removed
  by the 3 × 3 opening more often (root cause 2); only in the defocused condition, where the optics already
  smooth, the higher peak helps. The smoothing optimum of the current post-processing is σ ≈ 0.8 (IMG-001).
* **Decision: REJECT.** Mixed, no clear benefit, smaller margins. Reverted.

## IMG-005 – Less pre-smoothing in the edge representation (Sobel pre-blur 5 × 5 → 3 × 3) — **REJECT**

* **Hypothesis.** `pca[edges]` smooths with 5 × 5 before the Sobel and then shrinks the image ≈ 4.6× (INTER_AREA);
  the shrinking already averages noise, so a 3 × 3 pre-blur keeps more scratch gradient energy → higher PCA residual.
* **Change.** `representations._edges`: GaussianBlur (5, 5) → (3, 3). Affects only the `edges` representation
  (production: PCA). **Data.** Dev seeds, baseline = IMG-001. `results/img005_dev.json`.
* **Result.** FN 817 → 816 (−1), FP 0 → 0, flips 1 improved / 0 worsened. PCA AUROC 0.9469 → 0.9435 (worse),
  good-part fused p95 0.400 → 0.405 (less margin), scratch median score 0.649 → 0.696.
* **Run time.** 11.9 → 11.9 ms/part.
* **Decision: REJECT.** No relevant FN benefit, PCA separation and good-part margin slightly worse. Reverted.

## IMG-006 – CLAHE as representation for the reference comparison (`diff_representation` norm → clahe) — **REJECT**

* **Hypothesis.** Local contrast enhancement (CLAHE, clip limit 2, 8 × 8 tiles – the existing `clahe`
  representation) raises the contrast of faint scratches and stains → fewer missed surface defects.
* **Change.** `MethodConfig.diff_representation` default `norm` → `clahe`. **Data.** Dev seeds, baseline = IMG-001.
  `results/img006_dev.json`.
* **Result.** FN 817 → 1 054 (+237), FP 0 → 0. Flips 3 improved / 240 worsened. Scratch FN 506 → 727, stain
  311 → 324, **blind hole 0 → 3** (a geometry defect type is now missed – the diff contribution drops, minimum score
  6.0 → 0.66). Margins of all other geometry defects shrink. diff AUROC 0.9489 → 0.9240. Lighting drift suffers
  least (CLAHE is applied to the raw grey image, not the photometrically normalised one).
* **Run time.** 11.9 → 12.0 ms/part.
* **Analysis.** CLAHE amplifies the brushed texture as much as the defects: the share of the part where the learned
  spread is at its floor falls from 98 % to 73 % (part A, seed 1), so the z-score of a defect does not rise; and the
  tile-wise equalisation partly flattens the defect in its own tile (content-dependent mapping).
* **Decision: REJECT.** Clear regression, including a geometry defect type. Reverted.

## IMG-007 – Unsharp masking before the reference comparison — **INVESTIGATE** (not kept)

* **Hypothesis.** Unsharp masking (amount 1.0, σ = 1 px – standard values chosen beforehand, not tuned) of the
  normalised image raises thin defects before the 3 × 3 smoothing of the comparison → fewer missed scratches.
* **Change.** Sharpened normalised image as input of the reference comparison (first applied inside `_norm`).
* **Data.** Dev seeds, baseline = IMG-001. `results/img007_dev.json`.
* **Result.** FN 817 → 781 (−36), FP 0 → 0. Flips 37 improved / 1 worsened. By condition: nominal −6, noise −5,
  blur −19, drift −6, subtle ±0. Scratch FN 506 → 471, stain 311 → 310, geometry types unchanged (0 FN; their
  margins shrink slightly, e.g. diameter median 19.9 → 18.3, minima unchanged). diff score of all 3 600 good parts
  stays 0. Run time 11.2 vs 10.8–11.3 ms/part (no measurable cost).
* **Problems found.**
  1. *Compatibility:* changing `_norm` would alter models that were saved before (their mean/spread were learned
     without sharpening). Would have to be a new representation that only new models use.
  2. *Teach-in (reference screening):* `tests/test_screening.py::test_clean_teach_in_excludes_nothing[B-back]` fails –
     a good reference is excluded as "defective" (42 px in the leave-one-out comparison). Diagnosis: all deviating
     pixels lie on hole edges. Under backlight an edge is a full 0 → 1 step; sharpening amplifies the overshoot, so
     the normal hole-position scatter of good parts (±0.5 px) becomes a deviation. Over 120 clean teach-ins
     (6 scenarios × 20 seeds): `norm` 0 false exclusions, sharpened 1 (B backlight). Rare, but systematic.
* **Decision: INVESTIGATE.** Clear benefit for scratches, but a side effect on the teach-in at strong edges.
  Not kept; reverted completely. Follow-up IMG-008: sharpen only the material interior, away from edges (the edge
  area is the geometry method's job; the target defects are surface defects).

## INF-002 – Teach-in check added to the harness

`python tools/img_eval.py teachin` – 20 clean teach-ins (good parts only, seeds 2000–2019) per scenario, 120 in
total; counts teach-ins in which a *good* reference is excluded or reported as suspect. Reason: IMG-007 showed that
a pre-processing change can affect the reference screening although the inspection metrics look fine.

| state | teach-ins with a good reference excluded | with suspects |
|---|---|---|
| original (`diff_blur` 5) | 2 / 120 | 8 / 120 |
| IMG-001 (`diff_blur` 3, current) | 2 / 120 (identical) | 8 / 120 (identical) |

The two pre-existing exclusions are the same seed (2014) for part B in front and backlight (image comparison
63 px); the suspects are all PCA-only reports (not excluded by design). Pre-existing, not caused by IMG-001;
not a pre-processing topic. From now on every candidate must keep 2 / 120 and 8 / 120 or better.

## IMG-008 – Unsharp masking inside the material only (new representation `sharp`) — **KEEP**

* **Hypothesis.** IMG-007's gain comes from scratches on the material surface; its side effect comes from the
  overshoot at outline/hole edges. Sharpening only the material interior (≥ 3 px = 3σ from any edge) keeps the gain
  without the edge effect.
* **Change.** New representation `sharp` in `qc/representations.py`: `n + (n − Gauss_σ=1(n))` inside
  `erode_7×7(close_5×5(part_mask))`, the plain normalised image elsewhere. The 5 × 5 closing puts thin dark
  scratches back into the material (they are sharpened, not treated as edges); real holes (≥ 20 px) stay open.
  `MethodConfig.diff_representation` default `norm` → `sharp` (also `config.example.json`). Technically inseparable
  parts of the one change: interior mask + sharpening. `qc evaluate` grid gets `diff[sharp]` and the production
  combination with `sharp`.
* **Compatibility.** Models saved before keep `diff_representation = "norm"` (stored in their meta.json) → their
  inspection is unchanged. Regression test `test_models_keep_their_stored_representation`.
* **Parameters.** amount 1.0, σ = 1.0 px (standard values, not tuned), edge distance 3 px (= 3σ), closing 5 × 5.
* **Data.** Dev seeds, baseline = IMG-001. `experiments/results/img008_dev.json`, report
  [`evaluation_runs/IMG-008.md`](evaluation_runs/IMG-008.md).

| condition | FP | FN | Recall |
|---|---|---|---|
| nominal | 0→0 | 137→132 | 0.9049→0.9083 |
| noise | 0→0 | 140→136 | 0.9028→0.9056 |
| blur | 0→0 | 155→136 | 0.8924→0.9056 |
| drift | 0→0 | 138→133 | 0.9042→0.9076 |
| subtle | 0→0 | 247→247 | 0.8285→0.8285 |
| **total** | **0→0** | **817→784 (−33)** | 0.8865→0.8911 |

* **Defect types.** Scratch FN 506 → 474 (front light 206 → 174, −16 %), median scratch score 0.649 → 0.800;
  stain 311 → 310; all geometry types 0 FN with unchanged margins (unlike IMG-007: diameter median 19.9 → 19.9).
* **Flips.** 34 improved / 1 worsened (D, noise, seed 2: scratch 1.10 → 0.87 – same image as in IMG-007).
* **False positives.** 0 → 0; diff score of all 3 600 good parts stays 0. Precision 1.0.
* **Teach-in check.** Excluded 2 / 120, suspects 8 / 120 – identical to the baseline (IMG-007: 3 / 120).
* **Run time.** Interleaved, 3 × each: diff stage 1.04–1.09 → 1.43–1.69 ms; total 11.7–12.2 → 11.5–13.2 ms/part
  (≈ +0.5 ms, ≈ +5 %; on the Pi 3 roughly +3–5 ms).
* **Tests.** 74 passed (2 new: scratch raised / edges untouched, stored representation kept). ruff clean.
* **Decision: KEEP.** Clear FN reduction (−33, sign test 34 : 1), no FP, no defect type worse, teach-in unchanged,
  small run-time cost.

## IMG-009 – Median instead of Gaussian smoothing before the comparison (plan 08) — **REJECT**

* **Hypothesis.** A 3 × 3 median removes single-pixel noise but keeps lines ≥ 2 px at full height, while the 3 × 3
  Gaussian flattens them → fewer missed scratches.
* **Change.** `DiffMethod._rep`: `GaussianBlur(3 × 3)` → `medianBlur(3)`. **Data.** Dev seeds, baseline = IMG-008.
  Report [`evaluation_runs/IMG-009.md`](evaluation_runs/IMG-009.md).
* **Result.** FN 784 → 805 (+21), FP 0 → 0, flips 9 improved / 30 worsened; scratch FN 474 → 496 (median score
  0.80 → 0.63), stain 310 → 309; geometry types still 0 FN but smaller margins (diameter median 19.9 → 17.6).
  Only the defocus condition improves (−3). Teach-in 1 / 120 excluded (baseline 2), suspects 8.
* **Analysis.** The median keeps the scratch peak but also keeps it as narrow as it is; the Gaussian widens the
  above-threshold region, which the 3 × 3 opening needs (FAIL-001, cause 2) – same mechanism as IMG-004.
* **Decision: REJECT.** Reverted.

## IMG-010 – Bilateral filter instead of Gaussian smoothing before the comparison (plan 09) — **REJECT**

* **Hypothesis.** Edge-preserving smoothing (d = 5, σ_colour = 50 grey levels ≈ 0.37 in normalised units,
  σ_space = 50 – the plan's values) flattens the texture but keeps the high-contrast scratch.
* **Change.** `DiffMethod._rep`: `GaussianBlur(3 × 3)` → `bilateralFilter(5, 0.37, 50)`. Dev seeds, baseline =
  IMG-008. Report [`evaluation_runs/IMG-010.md`](evaluation_runs/IMG-010.md).
* **Result.** FN 784 → 802 (+18), FP 0 → 0, flips 6 improved / 24 worsened; scratch FN 474 → 492; geometry margins
  smaller (diameter median 19.9 → 17.6). Teach-in check 0 / 120 excluded (baseline 2), suspects 9 / 120 (8).
* **Run time.** diff stage ≈ 1.5 → 1.8 ms/part.
* **Analysis.** Same mechanism as IMG-004/009: whatever keeps the scratch narrow loses against the 3 × 3 opening.
  The texture is already below the spread floor, so less texture brings nothing.
* **Decision: REJECT.** Reverted.

## IMG-011 – Global histogram equalisation as input of the comparison (plan 11) — **REJECT**

* **Hypothesis.** Spreading the grey-value range of the part surface raises faint defects.
* **Change.** Temporary representation `equalize` (`cv2.equalizeHist` of the aligned grey image) as
  `diff_representation`. Dev seeds, baseline = IMG-008. Report [`evaluation_runs/IMG-011.md`](evaluation_runs/IMG-011.md).
* **Result.** FN 784 → 1 591 (+807), **FP 0 → 14**, flips 8 improved / 829 worsened. Blind holes 0 → 44 FN, stain
  310 → 806, scratch 474 → 741; diff AUROC 0.950 → 0.789. Teach-in 5 / 120 excluded (baseline 2).
* **Analysis.** The mapping depends on the whole image content (belt, part, defect): every part gets a different
  grey-value curve, which is far larger than the defects; the photometric normalisation is lost.
* **Decision: REJECT.** Clear regression in FN, FP and teach-in. Reverted.

## IMG-012a/b – Sharpening amount 0.5 and 1.5 (plan 12, controlled variation) — **REJECT** (amount 1.0 stays)

* **Hypothesis.** The amount of IMG-008 (1.0, a standard value) is not necessarily the best trade-off; vary it
  as the plan asks (one value per run, dev seeds = validation; final seeds untouched).
* **Change.** `_sharp`: `n + k · detail` with k = 0.5 (a) / 1.5 (b). Baseline = IMG-008.
  Reports [`IMG-012a`](evaluation_runs/IMG-012a.md), [`IMG-012b`](evaluation_runs/IMG-012b.md).
* **Result a (0.5).** FN 784 → 803 (+19), flips 0 / 19, scratch 474 → 492. FP 0, teach-in 2 / 8 unchanged.
* **Result b (1.5).** FN 784 → 774 (−10), flips 14 / 4; by condition nominal −1, noise 0, **blur −8**, drift −1,
  subtle 0; scratch 474 → 464. FP 0, teach-in 2 / 8 unchanged, geometry margins unchanged.
* **Margin check.** 99th percentile of the maximum z-score of good parts (part interior + edges) is 8–9.5 for
  k = 0, 1.0 and 1.5 alike – it comes from the (unsharpened) edges and is removed by the area/opening rule. The
  synthetic texture is mild; real surfaces (machining marks, reflections) would be amplified by a stronger
  sharpening, which this data cannot show.
* **Decision: REJECT both.** 0.5 is clearly worse. 1.5 gains 10 FN, almost all in the defocus condition, sign test
  only p ≈ 0.03, at a higher noise risk on real surfaces → no clear benefit. Amount stays 1.0. Re-evaluate with real
  images (recommendation).

## IMG-013 – Laplacian sharpening instead of unsharp masking (plan 13) — **REJECT**

* **Hypothesis.** `n − 0.2 · Laplacian(n)` (the plan's value; same interior mask as IMG-008) sharpens thin lines
  with a smaller kernel and less computation.
* **Change.** `_sharp`: detail `n − Gauss_σ=1(n)` → `−0.2 · Laplacian_3×3(n)`. Baseline = IMG-008.
  Report [`evaluation_runs/IMG-013.md`](evaluation_runs/IMG-013.md).
* **Result.** FN 784 → 811 (+27), flips 0 improved / 27 worsened, scratch 474 → 500; FP 0, teach-in 2 / 8 unchanged.
* **Analysis.** With coefficient 0.2 the boost of a 2 px line is smaller than the unsharp mask's (amount 1, σ 1);
  the Laplacian also reacts mostly to single-pixel detail, which the following smoothing removes again.
* **Decision: REJECT.** Reverted; IMG-008 stays.

## IMG-014 – Scharr instead of Sobel for the PCA edge representation (plan 14/15) — **REJECT**

* **Hypothesis.** Scharr's better rotational accuracy gives arbitrarily oriented scratches more uniform gradient
  responses → higher PCA residual.
* **Change.** `_edges`: `Sobel(ksize 3)` → `Scharr / 4` (same magnitude scale). Baseline = IMG-008.
  Report [`evaluation_runs/IMG-014.md`](evaluation_runs/IMG-014.md).
* **Result.** FN 784 → 784, FP 0 → 0, **0 flips**; PCA AUROC 0.9469 → 0.9467; teach-in 2 / 7 (suspects −1).
* **Analysis.** After the 5 × 5 pre-blur and the 4.6× INTER_AREA reduction to 96 px both operators give the same
  picture.
* **Decision: REJECT** (no benefit → no change). Sobel stays. Canny (plan 16) is not used by the production
  pipeline except for the blind-hole rim check (geometry, 100 % detection) – no target there.

## IMG-015 / IMG-016 – Grey-value representations for the PCA (plan 31) — **REJECT**

* **Hypothesis.** A grey-value PCA (`norm`, or `sharp` from IMG-008) complements the diff better for stains and
  scratches than the edge image.
* **Change.** `MethodConfig.pca_representation` default `edges` → `norm` (IMG-015) / → `sharp` (IMG-016), one per
  run. Baseline = IMG-008. Reports [`IMG-015`](evaluation_runs/IMG-015.md), [`IMG-016`](evaluation_runs/IMG-016.md).
* **Result.** norm: FN 784 → 785, flips 3 / 4 (scratch +4, stain −3). sharp: FN 784 → 786, flips 2 / 4. FP 0 → 0
  in both; geometry types unchanged. **PCA alone separates better**: AUROC 0.9469 → 0.9565 / 0.9566, and fewer
  teach-in suspects (8 → 5 / 4 of 120; exclusions unchanged 2).
* **Analysis.** The better PCA separation does not reach the decision: the PCA needs ≥ 1.5 alone or diff ≥ 1 at the
  same time (fusion rule), and the cases it gains are those the diff already finds.
* **Decision: REJECT both** (no benefit in the final decision). Note for the fusion step (plan 33, detection
  logic – to be reported before any change): the grey-value PCA is the better-separating ML input.

## ANA-001 – Alignment run-time profile (plan 27/39) — no change

Sequential, part A, 40 parts (ms/part): ECC refinement + final rendering 3.58, rotation search 2.13, part detection
1.69, grey levels 1.33, normalised rendering 0.59; alignment total ≈ 10 of ≈ 13 ms. No single dominant block, and
the existing code is already optimised (half-resolution ECC, one matrix product for the 360° search). A further
speed-up would trade alignment accuracy for time and must be measured on the Pi 3 → not done without hardware.

## ANA-002 – Robustness tests (plan phase 16), baseline vs. final

`tools/img_eval.py robust`: teach-in at nominal conditions, inspection images perturbed; dev seeds, 6 scenarios,
2 160 images per perturbation. Results: `experiments/robustness/robust_{baseline,current}.json`.

| perturbation | FP base → final | FN base → final | FN geometry types | FN surface, front light |
|---|---|---|---|---|
| none | 0 → 0 | 144 → 132 | 0 → 0 | 24 → 12 |
| brightness −20 % | 0 → 0 | 140 → 133 | 0 → 0 | 20 → 13 |
| brightness −10 % | 0 → 0 | 141 → 133 | 0 → 0 | 21 → 13 |
| brightness +10 % | 0 → 0 | 152 → 138 | 0 → 0 | 32 → 18 |
| brightness +20 % | 0 → 0 | 178 → 162 | 0 → 0 | 58 → 42 |
| contrast −15 % | 0 → 0 | 143 → 132 | 0 → 0 | 23 → 12 |
| contrast +15 % | 0 → 0 | 156 → 142 | 0 → 0 | 36 → 22 |
| blur σ 0.8 | 0 → 0 | 158 → 133 | 0 → 0 | 38 → 13 |
| noise σ 4 | 0 → 0 | 137 → 130 | 0 → 0 | 17 → 10 |
| illumination gradient ±15 % | 0 → 0 | 144 → 139 | 0 → 0 | 24 → 19 |
| **scale 99 %** | **599 → 600** | 9 → 5 | 0 → 0 | 9 → 5 |
| **scale 101 %** | **600 → 600** | 5 → 3 | 0 → 0 | 5 → 3 |

The final pipeline is equal or better under every perturbation. Scale changes of 1 % break both (FAIL-006,
pre-existing, reported). Brightness +20 % costs surface detection in both (clipping, FAIL-007).

## ANA-003 – Detection limits (plan phase 17), baseline vs. final

`tools/img_eval.py limits`: front-light scenarios A, B, C, D × dev seeds × 10 parts per level (120 per level).
Results: `experiments/robustness/limits_{baseline,current}.json`.

| scratch contrast (× nominal 60/70 grey levels) | 0.15 | 0.25 | 0.35 | 0.5 | 0.75 | 1.0 |
|---|---|---|---|---|---|---|
| baseline | 0 % | 0 % | 0 % | 0 % | 8 % | 92 % |
| final | 0 % | 0 % | 0 % | 0 % | **19 %** | **95 %** |

| hole offset (px; min. tolerance 6 px) | 2 | 3 | 4 | 5 | 6 | 8 | 10 |
|---|---|---|---|---|---|---|---|
| baseline | 17 % | 69 % | 98 % | 100 % | 100 % | 100 % | 100 % |
| final | 16 % | 67 % | 95 % | 100 % | 100 % | 100 % | 100 % |

| diameter change (%; min. tolerance 10 %) | 2 | 4 | 6 | 8 | 10 | 15 |
|---|---|---|---|---|---|---|
| baseline | 0 % | 4 % | 15 % | 40 % | 83 % | 100 % |
| final | 0 % | 4 % | 15 % | 39 % | 83 % | 100 % |

Scratches: the reliable limit moves from ≈ 1.0 towards 0.75 × nominal contrast; below half contrast nothing is
found by either version (FAIL-001, cause 2 – the opening). Geometry limits are unchanged within the sampling noise
(±1 part of 120); offsets below the 6 px tolerance are partly reported by the diff method in both (FAIL-008).

## FINAL – Final test on the hold-out seeds (run once)

Seeds 1001–1002 (7 200 test images, never used before), baseline code `3aebe50` vs. final state (IMG-001 + IMG-008).
Report: [`evaluation_runs/FINAL_holdout.md`](evaluation_runs/FINAL_holdout.md). FN 548 → 524 (−24), 24 images
improved / **0 worsened**, FP 0 → 0, recall 88.58 % → 89.08 %, precision 100 % → 100 %. Front-light scratch FN
139 → 115 (−17 %). The dev result (−55 FN, 58 : 3 image flips baseline → final) is confirmed on unseen data.

---

# Phase 2 – detection logic for live operation (released by the user after the final report)

The user released the points reported as needing a decision ("implement everything as is best for live
operation"). Same process as before (one change per experiment, dev seeds only, KEEP/REJECT), plus the robustness
(phase 16) and detection-limit (phase 17) runs for every change, because these changes target exactly those
cases. The evaluation harness got further perturbations (scale 97/98/102/103 %) and a detection curve for the size
of the whole part (`part_size_pct`); the reference values of v2.2.0 were re-measured with them
(`experiments/robustness/{robust,limits}_v2.2.0.json`).

| ID | Topic | Change | Decision | FN (dev) | FP (dev) |
|---|---|---|---|---|---|
| IMG-017 | FAIL-006 scale | scale compensation in the fine alignment + part size check in geometry | **KEEP** | 784 → 784 | 0 → 0 |
| IMG-018 | FAIL-001 opening | line cleanup instead of the 3 × 3 opening (whole part) | INVESTIGATE | 784 → 692 | 0 → 20 |
| IMG-018b | FAIL-001 opening | line cleanup inside the material only, 3 × 3 opening at the edges | **KEEP** | 784 → 709 | 0 → 0 |

## IMG-017 – Scale compensation in the fine alignment + part size check (FAIL-006)

**Problem.** A 1 % scale change of the image (camera distance, part height, mount drift) made 600 of 720 good
parts NOK (v2.2.0); 2 % made all of them NOK. In live operation this means: the camera is bumped by a few
millimetres → the line stops with "surface defect" everywhere, and the real cause is not named.

**Hypothesis.** If the fine alignment also estimates the scale and renders the part at the reference size, the
pixel-wise methods (diff, PCA) no longer see a scale change. To keep oversized/undersized parts NOK, the measured
size must then be checked explicitly (geometry), with its own tolerance and a plain message.

**Change (one functional unit – compensation without the size check would lose the detection of wrong part
sizes).**
* `alignment.py`: size estimate from the outline area of the coarsely aligned part (50 % level, same as the
  reference). If it differs from the reference by more than 0.25 % (`SCALE_DEADBAND`), the ECC runs with an
  affine motion model, started at the estimated scale, and the result is reduced to the nearest similarity
  (√det scale, no shear); the applied scale is limited to ±`localization.max_scale_change` (default 4 %).
  Below the dead band the rigid ECC runs as before → nominal parts are processed bit-identically (no added
  resampling noise, no added time). `AlignedPart.size_ratio` / `scale_applied` carry the result.
* `methods.py` geometry: new check `PART_SIZE` – |size / nominal − 1| against `method.size_tol_ratio`
  (default ±2 %, at least 4 σ of the references, widened by operator-accepted parts); leave-one-out screening of
  references by size; the size scatter is in the training report.
* `model.measure`: the drift "area" is reported in working-image pixels (compensated scale put back);
  `drift.area_tol` 3 % → 2 % (≈ 1 % linear), so the drift warning comes before the per-part size check rejects.
* Models taught in before: `max_scale_change` missing in the stored settings → 0 (rigid alignment, no size check)
  – their behaviour does not change until they are taught in again.
* UI: plain text "Part too big / too small (or camera moved)".

**Results.**
* Dev set (10 800 images): identical, 0 image flips (`evaluation_runs/IMG-017.md`).
* Sequential timing (2 interleaved runs, ms/part): 13.3 / 13.9 (before) vs. 15.0 / 13.6 – within the noise; the
  extra contour on the coarse image costs ≈ 0.1 ms; the affine ECC only runs for parts that are really scaled.
* Scale accuracy (10 good parts per scenario A/B/C/D, scaled 98/100/102 %): measured size within ±0.03 % (A, B,
  D) / ±0.06 % (C).
* Robustness (`robust_v2.2.0.json` → `robust_img017.json`, 720 good / 1 440 defective images per perturbation):

| scale | FP before → after | FN before → after |
|---|---|---|
| 97 % | 720 → 720 (by design: −3 % > tolerance, now reported as PART_SIZE) | 0 → 0 |
| 98 % | 720 → 436 (at the tolerance limit) | 0 → 51 |
| **99 %** | **600 → 0** | 5 → 131 (= nominal 132: detection as without scale change) |
| **101 %** | **600 → 0** | 3 → 131 |
| 102 % | 720 → 205 (at the tolerance limit) | 0 → 127 |
| 103 % | 720 → 720 (by design) | 0 → 0 |

  All other perturbations unchanged (identical numbers).
  (FN "before" at 99/101 % was low only because nearly everything was NOK.)
* Detection curve for the whole-part size (`part_size_pct`, 120 parts per level, half larger / half smaller):

| part size change | 0.5 % | 1 % | 1.5 % | 2 % | 3 % | 5 % |
|---|---|---|---|---|---|---|
| v2.2.0 (rated NOK) | 8 % | 74 % | 100 % | 100 % | 100 % | 100 % |
| IMG-017 | 0 % | 0 % | 0 % | 48 % | 100 % | 100 % |

  Before, the accidental tolerance was ≈ 0.7 % (diff method; no message about the cause); now the tolerance is the
  declared ±2 % with the message "part x % larger/smaller". Scratch/position/diameter curves unchanged.
* Clean teach-in check: 2/120 excluded, 8/120 suspects (unchanged).
* Tests: 80 passed (6 new: scale 0.99/1.015 compensated and OK, 0.96/1.04 NOK with PART_SIZE, scratches on a
  scaled part found, old model keeps the rigid alignment).

**Decision: KEEP.** No detection lost on the dev set, ±1 % scale now harmless, wrong sizes reported with their
cause. **Note for live operation:** ±2 % linear is a default; for parts with a real size tolerance set
`method.size_tol_ratio` from the drawing (e.g. 0.005 for ±0.5 %). If parts of different height run under the same
model, the camera should be mounted so that the height difference stays well below 2 % of the working distance.

## IMG-018 – Line cleanup of the deviation map instead of the 3 × 3 opening (FAIL-001, cause 2)

**Hypothesis.** The 3 × 3 opening after thresholding the z-map removes every region thinner than 3 px – the
main reason why thin scratches are missed (diagnosis in FAIL-001: 100–230 px above the threshold, 0–30 px after
the opening). A union of openings with 5 px line elements in 4 directions keeps regions that are thin but
elongated (scratches) and still removes isolated pixels and specks. The minimum area stays learned by
leave-one-out with the same cleanup, so the threshold adapts.

**Change.** `DiffMethod._clean`, new setting `method.diff_cleanup` = "lines" (models taught in before: "open3").

**Result (dev).** FN 784 → 692 (92 better / **20 worse**), **FP 0 → 20**, 12 references excluded in the
teach-ins (before 0). All new false alarms are B under backlight, seed 3. Analysis (`fp_probe`): every NOK
region is a 1 px wide line of 30–54 px exactly along the long edges of the slot (bbox height 1, 0 % of its
pixels in the material interior) – the normal ±0.5 px position scatter of the hole produces a one-pixel line of
large z along the edge, which the 3 × 3 opening had removed. **INVESTIGATE**: same mechanism as FAIL-005 (IMG-007).

## IMG-018b – Line cleanup only inside the material (≥ 3 px away from outline and holes)

**Change.** As IMG-018, but the line openings are only applied inside the material eroded by 7 × 7 (the same
interior definition as IMG-008); at the edges the 3 × 3 opening stays. The interior mask is learned in the
teach-in from the part masks of the references and stored with the model (`diff__interior`; older models do not
have it → 3 × 3 opening).

**Results.**
* Dev: FN 784 → 709 (−75), **75 better / 0 worse**, FP 0 → 0, references excluded 0 → 0. Scratch FN 474 → 401,
  median scratch score 0.80 → 2.87 (the scratches are now detected clearly, not at the limit); good-part p95 score
  unchanged (0.400). AUROC diff 0.9497 → 0.9556, recall at max. good score 0.8985 → 0.9062.
  Report: `evaluation_runs/IMG-018b.md`.
* Robustness (`robust_img017.json` → `robust_img018b.json`): front-light surface FN under all perturbations

| perturbation | none | bright −20/−10/+10 % | bright +20 % | contrast ±15 % | blur 0.8 | noise 4 | gradient | scale 99/101 % |
|---|---|---|---|---|---|---|---|---|
| IMG-017 | 12 | 13 / 13 / 18 | 42 | 12 / 22 | 13 | 10 | 19 | 11 / 11 |
| IMG-018b | **0** | **0 / 0 / 0** | **12** | **0 / 0** | **0** | **0** | **0** | **0 / 0** |

  FP unchanged everywhere (0, except the intended size rejections at 97/98/102/103 %). The remaining 120 FN per
  perturbation are the backlight surface defects (FAIL-002, physical limit).
* Detection limits: scratch contrast 0.5 × : 0 → 19 %, 0.75 × : 19 → **96 %**, 1.0 × : 95 → **100 %**; position,
  diameter, part size unchanged (±1 part of 120).
* Clean teach-in check: 2/120 excluded, 8/120 suspects (unchanged).
* Sequential timing (ms/part, mean of 6 scenarios): diff 1.82 → 2.06–2.10 (+0.25 ms, four extra openings), total
  13.3–13.6 vs. 14.4 before (within the run-to-run noise).
* Tests: 81 passed (new: thin line inside kept / edge line and speck removed / "open3" behaviour; old model keeps
  "open3").

**Decision: KEEP.**

## ANA-004 – Fusion / PCA (plan 33) — no change

Per-image records of IMG-018b (dev): of 6 491 detected defective images, **0** were detected only through the PCA
(geometry < 1 and diff < 1). Good parts: PCA score max 1.048, p99 0.837, 6 of 3 600 ≥ 1.0 (diff max 0.033,
geometry max 0.358). Missed defects with PCA score 1.0–1.5: 15 (9 of them backlight stains), 0.8–1.0: 36. A lower
PCA stand-alone level would add false alarms of the same order as the detections it gains; making the PCA
decisive needs real images. Kept as a safety net for unknown defect types.

## ANA-005 – FAIL-004 (good reference excluded in a clean teach-in) — no change

Both cases (seed 2014, part B, front and backlight) exclude reference 1 with a 3 × 21 px region (z ≤ 16) at the
short end of the slot. The generator gave this part a slot offset of −1.82 px (3.6 σ of its ±0.5 px scatter);
geometry measures 2.0 px. The reference really differs from the other 14 → the leave-one-out screening is right.
The diff method is stricter than the 6 px position tolerance at hole edges (FAIL-008, a specification question).
Note: axis-parallel slot edges of the synthetic parts are rasterised in ≈ 1 px steps (measured slot centres
93.0 / 94.0 / 95.0) – a property of the test data, not changed (no manipulation of test data).

## FAIL-007 – exposure / quality gate — no change, test added

+20 % brightness raises the contrast by 20 % → the existing drift warning (±15 %) fires (new test
`test_drift_warns_before_overexposure_hides_bright_scratches`). With IMG-018b only 12 front-light surface defects
are still lost at +20 % (before 42). A per-part quality gate would not change any result of the robustness runs.

## FINAL2 – Phase 2 confirmation on the hold-out seeds

Seeds 1001–1002 (second and last use; no phase-2 decision was based on them), v2.2.0 → v2.3.0 (IMG-017 +
IMG-018b): FN 524 → 468, **56 better / 0 worse**, FP 0 → 0, scratch FN 315 → 260 (median scratch score
0.74 → 3.30). Baseline → v2.3.0: FN 548 → 468, 80 : 0. Report: `evaluation_runs/FINAL2_holdout.md`.
