# Image optimisation – experiment log

Plan and rules: [`../image_optimization_plan.md`](../image_optimization_plan.md).
Harness: `tools/img_eval.py` (summaries in `results/`, per-image records in the git-ignored `data/experiments/`).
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

## Baseline (commit before IMG-001) – `results/baseline_dev.json`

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

