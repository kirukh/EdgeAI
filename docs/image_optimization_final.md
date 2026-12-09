# Image optimisation – final report

Plan: [`image_optimization_plan.md`](image_optimization_plan.md) · baseline (immutable):
[`image_optimization_baseline.md`](image_optimization_baseline.md) · all experiments:
[`image_optimization_experiments.md`](image_optimization_experiments.md) · failure catalogue:
[`image_failure_catalog.md`](image_failure_catalog.md) · comparison reports: [`evaluation_runs/`](evaluation_runs/).

## 1. Starting point

Commit `3aebe50`: OpenCV pipeline (Otsu detection → 360° rotation search → ECC → photometric normalisation) with
geometry + diff[norm] + pca[edges] and the fusion rule. 72 tests green. The existing evaluation (`qc evaluate`, one
seed, nominal conditions, binary rates only) already showed 0 % false alarms and ~100 % detection under front light
– not sensitive enough to judge changes.

## 2. Test data

Synthetic, deterministic (`tools/img_eval.py`); no real photos exist in the repository.

* 6 scenarios: parts A/B front light, A/B backlight, C (triangle) and D (square) front light in any rotation.
* 5 conditions (difficult cases): nominal, sensor noise, defocus, lighting drift −20 %, subtle surface defects.
* 8 defect types: missing, blind, position, diameter, extra hole, scratch, stain, damaged corner.
* Per scenario × condition × seed: 15 teach-in parts, 40 good, 80 defective test parts.
* **Development/validation** seeds 1–3 (10 800 test images) – every decision. **Final test** seeds 1001–1002
  (7 200 test images) – run exactly once at the end. Additional: 120 clean teach-ins (seeds 2000–2019), robustness
  perturbations (12) and detection curves (3 defect strengths).

## 3. Baseline (development seeds)

Recall 88.35 %, precision 100 %, accuracy 92.23 %, FP 0, FN 839 (scratch 528, stain 311, all geometry types 0).
600 of the 839 FN are scratches/stains under backlight (physically invisible). Inspection 11.7 ms/part (x86).

## 4. All experiments

| ID | Plan step | Change | Result (dev) | Decision |
|---|---|---|---|---|
| IMG-001 | 07 Gaussian | diff smoothing 5 × 5 → 3 × 3 | FN 839 → 817, flips 25 : 3, FP 0 | **KEEP** |
| IMG-002 | 41 warp | bicubic alignment warp | FN −7 (9 : 2), +11 % time | REJECT |
| IMG-003 | 32 PCA | PCA input 96 → 128 px | FN +8 (0 : 8) | REJECT |
| IMG-004 | 07 Gaussian | no diff smoothing | FN −2 (14 : 12), mixed | REJECT |
| IMG-005 | 14 Sobel | edge pre-blur 5 → 3 | FN −1, PCA AUROC worse | REJECT |
| IMG-006 | 10 CLAHE | diff on CLAHE image | FN +237, blind holes missed | REJECT |
| IMG-007 | 12 Unsharp | unsharp mask, whole image | FN −36, but teach-in side effect | INVESTIGATE |
| IMG-008 | 12 Unsharp | unsharp mask inside the material only | FN 817 → 784, flips 34 : 1, FP 0 | **KEEP** |
| IMG-009 | 08 Median | median instead of Gaussian | FN +21 (9 : 30) | REJECT |
| IMG-010 | 09 Bilateral | bilateral instead of Gaussian | FN +18 (6 : 24), slower | REJECT |
| IMG-011 | 11 Hist. equalisation | diff on equalised image | FN +807, FP +14 | REJECT |
| IMG-012a | 12 Unsharp | amount 0.5 | FN +19 (0 : 19) | REJECT |
| IMG-012b | 12 Unsharp | amount 1.5 | FN −10, mostly one condition | REJECT |
| IMG-013 | 13 Laplacian | Laplacian sharpening | FN +27 (0 : 27) | REJECT |
| IMG-014 | 15 Scharr | Scharr for PCA edges | no change (0 flips) | REJECT |
| IMG-015 | 31 PCA rep. | PCA on `norm` | FN +1, PCA alone better | REJECT |
| IMG-016 | 31 PCA rep. | PCA on `sharp` | FN +2, PCA alone better | REJECT |

Plus infrastructure (INF-001 evaluation harness, INF-002 teach-in check) and analyses (ANA-001 alignment profile,
ANA-002 robustness, ANA-003 detection limits).

## 5. Rejected changes – why

* **More/other smoothing** (median, bilateral, none): every filter that keeps a scratch *narrow* loses, because a
  3 × 3 opening after the threshold removes regions thinner than 3 px (FAIL-001). Gaussian 3 × 3 is the optimum
  for the current post-processing.
* **Contrast equalisation** (CLAHE, histogram equalisation): content-dependent grey-value mappings destroy the
  photometric normalisation; they amplify texture as much as defects and even cost blind-hole detection and FP.
* **PCA variants** (resolution, Scharr, grey-value input): no effect on the fused decision; the grey-value PCA
  separates better on its own (AUROC 0.947 → 0.957) – relevant only if the fusion is changed.
* **Bicubic warp, sharpening 1.5**: small gains not clearly above noise at extra run time / noise risk.
* **Whole-image sharpening (IMG-007)**: amplified the edge-position scatter of good parts at full-contrast hole
  edges (backlight) → a good reference was excluded at teach-in → replaced by IMG-008.

## 6. Kept changes

1. **IMG-001 – `method.diff_blur` 5 → 3.** The learned spread is at its floor on 98 % of the part, so the 5 × 5
   smoothing only weakened thin defects.
2. **IMG-008 – representation `sharp` for the reference comparison.** Normalised image + unsharp mask (amount 1,
   σ 1 px) only inside the material (≥ 3 px from outline and holes; thin dark scratches are closed back into the
   material). Edges stay untouched → teach-in screening unchanged. New default for new models; saved models keep
   their stored representation (regression test). Two unit/regression tests added.

## 7. Final pipeline

```
Camera → detection (Otsu) → alignment (360° search + ECC) → photometric normalisation
   ├── Geometry (unchanged)
   ├── Diff:  normalised image → unsharp mask inside the material [IMG-008] → Gaussian 3 × 3 [IMG-001]
   │          → z-map against mean/spread → threshold → 3 × 3 opening → area rule
   └── PCA:   Sobel edge image → 96 px → residual (unchanged)
→ Fusion (unchanged) → Multi-shot vote (unchanged) → OK / NOK
```

## 8. Baseline vs. final

| | Development seeds (decisions) | **Final test (hold-out, run once)** |
|---|---|---|
| Recall | 88.35 % → 89.11 % | **88.58 % → 89.08 %** |
| Precision | 100 % → 100 % | **100 % → 100 %** |
| Accuracy | 92.23 % → 92.74 % | **92.39 % → 92.72 %** |
| FPR | 0 % → 0 % | **0 % → 0 %** |
| FNR | 11.65 % → 10.89 % | **11.42 % → 10.92 %** |
| FN | 839 → 784 (−55) | **548 → 524 (−24)** |
| Image flips (better : worse) | 58 : 3 | **24 : 0** |
| AUROC fused score | 0.9561 → 0.9562 | 0.9609 → 0.9610 |

Reports: [`FINAL_dev.md`](evaluation_runs/FINAL_dev.md), [`FINAL_holdout.md`](evaluation_runs/FINAL_holdout.md).

## 9.–11. Per defect type, false positives, false negatives (final test)

| Defect type | Detection baseline → final |
|---|---|
| missing, blind, position, diameter, extra, corner | 100 % → 100 % (margins essentially unchanged) |
| scratch | 43.5 % → **47.5 %** (front light only, n = 400: 65.3 % → **71.3 %**; FN 139 → 115) |
| stain | 65.2 % → 65.2 % |

* False positives: 0 → 0 on all 2 400 good hold-out parts (and 3 600 dev parts; the diff score of every good part
  stays exactly 0). Clean teach-in: good references excluded 2 / 120 → 2 / 120, suspects 8 → 8.
* False negatives: all remaining FN are surface defects – 400 of 524 under backlight (physically invisible), the
  rest faint/thin scratches and small stains under front light.
* Robustness (ANA-002): equal or better under every perturbation; e.g. front-light surface FN with defocus 38 → 13,
  brightness +20 % 58 → 42. Detection limit for scratches at 0.75 × contrast 8 % → 19 % (ANA-003).

## 12.–14. Run time and resources

| ms/part (x86, sequential, mean of 6 scenarios) | align | geometry | diff | pca | fusion | total |
|---|---|---|---|---|---|---|
| baseline | 7.9 | 1.5 | 1.0 | 0.7 | 0.01 | 11.7 |
| final (3 interleaved runs) | ≈ 7.9 | ≈ 1.5 | **1.4–1.7** | ≈ 0.7 | 0.01 | 11.5–13.2 |

Cost of the kept changes: ≈ +0.5 ms/part (+5 %) in the diff stage (one erosion, one closing, one 5 × 5-equivalent
Gaussian on the canvas). Measurement noise of this container ≈ ±10 %. Memory: one extra float image of the canvas
size per inspection (≈ 0.4 MB); peak RSS of the evaluation process unchanged (≈ 470 MB, dominated by the test images).
**Raspberry Pi 3: not measured** (no hardware in this environment); expected ≈ +3–5 ms on a total of the order of
60–120 ms. Before release run `qc benchmark` and `python tools/img_eval.py timing` on the Pi.

## 15. Known limits

* Synthetic data only; the texture of real surfaces (machining marks, reflections) may react differently to the
  sharpening → validate with real photos (`qc evaluate --train … --test …` compares `diff[norm]` and `diff[sharp]`).
* Camera phase (focus, exposure, gain, lighting) and Pi measurements need the hardware – not done.
* FAIL-001: half-contrast scratches stay undetected – limited by the 3 × 3 opening (detection logic; solved in
  phase 2, IMG-018b – see below).
* FAIL-002: surface defects under backlight are physically invisible.
* FAIL-006: a scale change of 1 % (camera distance / part height) makes every good part NOK – pre-existing (solved
  in phase 2, IMG-017 – see below).

## 16. Recommendations (need a decision – detection logic / architecture, therefore not done)

1. **Scale robustness (FAIL-006, highest priority for real operation):** estimate the scale during ECC (similarity
   motion on the outline datum) and check the real part size in the geometry method; or tighten the drift
   monitor's area tolerance (3 %) so that a scale drift raises an alarm before it causes false rejects.
2. **Diff post-processing (FAIL-001, plan 17):** replace the 3 × 3 opening by an area/elongation rule that keeps
   thin connected structures (e.g. opening only for isolated pixels, or a line-aware component filter) – expected
   to unlock most of the remaining front-light scratch FN; needs careful FP testing.
3. **Fusion (plan 33):** the grey-value PCA separates better alone (IMG-015/016); together with a review of the PCA
   standalone level this could add a second independent path for scratches.
4. **Quality gate (plan 26/35):** learn sharpness/exposure limits from the teach-in images (the drift monitor
   already measures contrast, background, area, sharpness) and answer `NOT_INSPECTED/RETAKE` instead of NOK.
5. **Real images:** build Dataset A/B/C from real parts; repeat the final comparison; then measure on the Pi 3.


---

# Phase 2 – detection logic for live operation (v2.3.0)

After the report above, the user released the recommendations of section 16 ("implement everything as is best for
live operation"). Same process, log in [`image_optimization_experiments.md`](image_optimization_experiments.md)
(IMG-017, IMG-018, IMG-018b, ANA-004, ANA-005, FINAL2).

## P2.1 Changes kept

| ID | Problem | Change | Effect |
|---|---|---|---|
| IMG-017 | FAIL-006: ±1 % scale → every good part NOK | fine alignment estimates the scale (affine ECC reduced to a similarity, only for a size change > 0.25 %, up to ±4 %); geometry checks the part size (`PART_SIZE`, ±2 %, `method.size_tol_ratio`); drift area tolerance 3 → 2 % | scale 99/101 %: 600 → **0** false alarms; dev set unchanged (0 flips); wrong size reported as such |
| IMG-018b | FAIL-001: 3 × 3 opening deletes thin scratches | inside the material (≥ 3 px from edges) openings with 5 px line elements in 4 directions; 3 × 3 opening stays at the edges (`method.diff_cleanup` = "lines") | dev FN 784 → 709 (75 : 0), FP 0; scratch 0.75 × contrast 19 → 96 %; front-light surface FN under the robustness perturbations 10–42 → 0 (bright +20 %: 12) |

Rejected/investigated: IMG-018 (line cleanup everywhere – 20 false alarms from 1 px lines along hole edges).
Not changed after analysis:
* **Fusion / PCA (ANA-004):** on the 7 200 defective dev images the PCA decided **no** detection on its own (all
  detected parts have geometry or diff ≥ 1). Good parts reach up to 1.05 × the PCA threshold (6 of 3 600 ≥ 1),
  while only 15 missed defects lie between 1.0 and 1.5 → lowering the PCA stand-alone level would trade misses for
  false alarms. The PCA stays as a safety net for defect types that are not in the synthetic data.
* **Quality gate / exposure (FAIL-007):** the existing contrast drift warning (±15 %) fires at +20 % brightness
  (new test); a per-part gate is not needed – blur, noise, brightness ±10 % and contrast ±15 % now cost no detection
  at all (robustness table).
* **FAIL-004 (good reference excluded in 2 / 120 clean teach-ins):** the excluded reference really has its slot
  shifted by 1.8 px (3.6 σ of the generator's scatter, measured 2.0 px); the screening is right. Unchanged.
* **Sigma floor / z threshold** (half-contrast scratches): not changed – lower values would raise the false-alarm
  risk on real surfaces, which cannot be checked without real images.

## P2.2 Final confirmation on the hold-out seeds

The hold-out set was used once for v2.2.0 and once more for this confirmation; no phase-2 decision was taken on it.
Report: [`evaluation_runs/FINAL2_holdout.md`](evaluation_runs/FINAL2_holdout.md).

| hold-out (7 200 images) | baseline (3aebe50) | v2.2.0 | v2.3.0 |
|---|---|---|---|
| FN | 548 | 524 | **468** |
| FP | 0 | 0 | **0** |
| recall | 88.58 % | 89.08 % | **90.25 %** |
| front-light surface defects missed (of 800) | 148 | 124 | **68** |
| image flips vs. previous | – | 24 : 0 | **56 : 0** |

Overall baseline → v2.3.0: dev FN 839 → 709 (130 : 0), hold-out FN 548 → 468 (80 : 0), no false alarm anywhere.
(The recall column counts all defective images incl. the physically invisible backlight surface defects.)

## P2.3 Robustness and detection limits, v2.2.0 → v2.3.0

| perturbation (720 good / 1 440 defective) | FP v2.2.0 → v2.3.0 | front-light surface FN v2.2.0 → v2.3.0 |
|---|---|---|
| none / noise / blur / contrast −15 % | 0 → 0 | 12 / 10 / 13 / 12 → 0 / 0 / 0 / 0 |
| brightness −20 / +10 / +20 % | 0 → 0 | 13 / 18 / 42 → 0 / 0 / 12 |
| scale 99 % / 101 % | **600 / 600 → 0 / 0** | 5 / 3 → 0 / 0 |
| scale 98 % / 102 % | 720 / 720 → 436 / 205 (tolerance limit ±2 %) | – |
| scale 97 % / 103 % | 720 → 720 (rejected on purpose: PART_SIZE) | – |

| detection rate | 0.5 | 0.75 | 1.0 × scratch contrast | part size ±1 % | ±1.5 % | ±2 % | ±3 % |
|---|---|---|---|---|---|---|---|
| v2.2.0 | 0 % | 19 % | 95 % | 74 % (unnamed diff hits) | 100 % | 100 % | 100 % |
| v2.3.0 | 19 % | **96 %** | **100 %** | 0 % | 0 % | 48 % | 100 % |

Position and diameter curves unchanged. Teach-in check unchanged (2/120 excluded, 8/120 suspects).
Run time (sequential, this container): ≈ +0.3 ms per part (four extra openings in the diff; the affine ECC only
runs for scaled parts). 82 tests pass.

## P2.4 Notes for live operation

* **Part size tolerance:** ±2 % linear is a default that keeps a slightly moved camera harmless and still reports
  clearly oversized parts. With a calibrated camera and a real size tolerance set `method.size_tol_ratio` from the
  drawing. If the camera has been moved by more than ≈ 1 %, the drift monitor warns ("Parts look bigger or smaller
  …") before parts are rejected; then re-check the mounting or teach in again.
* **Existing models** (taught in with ≤ 2.2) keep rigid alignment and the 3 × 3 opening – their behaviour does not
  change. **Teach the part types in again** to get both improvements.
* Still open (hardware needed): real images (Dataset A/B/C), Raspberry Pi timing, camera phase. Backlight surface
  defects remain physically invisible (FAIL-002).
